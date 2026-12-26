//! Disk tier of the hierarchical KV cache: page rows of the host pools stored on local SSD, found by their page key.
//!
//! The host pools hold one row per page (`[rows, row_bytes]`, one or more planes a row). SGLang names every page by a
//! chained hash, and with page size 1 a 100K-token prompt is 100K keys: one file per key (sglang's `HiCacheFile`) would
//! be 100K opens per prompt. Here one `put` (a radix node's pages) is one record file, and an in-memory index maps each
//! key to its record and slot. IO is O_DIRECT, so the tier does not compete with the host pools for page cache, and runs
//! in parallel pieces on a rayon pool, straight between the host rows and the file.
//!
//! A record file: a header (magic, pool, row bytes, rows, data offset, then each row's key) padded to 4 KiB, then the
//! rows. Files are written under a temporary name and renamed, so a reader never sees a partial record, and a restart
//! re-indexes the directory from the headers.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"QKVTIER1";
const ALIGN: usize = 4096;
const POOL_NAME_BYTES: usize = 16;
const HEADER_FIXED: usize = 8 + POOL_NAME_BYTES + 8 + 8 + 8;
/// One parallel IO request. Against 1 MiB, 4 MiB took writes from ~1.0 to 2.0-2.4 GB/s; reads stay at 3.5-4.9 GB/s
/// with 16-64 threads (devtools/hpu/kv_tier_disk_probe.py, 2.7 GB of 64 KiB rows on /data).
const PIECE_BYTES: usize = 4 << 20;
/// Consecutive slots read or written through one staging buffer.
const RUN_BYTES: usize = 64 << 20;

type Key = [u8; 32];

fn key_of(text: &str) -> Key {
    Sha256::digest(text.as_bytes()).into()
}

fn round_up(value: usize, to: usize) -> usize {
    value.div_ceil(to) * to
}

/// A 4 KiB-aligned heap buffer, as O_DIRECT requires.
struct Aligned {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for Aligned {}
unsafe impl Sync for Aligned {}

impl Aligned {
    fn new(len: usize) -> Self {
        let len = round_up(len.max(1), ALIGN);
        let layout = std::alloc::Layout::from_size_align(len, ALIGN).unwrap();
        // SAFETY: the layout is non-zero sized. Zeroed: a header's padding is written to disk.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "kv tier: out of memory for a {len}-byte staging buffer");
        Self { ptr, len }
    }

    fn slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for len bytes for the buffer's life.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and &mut self is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, ALIGN).unwrap()) }
    }
}

/// Staging buffers kept across calls: a fresh buffer costs its page faults on every call (a 78 MB GDN state read ran at
/// 1.1 GB/s that way). Sized in RUN_BYTES steps so runs of any length reuse them.
#[derive(Default)]
struct StagingPool {
    free: Mutex<Vec<Aligned>>,
}

impl StagingPool {
    fn take(&self, len: usize) -> Aligned {
        let len = round_up(len.max(1), RUN_BYTES);
        let mut free = self.free.lock().unwrap();
        match free.iter().position(|b| b.len == len) {
            Some(i) => free.swap_remove(i),
            None => Aligned::new(len),
        }
    }

    fn give(&self, buffer: Aligned) {
        let mut free = self.free.lock().unwrap();
        if free.len() < 64 {
            free.push(buffer);
        }
    }
}

/// One host pool's row layout: a row is the concatenation of each plane's row.
#[derive(Clone)]
pub struct PoolLayout {
    /// (address of row 0, bytes a row) of each plane; the planes are host buffers the caller keeps alive.
    pub planes: Vec<(usize, usize)>,
    pub rows: usize,
}

impl PoolLayout {
    fn row_bytes(&self) -> usize {
        self.planes.iter().map(|(_, bytes)| bytes).sum()
    }

    /// Copies host rows `rows[slots[k]]` to (`to_host` false) or from the staging run `run` (k-th row at
    /// `k * row_bytes`), in pieces of at most 1 MiB in parallel, so one 78 MB row is not one thread's memcpy.
    fn copy_run(&self, run: &mut [u8], rows: &[i64], slots: &[usize], to_host: bool) {
        let row_bytes = self.row_bytes();
        let mut jobs = Vec::new();
        for (k, &slot) in slots.iter().enumerate() {
            let mut at = 0;
            for &(base, bytes) in &self.planes {
                let mut offset = 0;
                while offset < bytes {
                    let len = (bytes - offset).min(1 << 20);
                    jobs.push((k * row_bytes + at + offset, base + rows[slot] as usize * bytes + offset, len));
                    offset += len;
                }
                at += bytes;
            }
        }
        let run_address = run.as_mut_ptr() as usize;
        jobs.into_par_iter().for_each(|(staged, host, len)| {
            // SAFETY: register_pool / layout() checked every row against the pool; pieces do not overlap.
            unsafe {
                if to_host {
                    std::ptr::copy_nonoverlapping((run_address + staged) as *const u8, host as *mut u8, len)
                } else {
                    std::ptr::copy_nonoverlapping(host as *const u8, (run_address + staged) as *mut u8, len)
                }
            }
        });
    }
}

struct Record {
    path: PathBuf,
    pool: String,
    row_bytes: usize,
    keys: Vec<Key>,
    data_offset: u64,
    bytes: u64,
    /// Set when evicted; the file is unlinked once the last reader drops its handle.
    evicted: AtomicBool,
}

impl Drop for Record {
    fn drop(&mut self) {
        if self.evicted.load(Ordering::Acquire) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct Entry {
    record: Arc<Record>,
    last_use: u64,
}

#[derive(Default)]
struct Index {
    keys: HashMap<(String, Key), (u64, u32)>,
    records: HashMap<u64, Entry>,
    used_bytes: u64,
    clock: u64,
    next_id: u64,
}

impl Index {
    fn insert(&mut self, id: u64, record: Arc<Record>) {
        for (slot, key) in record.keys.iter().enumerate() {
            self.keys.insert((record.pool.clone(), *key), (id, slot as u32));
        }
        self.used_bytes += record.bytes;
        self.clock += 1;
        self.records.insert(id, Entry { record, last_use: self.clock });
        self.next_id = self.next_id.max(id + 1);
    }

    fn evict_one(&mut self) -> bool {
        let Some((&id, _)) = self.records.iter().min_by_key(|(_, entry)| entry.last_use) else {
            return false;
        };
        let entry = self.records.remove(&id).unwrap();
        for key in &entry.record.keys {
            if self.keys.get(&(entry.record.pool.clone(), *key)).is_some_and(|&(owner, _)| owner == id) {
                self.keys.remove(&(entry.record.pool.clone(), *key));
            }
        }
        self.used_bytes -= entry.record.bytes;
        entry.record.evicted.store(true, Ordering::Release);
        true
    }
}

pub struct Stats {
    pub records: usize,
    pub keys: usize,
    pub used_bytes: u64,
    pub max_bytes: u64,
    pub evicted_records: u64,
}

pub struct TierStore {
    dir: PathBuf,
    max_bytes: u64,
    index: Mutex<Index>,
    pools: Mutex<HashMap<String, PoolLayout>>,
    threads: rayon::ThreadPool,
    staging: StagingPool,
    evicted_records: std::sync::atomic::AtomicU64,
}

fn open_direct(path: &Path, write: bool) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).custom_flags(libc::O_DIRECT);
    if write {
        options.write(true).create_new(true);
    }
    options.open(path)
}

/// Reads `buffer.len()` bytes at `offset` in parallel pieces.
fn read_exact_parallel(file: &File, offset: u64, buffer: &mut [u8]) -> std::io::Result<()> {
    buffer
        .par_chunks_mut(PIECE_BYTES)
        .enumerate()
        .try_for_each(|(piece, chunk)| file.read_exact_at(chunk, offset + (piece * PIECE_BYTES) as u64))
}

fn write_all_parallel(file: &File, offset: u64, buffer: &[u8]) -> std::io::Result<()> {
    buffer
        .par_chunks(PIECE_BYTES)
        .enumerate()
        .try_for_each(|(piece, chunk)| file.write_all_at(chunk, offset + (piece * PIECE_BYTES) as u64))
}

fn read_header(path: &Path) -> Result<Record, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut fixed = [0u8; HEADER_FIXED];
    file.read_exact_at(&mut fixed, 0).map_err(|e| format!("{}: {e}", path.display()))?;
    if &fixed[..8] != MAGIC {
        return Err(format!("{}: not a kv tier record", path.display()));
    }
    let pool_bytes = &fixed[8..8 + POOL_NAME_BYTES];
    let pool = String::from_utf8_lossy(&pool_bytes[..pool_bytes.iter().position(|&b| b == 0).unwrap_or(POOL_NAME_BYTES)])
        .into_owned();
    let field = |at: usize| u64::from_le_bytes(fixed[at..at + 8].try_into().unwrap());
    let base = 8 + POOL_NAME_BYTES;
    let (row_bytes, rows, data_offset) = (field(base) as usize, field(base + 8) as usize, field(base + 16));
    let mut keys = vec![0u8; rows * 32];
    file.read_exact_at(&mut keys, HEADER_FIXED as u64).map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
    if bytes != data_offset + (rows * row_bytes) as u64 {
        return Err(format!("{}: {bytes} bytes, the header says {}", path.display(), data_offset + (rows * row_bytes) as u64));
    }
    Ok(Record {
        path: path.to_path_buf(),
        pool,
        row_bytes,
        keys: keys.chunks_exact(32).map(|k| k.try_into().unwrap()).collect(),
        data_offset,
        bytes,
        evicted: AtomicBool::new(false),
    })
}

impl TierStore {
    /// Opens (or creates) the tier in `dir`, re-indexing the records a previous process left there.
    pub fn open(dir: &str, max_bytes: u64, threads: usize) -> Result<Self, String> {
        let dir = PathBuf::from(dir);
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut index = Index::default();
        let mut skipped = Vec::new();
        for entry in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
            if name.ends_with(".tmp") {
                let _ = fs::remove_file(&path);
                continue;
            }
            let Some(id) = name.strip_suffix(".rec").and_then(|s| s.parse::<u64>().ok()) else { continue };
            match read_header(&path) {
                Ok(record) => index.insert(id, Arc::new(record)),
                Err(error) => skipped.push(error),
            }
        }
        if !skipped.is_empty() {
            return Err(format!("unreadable records in {}: {}", dir.display(), skipped.join("; ")));
        }
        let threads = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("kv-tier-{i}"))
            .build()
            .map_err(|e| e.to_string())?;
        let store = Self {
            dir,
            max_bytes,
            index: Mutex::new(index),
            pools: Mutex::new(HashMap::new()),
            threads,
            staging: StagingPool::default(),
            evicted_records: Default::default(),
        };
        store.make_room(0)?;
        Ok(store)
    }

    pub fn register_pool(&self, name: &str, layout: PoolLayout) -> Result<(), String> {
        if name.len() > POOL_NAME_BYTES {
            return Err(format!("pool name {name:?} is longer than {POOL_NAME_BYTES} bytes"));
        }
        for &(_, bytes) in &layout.planes {
            if bytes % ALIGN != 0 {
                return Err(format!("pool {name}: a plane row of {bytes} bytes is not a multiple of {ALIGN} (O_DIRECT)"));
            }
        }
        self.pools.lock().unwrap().insert(name.to_string(), layout);
        Ok(())
    }

    fn layout(&self, pool: &str, rows: &[i64]) -> Result<PoolLayout, String> {
        let layout = self.pools.lock().unwrap().get(pool).cloned().ok_or(format!("pool {pool} is not registered"))?;
        if let Some(&bad) = rows.iter().find(|&&r| r < 0 || r as usize >= layout.rows) {
            return Err(format!("pool {pool}: host row {bad} outside [0, {})", layout.rows));
        }
        Ok(layout)
    }

    pub fn contains(&self, pool: &str, keys: &[String]) -> Vec<bool> {
        let index = self.index.lock().unwrap();
        keys.iter().map(|k| index.keys.contains_key(&(pool.to_string(), key_of(k)))).collect()
    }

    fn make_room(&self, need: u64) -> Result<(), String> {
        if need > self.max_bytes {
            return Err(format!("a {need}-byte record exceeds the tier's {} bytes", self.max_bytes));
        }
        let mut index = self.index.lock().unwrap();
        while index.used_bytes + need > self.max_bytes {
            if !index.evict_one() {
                break;
            }
            self.evicted_records.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Stores host `rows[i]` of `pool` under `keys[i]`; keys already stored are skipped. Returns, per key, whether
    /// it is stored after the call.
    pub fn put(&self, pool: &str, keys: &[String], rows: &[i64]) -> Result<Vec<bool>, String> {
        if keys.len() != rows.len() {
            return Err(format!("{} keys for {} rows", keys.len(), rows.len()));
        }
        let layout = self.layout(pool, rows)?;
        let hashed: Vec<Key> = keys.iter().map(|k| key_of(k)).collect();
        let fresh: Vec<usize> = {
            let mut index = self.index.lock().unwrap();
            index.clock += 1;
            let clock = index.clock;
            let mut fresh = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for (i, key) in hashed.iter().enumerate() {
                match index.keys.get(&(pool.to_string(), *key)).copied() {
                    Some((id, _)) => {
                        if let Some(entry) = index.records.get_mut(&id) {
                            entry.last_use = clock;
                        }
                    }
                    None if seen.insert(*key) => fresh.push(i),
                    None => {}
                }
            }
            fresh
        };
        if fresh.is_empty() {
            return Ok(vec![true; keys.len()]);
        }
        let row_bytes = layout.row_bytes();
        let header_bytes = round_up(HEADER_FIXED + fresh.len() * 32, ALIGN);
        let bytes = (header_bytes + fresh.len() * row_bytes) as u64;
        self.make_room(bytes)?;
        let id = {
            let mut index = self.index.lock().unwrap();
            index.next_id += 1;
            index.next_id - 1
        };
        let path = self.dir.join(format!("{id}.rec"));
        let temp = self.dir.join(format!("{id}.tmp"));
        let written = self.threads.install(|| -> std::io::Result<()> {
            let file = open_direct(&temp, true)?;
            let mut header = Aligned::new(header_bytes);
            {
                let h = header.slice_mut();
                h[..8].copy_from_slice(MAGIC);
                h[8..8 + pool.len()].copy_from_slice(pool.as_bytes());
                let base = 8 + POOL_NAME_BYTES;
                h[base..base + 8].copy_from_slice(&(row_bytes as u64).to_le_bytes());
                h[base + 8..base + 16].copy_from_slice(&(fresh.len() as u64).to_le_bytes());
                h[base + 16..base + 24].copy_from_slice(&(header_bytes as u64).to_le_bytes());
                for (slot, &i) in fresh.iter().enumerate() {
                    h[HEADER_FIXED + slot * 32..HEADER_FIXED + slot * 32 + 32].copy_from_slice(&hashed[i]);
                }
            }
            file.write_all_at(&header.slice()[..header_bytes], 0)?;
            let per_run = (RUN_BYTES / row_bytes).max(1);
            let runs: Vec<&[usize]> = fresh.chunks(per_run).collect();
            runs.par_iter().enumerate().try_for_each(|(run, slots)| {
                let mut staging = self.staging.take(slots.len() * row_bytes);
                layout.copy_run(&mut staging.slice_mut()[..slots.len() * row_bytes], rows, slots, false);
                let offset = (header_bytes + run * per_run * row_bytes) as u64;
                let written = write_all_parallel(&file, offset, &staging.slice()[..slots.len() * row_bytes]);
                self.staging.give(staging);
                written
            })?;
            fs::rename(&temp, &path)
        });
        if let Err(error) = written {
            let _ = fs::remove_file(&temp);
            return Err(format!("writing {}: {error}", path.display()));
        }
        let record = Record {
            path,
            pool: pool.to_string(),
            row_bytes,
            keys: fresh.iter().map(|&i| hashed[i]).collect(),
            data_offset: header_bytes as u64,
            bytes,
            evicted: AtomicBool::new(false),
        };
        self.index.lock().unwrap().insert(id, Arc::new(record));
        Ok(vec![true; keys.len()])
    }

    /// Loads `keys[i]` into host row `rows[i]` of `pool`. Returns, per key, whether it was found and read.
    pub fn get(&self, pool: &str, keys: &[String], rows: &[i64]) -> Result<Vec<bool>, String> {
        if keys.len() != rows.len() {
            return Err(format!("{} keys for {} rows", keys.len(), rows.len()));
        }
        let layout = self.layout(pool, rows)?;
        let row_bytes = layout.row_bytes();
        // Per record: (slot, position in keys), and a handle that keeps an evicted record's file until the read ends.
        let mut plan: HashMap<u64, (Arc<Record>, Vec<(u32, usize)>)> = HashMap::new();
        {
            let mut index = self.index.lock().unwrap();
            index.clock += 1;
            let clock = index.clock;
            for (i, key) in keys.iter().enumerate() {
                if let Some(&(id, slot)) = index.keys.get(&(pool.to_string(), key_of(key))) {
                    let entry = index.records.get_mut(&id).unwrap();
                    entry.last_use = clock;
                    plan.entry(id).or_insert_with(|| (entry.record.clone(), Vec::new())).1.push((slot, i));
                }
            }
        }
        let mut found = vec![false; keys.len()];
        let mut runs: Vec<(Arc<Record>, Vec<(u32, usize)>)> = Vec::new();
        for (_, (record, mut slots)) in plan {
            if record.row_bytes != row_bytes {
                return Err(format!("{}: rows of {} bytes, pool {pool} has {row_bytes}", record.path.display(), record.row_bytes));
            }
            slots.sort_unstable();
            let per_run = (RUN_BYTES / row_bytes).max(1);
            let mut current: Vec<(u32, usize)> = Vec::new();
            for item in slots {
                let contiguous = current.last().is_some_and(|&(last, _)| last + 1 == item.0);
                if !current.is_empty() && (!contiguous || current.len() >= per_run) {
                    runs.push((record.clone(), std::mem::take(&mut current)));
                }
                current.push(item);
            }
            if !current.is_empty() {
                runs.push((record, current));
            }
        }
        let results: Vec<Result<Vec<usize>, String>> = self.threads.install(|| {
            runs.par_iter()
                .map(|(record, slots)| {
                    let file = open_direct(&record.path, false).map_err(|e| format!("{}: {e}", record.path.display()))?;
                    let mut staging = self.staging.take(slots.len() * row_bytes);
                    let offset = record.data_offset + slots[0].0 as u64 * row_bytes as u64;
                    let read = read_exact_parallel(&file, offset, &mut staging.slice_mut()[..slots.len() * row_bytes]);
                    if let Err(error) = read {
                        self.staging.give(staging);
                        return Err(format!("{}: {error}", record.path.display()));
                    }
                    let positions: Vec<usize> = slots.iter().map(|&(_, i)| i).collect();
                    layout.copy_run(&mut staging.slice_mut()[..slots.len() * row_bytes], rows, &positions, true);
                    self.staging.give(staging);
                    Ok(positions)
                })
                .collect()
        });
        for result in results {
            for i in result? {
                found[i] = true;
            }
        }
        Ok(found)
    }

    pub fn clear(&self) {
        let mut index = self.index.lock().unwrap();
        while index.evict_one() {}
    }

    pub fn stats(&self) -> Stats {
        let index = self.index.lock().unwrap();
        Stats {
            records: index.records.len(),
            keys: index.keys.len(),
            used_bytes: index.used_bytes,
            max_bytes: self.max_bytes,
            evicted_records: self.evicted_records.load(Ordering::Relaxed),
        }
    }
}

/// Copies `count` rows of `row_bytes` between host buffers on a 32-thread pool, in pieces of at most 1 MiB:
/// source row `src_rows[i]` (or `i`) to destination row `dst_rows[i]` (or `i`). The host side of a tier transfer
/// gathers a request's scattered pool rows into contiguous pinned staging (and scatters back); torch's CPU
/// `index_select` does that at ~5 GB/s, a parallel memcpy at the DRAM rate.
///
/// # Safety
/// Both buffers must hold every addressed row, the rows must not overlap, and nothing else may write them meanwhile.
pub unsafe fn copy_rows(
    src: usize,
    src_rows: Option<&[i64]>,
    dst: usize,
    dst_rows: Option<&[i64]>,
    count: usize,
    row_bytes: usize,
) {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new().num_threads(32).thread_name(|i| format!("kv-copy-{i}")).build().unwrap()
    });
    let pieces = row_bytes.div_ceil(1 << 20);
    let piece = row_bytes.div_ceil(pieces);
    pool.install(|| {
        (0..count * pieces).into_par_iter().for_each(|job| {
            let (i, p) = (job / pieces, job % pieces);
            let from = src_rows.map_or(i, |r| r[i] as usize) * row_bytes + p * piece;
            let to = dst_rows.map_or(i, |r| r[i] as usize) * row_bytes + p * piece;
            let len = piece.min(row_bytes - p * piece);
            // SAFETY: the caller guarantees the rows exist and do not overlap.
            unsafe { std::ptr::copy_nonoverlapping((src + from) as *const u8, (dst + to) as *mut u8, len) };
        })
    });
}

#[cfg(feature = "python")]
pub mod python {
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::*;

    use super::{PoolLayout, TierStore};

    /// `sglang.srt.hardware_backend.hpu._kv_tier.KvTierStore`: the disk tier (see the crate docs).
    #[pyclass]
    pub struct KvTierStore {
        store: TierStore,
    }

    #[pymethods]
    impl KvTierStore {
        #[new]
        fn new(dir: &str, max_bytes: u64, threads: usize) -> PyResult<Self> {
            Ok(Self { store: TierStore::open(dir, max_bytes, threads).map_err(PyRuntimeError::new_err)? })
        }

        /// A host pool: `planes` are (address of row 0, bytes a row) of buffers the caller keeps alive, `rows` long.
        fn register_pool(&self, name: &str, planes: Vec<(usize, usize)>, rows: usize) -> PyResult<()> {
            self.store.register_pool(name, PoolLayout { planes, rows }).map_err(PyRuntimeError::new_err)
        }

        fn contains(&self, py: Python<'_>, pool: &str, keys: Vec<String>) -> Vec<bool> {
            py.detach(|| self.store.contains(pool, &keys))
        }

        fn put(&self, py: Python<'_>, pool: &str, keys: Vec<String>, rows: Vec<i64>) -> PyResult<Vec<bool>> {
            py.detach(|| self.store.put(pool, &keys, &rows)).map_err(PyRuntimeError::new_err)
        }

        fn get(&self, py: Python<'_>, pool: &str, keys: Vec<String>, rows: Vec<i64>) -> PyResult<Vec<bool>> {
            py.detach(|| self.store.get(pool, &keys, &rows)).map_err(PyRuntimeError::new_err)
        }

        fn clear(&self, py: Python<'_>) {
            py.detach(|| self.store.clear())
        }

        /// (records, keys, used bytes, max bytes, records evicted since open).
        fn stats(&self) -> (usize, usize, u64, u64, u64) {
            let s = self.store.stats();
            (s.records, s.keys, s.used_bytes, s.max_bytes, s.evicted_records)
        }
    }

    /// `copy_rows` on raw addresses: `src_rows` / `dst_rows` are addresses of int64 index arrays (0: rows 0..count).
    /// The caller (kv_tier.py) passes contiguous CPU tensors and keeps them alive for the call.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn copy_rows(
        py: Python<'_>,
        src: usize,
        src_rows: usize,
        dst: usize,
        dst_rows: usize,
        count: usize,
        row_bytes: usize,
    ) {
        let rows = |address: usize| {
            // SAFETY: the caller passes an int64 array of `count` elements, alive for the call.
            (address != 0).then(|| unsafe { std::slice::from_raw_parts(address as *const i64, count) })
        };
        let (src_rows, dst_rows) = (rows(src_rows), rows(dst_rows));
        // SAFETY: the caller guarantees the buffers hold the rows (kv_tier.py checks the bounds).
        py.detach(|| unsafe { super::copy_rows(src, src_rows, dst, dst_rows, count, row_bytes) })
    }

    #[pymodule]
    fn _kv_tier(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<KvTierStore>()?;
        m.add_function(wrap_pyfunction!(copy_rows, m)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_rows_gather_scatter() {
        let row = 3 << 20; // three 1 MiB pieces a row
        let source: Vec<u8> = (0..4 * row).map(|i| (i % 253) as u8).collect();
        let mut staged = vec![0u8; 2 * row];
        unsafe { copy_rows(source.as_ptr() as usize, Some(&[3, 1]), staged.as_mut_ptr() as usize, None, 2, row) };
        assert_eq!(&staged[..row], &source[3 * row..4 * row]);
        assert_eq!(&staged[row..], &source[row..2 * row]);
        let mut back = vec![0u8; 4 * row];
        unsafe { copy_rows(staged.as_ptr() as usize, None, back.as_mut_ptr() as usize, Some(&[0, 2]), 2, row) };
        assert_eq!(&back[..row], &source[3 * row..4 * row]);
        assert_eq!(&back[2 * row..3 * row], &source[row..2 * row]);
    }

    #[test]
    fn put_get_evict_reopen() {
        // O_DIRECT needs a real file system (/tmp is tmpfs on the Gaudi host).
        let root = std::env::var("KV_TIER_TEST_DIR").unwrap_or_else(|_| "/data/qwen38/scratch".into());
        let dir = PathBuf::from(root).join(format!("kv-tier-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let row = 2 * ALIGN;
        let mut host = vec![0u8; 8 * row + ALIGN];
        let base = round_up(host.as_mut_ptr() as usize, ALIGN);
        let layout = PoolLayout { planes: vec![(base, ALIGN), (base + 4 * ALIGN, ALIGN)], rows: 4 };
        for i in 0..8 * ALIGN {
            unsafe { *((base + i) as *mut u8) = (i % 251) as u8 };
        }
        let expected: Vec<u8> = (0..8 * ALIGN).map(|i| unsafe { *((base + i) as *const u8) }).collect();
        let keys: Vec<String> = (0..4).map(|i| format!("k{i}")).collect();
        {
            let store = TierStore::open(dir.to_str().unwrap(), 1 << 30, 4).unwrap();
            store.register_pool("kv", layout.clone()).unwrap();
            assert_eq!(store.put("kv", &keys, &[0, 1, 2, 3]).unwrap(), vec![true; 4]);
            for i in 0..8 * ALIGN {
                unsafe { *((base + i) as *mut u8) = 0 };
            }
            assert_eq!(store.get("kv", &keys, &[0, 1, 2, 3]).unwrap(), vec![true; 4]);
            let now: Vec<u8> = (0..8 * ALIGN).map(|i| unsafe { *((base + i) as *const u8) }).collect();
            assert_eq!(now, expected);
        }
        let store = TierStore::open(dir.to_str().unwrap(), 1 << 30, 4).unwrap();
        store.register_pool("kv", layout).unwrap();
        assert_eq!(store.contains("kv", &keys), vec![true; 4]);
        // Reversed rows: slot order differs from row order.
        assert_eq!(store.get("kv", &keys, &[3, 2, 1, 0]).unwrap(), vec![true; 4]);
        store.clear();
        assert_eq!(store.contains("kv", &keys), vec![false; 4]);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
