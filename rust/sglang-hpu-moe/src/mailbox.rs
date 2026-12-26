//! The decode step's host side: the experts a card does not hold, computed on the CPU while the step waits in-graph.
//!
//! Each bound layer publishes its MoE rows to the layer's mailbox and then rings its doorbell with a new sequence
//! number (`custom_deepseek_v41_host_publish_gaudi2`), and spins on the layer's flag
//! (`custom_deepseek_v41_host_wait_rows_bf16_gaudi2`). This thread reads every doorbell in one copy; for a layer that
//! rang it computes the routed experts the layer's placement table does not hold with the lane, writes their weighted
//! sum as bf16 rows, and then the flag, on one stream so the rows land first. The step waits on the layer it published,
//! so at most one layer is pending, in any order: a decode step's layers, or a prefill's chunks of one layer.
//!
//! The stream is pinned to the last hardware queue: a stream on the queue PyTorch's copies use waits behind a PyTorch
//! copy that waits for the running step, and the step's wait spins to its cap (SERVING_PERFORMANCE.md, P0d).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// What the server is doing, for the stall watchdog: 0 idle (polling doorbells), 1 reading a mailbox, 2 in the lane,
/// 3 writing the answer; the layer in the high bits.
static PHASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PHASE_SINCE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn phase(code: u64, layer: usize) {
    let epoch = EPOCH.get_or_init(Instant::now);
    PHASE_SINCE_NS.store(epoch.elapsed().as_nanos() as u64, Ordering::Relaxed);
    PHASE.store(code | ((layer as u64) << 8), Ordering::Relaxed);
}

/// Prints once a second while the server has sat in one phase for over a second: which layer, which phase. The
/// device deaths of 2026-11-08 were a server that stopped answering mid-decode (SERVING_PERFORMANCE.md).
fn watchdog(stop: Arc<AtomicBool>) {
    let epoch = *EPOCH.get_or_init(Instant::now);
    let mut reported = 0u64;
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(250));
        let since = PHASE_SINCE_NS.load(Ordering::Relaxed);
        let now = epoch.elapsed().as_nanos() as u64;
        let code = PHASE.load(Ordering::Relaxed);
        if now.saturating_sub(since) > 1_000_000_000 && since != reported && (code & 0xff) != 0 {
            reported = since;
            eprintln!(
                "dsv41 host-wait server: layer {} stuck in phase {} for {:.1} s",
                code >> 8, ["idle", "mailbox read", "lane", "answer write", "doorbell poll"][(code & 0xff) as usize],
                (now - since) as f64 / 1e9
            );
        }
    }
}

use crate::lane::Lane;
use crate::synapse::{check, ffi};

// The mailbox layout of csrc/hpu/deepseek_v4/kernels/deepseek_v41_host_publish_gaudi2.c, in int32 words; a doorbell is
// one 64-word row of the doorbells tensor.
const DOORBELL_WORDS: usize = 64;
/// Which affinity bit the server's stream takes (the device offers 3 on Gaudi2; "last" = 2 deadlocked).
const SERVER_AFFINITY_BIT: u64 = 2;
/// The publish kernel's trailers: the sequence number at word 0 and right after the last row.
/// The pause between doorbell reads that found nothing (the kernel's sleep granularity makes it ~60 us).
const IDLE_POLL_PAUSE: std::time::Duration = std::time::Duration::from_micros(20);
const COUNT: usize = 64;
const IDS: usize = 128;
const WEIGHTS: usize = 512;
const ROWS: usize = 896;
const ROW_WORDS: usize = 5120 / 2;
const TOPK: usize = 6;
const MAX_ROWS: usize = 64;
/// 64 words of slack after the last row for the trailer the kernel writes there.
/// Lane l's sum over row r (plus the sequence): `SUMS + 64 r + l`.
const SUMS: usize = ROWS + MAX_ROWS * ROW_WORDS + 64;
const CHECK: usize = 65;
pub const MAILBOX_WORDS: usize = SUMS + MAX_ROWS * 64;
/// One read covers the count, ids, weights and the first row: a one-row decode needs no second read.

/// A bound layer's device side: where its mailbox, the host's rows and its flag live (fixed device addresses); its
/// doorbell is its index in the doorbells tensor.
pub struct Endpoint {
    pub layer: usize,
    pub mailbox: u64,
    pub rows: u64,
    pub flag: u64,
    /// Global expert id -> this card's slot, or -1: the experts the host computes.
    pub table: Vec<i32>,
}

#[derive(Default, Clone)]
pub struct Stats {
    pub answers: u64,
    /// Misses computed by the lane, and the ones over a row's budget left out (inexact routing, counted, never silent),
    /// with their routing weight against all routing weight seen.
    pub misses: u64,
    /// Answers with nothing for the lane and nothing left out: the card held every routed expert of the layer.
    pub zero_miss_answers: u64,
    pub dropped: u64,
    pub dropped_weight: f64,
    pub routed_weight: f64,
    /// How often each expert was routed, by endpoint: the demand a window should hold.
    pub demand: Vec<Vec<u64>>,
    /// Seconds from seeing a layer's publish to its flag being written, and the part of it in the lane.
    pub answer_seconds: f64,
    pub lane_seconds: f64,
    pub error: Option<String>,
}

pub struct Server {
    stop: Arc<AtomicBool>,
    stats: Arc<Mutex<Stats>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    /// `misses_per_row` bounds the experts the lane computes for one row of one layer: its highest-weight misses.
    pub fn start(
        device: ffi::synDeviceId,
        doorbells: u64,
        endpoints: Vec<Endpoint>,
        lane: Arc<Lane>,
        misses_per_row: usize,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let demand = endpoints.iter().map(|endpoint| vec![0u64; endpoint.table.len()]).collect();
        let stats = Arc::new(Mutex::new(Stats { demand, ..Stats::default() }));
        let (thread_stop, thread_stats) = (stop.clone(), stats.clone());
        let watchdog_stop = stop.clone();
        std::thread::Builder::new()
            .name("dsv41-host-wait-watchdog".into())
            .spawn(move || watchdog(watchdog_stop))
            .expect("spawn the host-wait watchdog");
        let thread = std::thread::Builder::new()
            .name("dsv41-host-wait".into())
            .spawn(move || {
                if let Err(error) = serve(device, doorbells, &endpoints, &lane, misses_per_row, &thread_stop, &thread_stats) {
                    thread_stats.lock().unwrap().error = Some(error);
                }
            })
            .expect("spawn the host-wait server");
        Self { stop, stats, thread: Some(thread) }
    }

    pub fn stats(&self) -> Stats {
        self.stats.lock().unwrap().clone()
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Pinned {
    device: ffi::synDeviceId,
    base: *mut std::ffi::c_void,
}

impl Pinned {
    fn new(device: ffi::synDeviceId, bytes: usize) -> Result<Self, String> {
        let mut base = std::ptr::null_mut();
        // SAFETY: an out-pointer for a pinned host allocation of `bytes`.
        check("synHostMalloc", unsafe { ffi::synHostMalloc(device, bytes as u64, 0, &mut base) }).map_err(|e| e.to_string())?;
        Ok(Self { device, base })
    }

    fn words(&self) -> *mut i32 {
        self.base as *mut i32
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: allocated by synHostMalloc on this device and no longer in use.
        unsafe { ffi::synHostFree(self.device, self.base, 0) };
    }
}

struct Stream {
    handle: ffi::synStreamHandle,
}

impl Stream {
    fn copy(&self, source: u64, bytes: usize, destination: u64, direction: ffi::synDmaDir) -> Result<(), String> {
        // SAFETY: the addresses are a fixed device allocation and a pinned host buffer of at least `bytes`.
        unsafe {
            check("synMemCopyAsync", ffi::synMemCopyAsync(self.handle, source, bytes as u64, destination, direction))
                .map_err(|e| e.to_string())
        }
    }
}

/// The device's affinity range and the one bit of it the server's streams take.
fn server_affinity(device: ffi::synDeviceId) -> Result<(u64, u64), String> {
    let mut range = 0u64;
    // SAFETY: an out-pointer on a device the process has acquired.
    unsafe {
        check("synDeviceGetAffinityMaskRange", ffi::synDeviceGetAffinityMaskRange(device, &mut range))
            .map_err(|e| e.to_string())?;
    }
    let bits = 64 - range.leading_zeros() as u64;
    Ok((range, 1u64 << SERVER_AFFINITY_BIT.min(bits.saturating_sub(1))))
}

/// The server's affinity bit, which a bridge stream whose copies are ordered after the step (the scheduler's result
/// copies) must not take so that it never shares the server's PDMA queue, and the lowest other bit of the device's
/// range for it to take instead.
pub fn server_affinity_bits(device: ffi::synDeviceId) -> Result<(u64, u64), String> {
    let (range, server) = server_affinity(device)?;
    let free = range & !server;
    if free == 0 {
        return Err(format!("the device's affinity range {range:#x} has no bit besides the server's"));
    }
    Ok((server, free & free.wrapping_neg()))
}

fn open_stream(device: ffi::synDeviceId) -> Result<Stream, String> {
    let mut handle = std::ptr::null_mut();
    // The server's copies must not share a PDMA queue with a bridge stream whose device-to-host copies are ordered
    // after the step: such a copy blocks ours until the step ends, and the step waits for our answer (the deadlock of
    // 2026-11-08, "stuck in phase mailbox read"). The affinity is one bit of the device's range; which bit the bridge
    // leaves free is measured (SERVING_PERFORMANCE.md).
    let (_, affinity) = server_affinity(device)?;
    // SAFETY: an out-pointer on a device the process has acquired.
    unsafe {
        check("synStreamCreateGeneric", ffi::synStreamCreateGeneric(&mut handle, device, 0)).map_err(|e| e.to_string())?;
        check("synStreamSetAffinity", ffi::synStreamSetAffinity(device, handle, affinity)).map_err(|e| e.to_string())?;
    }
    Ok(Stream { handle })
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return 0x7fc0;
    }
    // Round to nearest, ties to even.
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn serve(
    device: ffi::synDeviceId,
    doorbells: u64,
    endpoints: &[Endpoint],
    lane: &Lane,
    misses_per_row: usize,
    stop: &AtomicBool,
    stats: &Mutex<Stats>,
) -> Result<(), String> {
    assert_eq!(lane.hidden * 2, ROW_WORDS * 4, "the mailbox carries 5120-wide bf16 rows");
    let stream = open_stream(device)?;
    let rung = Pinned::new(device, endpoints.len() * DOORBELL_WORDS * 4)?;
    let buffers = Buffers {
        mailbox: Pinned::new(device, MAILBOX_WORDS * 4)?,
        fence: Pinned::new(device, 64)?,
        rows: (0..endpoints.len()).map(|_| Pinned::new(device, MAX_ROWS * lane.hidden * 2)).collect::<Result<_, _>>()?,
        flags: (0..endpoints.len()).map(|_| Pinned::new(device, 256)).collect::<Result<_, _>>()?,
    };
    let mut answered = vec![0i32; endpoints.len()];
    while !stop.load(Ordering::Relaxed) {
        phase(4, 0);
        landed_copy(
            &stream,
            doorbells,
            endpoints.len() * DOORBELL_WORDS * 4,
            rung.base as u64,
            doorbells,
            buffers.fence.words(),
            0,
            "doorbell",
        )?;
        phase(0, 0);
        let mut rang = false;
        for (index, endpoint) in endpoints.iter().enumerate() {
            // SAFETY: the pinned buffer holds every doorbell, just copied.
            let sequence = unsafe { std::ptr::read_volatile(rung.words().add(index * DOORBELL_WORDS)) };
            if sequence != answered[index] {
                // Sequence 0: the card held every routed expert of the layer and published nothing to answer.
                if sequence != 0 {
                    answer(&stream, &buffers, index, endpoint, sequence, lane, misses_per_row, stats)?;
                }
                answered[index] = sequence;
                rang = true;
            }
        }
        if !rang {
            // Back to back, the doorbell reads were a DMA every few microseconds for the whole decode; the device died
            // with "Compute or dma timeout" four times on 2026-11-08 with nothing else in common. Pacing the idle
            // polls costs a layer at most this much latency.
            std::thread::sleep(IDLE_POLL_PAUSE);
        }
    }
    Ok(())
}

/// No device word ever holds this: a sequence is a positive step count. The host writes it into a pinned fence word
/// before a copy; the fence word changing is the copy landing.
const SENTINEL: i32 = i32::MIN;
/// Far beyond any copy, short of the device's 30 s watchdog.
const LANDING_SECONDS: f64 = 2.0;

/// Copies `bytes` from the device into pinned memory and returns once they landed - without the stream's completion,
/// which queued behind the compute the device was blocked in (SERVING_PERFORMANCE.md, "the device deaths"). A
/// one-word copy of `fence_source` follows on the same stream into the pinned `fence`; the stream runs its copies in
/// order, so the fence landing means the data did. A fence that never lands is an error, not a hang.
fn landed_copy(
    stream: &Stream,
    source: u64,
    bytes: usize,
    destination: u64,
    fence_source: u64,
    fence: *mut i32,
    layer: usize,
    what: &str,
) -> Result<(), String> {
    // SAFETY: `fence` is a pinned word owned by this thread.
    unsafe { std::ptr::write_volatile(fence, SENTINEL) };
    stream.copy(source, bytes, destination, ffi::DRAM_TO_HOST)?;
    stream.copy(fence_source, 4, fence as u64, ffi::DRAM_TO_HOST)?;
    let start = Instant::now();
    // SAFETY: as above; the DMA engine writes the word.
    while unsafe { std::ptr::read_volatile(fence) } == SENTINEL {
        if start.elapsed().as_secs_f64() > LANDING_SECONDS {
            return Err(format!("layer {layer}: the {what} copy did not land in {LANDING_SECONDS} s"));
        }
        std::hint::spin_loop();
    }
    Ok(())
}

/// Lands `bytes` of a mailbox region again and again until its sequence word, copied after it, holds `sequence`: the
/// kernel's stores land in their own time after the doorbell, so a copy that ran early read the previous step.
#[allow(clippy::too_many_arguments)]
fn read_published(
    stream: &Stream,
    source: u64,
    bytes: usize,
    destination: u64,
    sequence_source: u64,
    fence: *mut i32,
    sequence: i32,
    layer: usize,
    what: &str,
) -> Result<(), String> {
    let start = Instant::now();
    loop {
        landed_copy(stream, source, bytes, destination, sequence_source, fence, layer, what)?;
        // SAFETY: the fence landed.
        let seen = unsafe { std::ptr::read_volatile(fence) };
        if seen == sequence {
            return Ok(());
        }
        if start.elapsed().as_secs_f64() > LANDING_SECONDS {
            return Err(format!("layer {layer}: the {what} still shows sequence {seen}, not {sequence}"));
        }
    }
}

/// Reads device memory into the host without the bridge: a landed copy on a stream of its own, carrying no device-side
/// wait. The bridge orders a cross-stream copy behind the producing stream's latest work - the step in flight - so the
/// scheduler's result read through it either waits out the step or, queued behind a step that waits for the host,
/// deadlocks the card (SERVING_PERFORMANCE.md, "the device deaths").
pub struct DeviceReader {
    stream: Stream,
    buffer: Pinned,
    fence: Pinned,
    words: usize,
}

// SAFETY: the stream handle and pinned buffers are used from one thread at a time (the Python class holds a mutex).
unsafe impl Send for DeviceReader {}

impl DeviceReader {
    pub fn new(device: ffi::synDeviceId, words: usize) -> Result<Self, String> {
        Ok(Self {
            stream: open_stream(device)?,
            buffer: Pinned::new(device, words * 4)?,
            fence: Pinned::new(device, 64)?,
            words,
        })
    }

    /// `count` int32 words at the device `address`, once they landed.
    pub fn read_i32(&self, address: u64, count: usize) -> Result<Vec<i32>, String> {
        if count == 0 || count > self.words {
            return Err(format!("the device reader holds {} words, {count} asked", self.words));
        }
        landed_copy(&self.stream, address, count * 4, self.buffer.base as u64, address, self.fence.words(), 0, "result")?;
        // SAFETY: the copy landed into this reader's pinned buffer of at least `count` words.
        Ok(unsafe { std::slice::from_raw_parts(self.buffer.words(), count) }.to_vec())
    }
}

struct Buffers {
    mailbox: Pinned,
    fence: Pinned,
    /// One answer buffer a layer: an answer's copies are never waited for, so the next layer's must not reuse them.
    rows: Vec<Pinned>,
    flags: Vec<Pinned>,
}

#[allow(clippy::too_many_arguments)]
fn answer(
    stream: &Stream,
    buffers: &Buffers,
    index: usize,
    endpoint: &Endpoint,
    sequence: i32,
    lane: &Lane,
    misses_per_row: usize,
    stats: &Mutex<Stats>,
) -> Result<(), String> {
    let seen = Instant::now();
    let hidden = lane.hidden;
    let base = buffers.mailbox.base as u64;
    phase(1, endpoint.layer);
    let fence = buffers.fence.words();
    let words_ptr = buffers.mailbox.words();
    // A kernel's stores reach this DMA in no particular order, with delays of milliseconds, whatever the kernel does
    // (kernels/deepseek_v41_host_publish_gaudi2.c): the header and the rows are copied again until they match their
    // checksums for this sequence. The previous step's data never does.
    let start = Instant::now();
    let rows = loop {
        landed_copy(stream, endpoint.mailbox, ROWS * 4, base, endpoint.mailbox, fence, endpoint.layer, "header")?;
        // SAFETY: the header landed; the rows and sums are landed below before they are read.
        let words = unsafe { std::slice::from_raw_parts(words_ptr, MAILBOX_WORDS) };
        let rows = words[COUNT] as usize;
        if (1..=MAX_ROWS).contains(&rows) {
            let mut check = sequence.wrapping_add(rows as i32);
            for slot in 0..rows * TOPK {
                check = check.wrapping_add(words[IDS + slot]).wrapping_add(words[WEIGHTS + slot]);
            }
            if check == words[CHECK] {
                break rows;
            }
        }
        if start.elapsed().as_secs_f64() > LANDING_SECONDS {
            return Err(format!(
                "layer {}: the header never matched its checksum for sequence {sequence} ({rows} rows)",
                endpoint.layer
            ));
        }
    };
    loop {
        landed_copy(
            stream,
            endpoint.mailbox + (ROWS * 4) as u64,
            rows * ROW_WORDS * 4,
            base + (ROWS * 4) as u64,
            endpoint.mailbox,
            fence,
            endpoint.layer,
            "rows",
        )?;
        landed_copy(
            stream,
            endpoint.mailbox + (SUMS * 4) as u64,
            rows * 64 * 4,
            base + (SUMS * 4) as u64,
            endpoint.mailbox,
            fence,
            endpoint.layer,
            "sums",
        )?;
        // SAFETY: the rows and their sums landed.
        let words = unsafe { std::slice::from_raw_parts(words_ptr, MAILBOX_WORDS) };
        let good = (0..rows).all(|row| {
            (0..64).all(|lane| {
                let mut sum = sequence;
                for block in 0..ROW_WORDS / 64 {
                    sum = sum.wrapping_add(words[ROWS + row * ROW_WORDS + block * 64 + lane]);
                }
                sum == words[SUMS + row * 64 + lane]
            })
        });
        if good {
            break;
        }
        if start.elapsed().as_secs_f64() > LANDING_SECONDS {
            return Err(format!("layer {}: the rows never matched their sums for sequence {sequence}", endpoint.layer));
        }
    }
    // SAFETY: everything the rest reads landed and verified.
    let words = unsafe { std::slice::from_raw_parts(words_ptr, MAILBOX_WORDS) };
    let (mut miss_rows, mut miss_experts, mut miss_weights) = (Vec::new(), Vec::new(), Vec::new());
    let (mut dropped, mut dropped_weight, mut routed_weight) = (0u64, 0f64, 0f64);
    let mut routed = Vec::with_capacity(rows * TOPK);
    for row in 0..rows {
        let mut misses: Vec<(usize, f32)> = Vec::with_capacity(TOPK);
        for k in 0..TOPK {
            let expert = words[IDS + row * TOPK + k] as usize;
            let weight = f32::from_bits(words[WEIGHTS + row * TOPK + k] as u32);
            routed.push(expert);
            routed_weight += weight as f64;
            if endpoint.table[expert] < 0 {
                misses.push((expert, weight));
            }
        }
        // The lane computes a row's heaviest misses; the rest are left out.
        misses.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (rank, (expert, weight)) in misses.into_iter().enumerate() {
            if rank < misses_per_row {
                miss_rows.push(row);
                miss_experts.push(expert);
                miss_weights.push(weight);
            } else {
                dropped += 1;
                dropped_weight += weight as f64;
            }
        }
    }
    let lane_start = Instant::now();
    phase(2, endpoint.layer);
    let out = if miss_rows.is_empty() {
        vec![0.0f32; rows * hidden]
    } else {
        let mut x = vec![0.0f32; rows * hidden];
        for row in 0..rows {
            let start = ROWS + row * ROW_WORDS;
            for (pair, &word) in words[start..start + ROW_WORDS].iter().enumerate() {
                x[row * hidden + 2 * pair] = bf16_to_f32(word as u32 as u16);
                x[row * hidden + 2 * pair + 1] = bf16_to_f32((word as u32 >> 16) as u16);
            }
        }
        lane.run(endpoint.layer, &miss_rows, &miss_experts, &miss_weights, &x, rows)
    };
    let lane_seconds = lane_start.elapsed().as_secs_f64();
    phase(3, endpoint.layer);
    // SAFETY: this layer's pinned rows buffer holds MAX_ROWS rows; its previous answer's copies completed before the
    // device passed that step's wait, which it did before publishing this one.
    let bf16 = unsafe { std::slice::from_raw_parts_mut(buffers.rows[index].base as *mut u16, rows * hidden) };
    for (o, &v) in bf16.iter_mut().zip(&out) {
        *o = f32_to_bf16(v);
    }
    // SAFETY: this layer's 256-byte pinned flag buffer.
    unsafe { std::ptr::write_volatile(buffers.flags[index].words(), sequence) };
    // Rows, then the flag, on one stream: the device's wait sees the flag only after the rows landed. Never waited
    // for here - the stream's completion is what deadlocked with the waiting device.
    stream.copy(buffers.rows[index].base as u64, rows * hidden * 2, endpoint.rows, ffi::HOST_TO_DRAM)?;
    stream.copy(buffers.flags[index].base as u64, 4, endpoint.flag, ffi::HOST_TO_DRAM)?;
    // The flag read back, in stream order after the writes: they executed, and it says so without the stream's
    // completion.
    // SAFETY: the fence buffer holds 16 words; word 1 is scratch for the read-back.
    let scratch = unsafe { fence.add(1) } as u64;
    read_published(stream, endpoint.flag, 4, scratch, endpoint.flag, fence, sequence, endpoint.layer, "flag")?;
    let mut stats = stats.lock().unwrap();
    stats.answers += 1;
    stats.misses += miss_rows.len() as u64;
    if miss_rows.is_empty() && dropped == 0 {
        stats.zero_miss_answers += 1;
    }
    stats.dropped += dropped;
    stats.dropped_weight += dropped_weight;
    stats.routed_weight += routed_weight;
    for expert in routed {
        stats.demand[index][expert] += 1;
    }
    stats.answer_seconds += seen.elapsed().as_secs_f64();
    stats.lane_seconds += lane_seconds;
    phase(0, endpoint.layer);
    Ok(())
}
