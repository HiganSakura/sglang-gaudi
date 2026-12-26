//! A whole recorded step - the bridge's recipe launches, the collectives between them and its device-to-device copies,
//! in submission order - launched again from Rust on one stream.
//!
//! [`crate::replay::Replay`] re-launches one recipe and leaves everything around it to the caller; a multi-card step is
//! many recipes with a collective at every exchange, all issued by Python between the launches. The bridge's recorder
//! sees all three (`graph.cpp`: `record_launch`, and the HCCL and Synapse shims' hooks), so a [`Program`] holds the
//! sequence and issues it with one fence into the stream before and one out after: no Python, no bridge, no pipeline
//! between two items. Everything runs on the first launch's stream, the collectives included, so the stream's order is
//! the recorded order and no event is needed between items.

use crate::synapse::{check, ffi};
use std::ffi::{CStr, CString};

/// The recorder's collective record (`graph.cpp`, `HpuRecordedCollective`); the layout is the C ABI.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RecordedCollective {
    pub kind: i32,
    pub datatype: i32,
    pub op: i32,
    pub peer: i32,
    pub sendbuff: u64,
    pub recvbuff: u64,
    pub count: u64,
    pub comm: usize,
    pub stream: usize,
}

const ALL_REDUCE: i32 = 1;
const REDUCE_SCATTER: i32 = 2;
const ALL_GATHER: i32 = 3;
const ALL_TO_ALL: i32 = 4;
const SEND: i32 = 5;
const RECV: i32 = 6;
const GROUP_START: i32 = 7;
const GROUP_END: i32 = 8;
const COPY: i32 = 9;

/// `synDmaDir`'s device-to-device value (`synapse_common_types.h`).
const DRAM_TO_DRAM: i32 = 2;

type HcclReduce = unsafe extern "C" fn(*const libc::c_void, *mut libc::c_void, usize, i32, i32, usize, usize) -> i32;
type HcclGather = unsafe extern "C" fn(*const libc::c_void, *mut libc::c_void, usize, i32, usize, usize) -> i32;
type HcclPeer = unsafe extern "C" fn(*const libc::c_void, usize, i32, i32, usize, usize) -> i32;
type HcclGroup = unsafe extern "C" fn() -> i32;

/// HCCL through the bridge's shim (`hccl_impl.cpp`), the entry points the bridge's own collectives take.
pub(crate) struct Hccl {
    pub(crate) all_reduce: HcclReduce,
    reduce_scatter: HcclReduce,
    pub(crate) all_gather: HcclGather,
    all_to_all: HcclGather,
    send: HcclPeer,
    recv: HcclPeer,
    group_start: HcclGroup,
    group_end: HcclGroup,
}

/// `hcclSum` and `hcclBfloat16` (`hccl_types.h`).
pub(crate) const HCCL_SUM: i32 = 0;
pub(crate) const HCCL_BF16: i32 = 9;

/// The bridge's backend library, already loaded by `import habana_frameworks.torch`.
fn bridge_library() -> Result<*mut libc::c_void, String> {
    const LIBRARY: &CStr = c"libhabana_pytorch_backend.so";
    // SAFETY: RTLD_NOLOAD only returns a library the process already loaded (the bridge, through torch).
    let handle = unsafe { libc::dlopen(LIBRARY.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
    if handle.is_null() {
        return Err("the bridge's backend library is not loaded (import habana_frameworks.torch first)".into());
    }
    Ok(handle)
}

fn bridge_symbol(handle: *mut libc::c_void, name: &CStr) -> Result<*mut libc::c_void, String> {
    // SAFETY: a live handle and a NUL-terminated name.
    let address = unsafe { libc::dlsym(handle, name.as_ptr()) };
    if address.is_null() {
        Err(format!("the bridge has no {} (a build without the step recorder)", name.to_string_lossy()))
    } else {
        Ok(address)
    }
}

impl Hccl {
    pub(crate) fn get() -> Result<Self, String> {
        let handle = bridge_library()?;
        let symbol = |name: &CStr| bridge_symbol(handle, name);
        // SAFETY: the bridge's shim (hccl_impl.cpp) exports these with exactly these C signatures; HCCL's enums and
        // handles are ints and pointers.
        unsafe {
            Ok(Self {
                all_reduce: std::mem::transmute(symbol(c"hcclAllReduce")?),
                reduce_scatter: std::mem::transmute(symbol(c"hcclReduceScatter")?),
                all_gather: std::mem::transmute(symbol(c"hcclAllGather")?),
                all_to_all: std::mem::transmute(symbol(c"hcclAlltoAll")?),
                send: std::mem::transmute(symbol(c"hcclSend")?),
                recv: std::mem::transmute(symbol(c"hcclRecv")?),
                group_start: std::mem::transmute(symbol(c"hcclGroupStart")?),
                group_end: std::mem::transmute(symbol(c"hcclGroupEnd")?),
            })
        }
    }
}

struct Bridge {
    records: unsafe extern "C" fn() -> i64,
    count: unsafe extern "C" fn(i64) -> i64,
    collective: unsafe extern "C" fn(i64, *mut RecordedCollective) -> i32,
    recipe_name: unsafe extern "C" fn(i64) -> *const libc::c_char,
    recipe: unsafe extern "C" fn(i64) -> ffi::synRecipeHandle,
    stream: unsafe extern "C" fn(i64) -> ffi::synStreamHandle,
    workspace_size: unsafe extern "C" fn(i64) -> u64,
    infos: unsafe extern "C" fn(i64) -> *const ffi::synLaunchTensorInfo,
    join: unsafe extern "C" fn(),
    fence: unsafe extern "C" fn(ffi::synStreamHandle) -> i32,
    fence_from: unsafe extern "C" fn(ffi::synStreamHandle),
    hccl: Hccl,
}

impl Bridge {
    fn get() -> Result<Self, String> {
        let handle = bridge_library()?;
        let symbol = |name: &CStr| bridge_symbol(handle, name);
        // SAFETY: the bridge (graph.cpp) exports these with exactly these C signatures.
        unsafe {
            Ok(Self {
                records: std::mem::transmute(symbol(c"hpu_launch_recorder_records")?),
                count: std::mem::transmute(symbol(c"hpu_launch_recorder_count")?),
                collective: std::mem::transmute(symbol(c"hpu_launch_recorder_collective")?),
                recipe_name: std::mem::transmute(symbol(c"hpu_launch_recorder_recipe_name")?),
                recipe: std::mem::transmute(symbol(c"hpu_launch_recorder_recipe")?),
                stream: std::mem::transmute(symbol(c"hpu_launch_recorder_stream")?),
                workspace_size: std::mem::transmute(symbol(c"hpu_launch_recorder_workspace_size")?),
                infos: std::mem::transmute(symbol(c"hpu_launch_recorder_infos")?),
                join: std::mem::transmute(symbol(c"hpu_join_pipeline")?),
                fence: std::mem::transmute(symbol(c"hpu_fence_into")?),
                fence_from: std::mem::transmute(symbol(c"hpu_fence_from")?),
                hccl: Hccl::get()?,
            })
        }
    }
}

/// Bytes of one element of an HCCL data type (`hccl_types.h`).
fn hccl_element_bytes(datatype: i32) -> Result<u64, String> {
    match datatype {
        0 | 1 => Ok(1),
        6 | 9 => Ok(2),
        2 | 3 | 7 => Ok(4),
        4 | 5 | 8 => Ok(8),
        other => Err(format!("HCCL data type {other} has no known size")),
    }
}

/// One recipe launch of the step.
struct Launch {
    recipe_name: String,
    recipe: ffi::synRecipeHandle,
    workspace_size: u64,
    /// Owns the names `infos` point at.
    _names: Vec<CString>,
    infos: Vec<ffi::synLaunchTensorInfo>,
    /// An upper bound of each binding's bytes (`binding_bytes`).
    bytes: Vec<u64>,
}

enum Item {
    Launch(Launch),
    Collective(RecordedCollective),
}

/// One address a [`Program`] uses: item `item`'s slot `slot` (a launch's binding, or a collective's send 0 / receive 1,
/// or a copy's source 0 / destination 1).
pub struct Use {
    pub item: usize,
    pub slot: usize,
    pub address: u64,
    pub bytes: u64,
    /// "launch", "hccl" or "copy".
    pub kind: &'static str,
    /// A launch binding's `synTensorType` (a host-to-device tensor's address is host memory); 0 otherwise.
    pub tensor_type: u32,
}

/// A recorded step, launched again from Rust.
pub struct Program {
    items: Vec<Item>,
    stream: ffi::synStreamHandle,
    workspace_size: u64,
    /// The program's own workspace (`set_workspace`): the bridge's is shared with launches on other streams and moves
    /// when it grows, both unordered with this program's stream.
    workspace: u64,
    bridge: Bridge,
    timing: [ffi::synEventHandle; 2],
    timed: bool,
    launches: u64,
    pub device_seconds: f64,
    pub device_samples: u64,
    /// Host seconds a launch spent in the bridge's join, its fence and the item launches (`take_host_split`).
    host_split: [f64; 3],
    /// `(host source, device target, bytes)`: copies queued on the program's stream ahead of its items at each
    /// launch (`set_host_copies`), so an input the host makes just before the launch is in stream order with it.
    host_copies: Vec<(u64, u64, u64)>,
}

// SAFETY: the handles are process-wide Synapse and HCCL objects; a Program is used from one thread at a time.
unsafe impl Send for Program {}

/// Launches between two timed ones (`replay.rs`: timing every launch costs a one-card step ~7 ms).
const TIMED_EVERY: u64 = 256;
const EVENT_COLLECT_TIME: u32 = 1;

impl Program {
    /// Every record since the last arm, as one program. Fails closed on what it cannot replay: a host copy (its
    /// source is host memory written per step), or a step with no recipe launch.
    pub fn take(device: ffi::synDeviceId) -> Result<Self, String> {
        let bridge = Bridge::get()?;
        let mut items = Vec::new();
        let mut stream: ffi::synStreamHandle = std::ptr::null_mut();
        let mut workspace_size = 0u64;
        // SAFETY: the recorder's pointers stay valid until the next arm; everything is copied out here.
        unsafe {
            let records = (bridge.records)().max(0);
            for index in 0..records {
                let mut collective = RecordedCollective::default();
                let kind = (bridge.collective)(index, &mut collective);
                if kind < 0 {
                    return Err(format!("record {index} vanished"));
                }
                if kind == COPY {
                    if collective.op != DRAM_TO_DRAM {
                        return Err(format!(
                            "record {index} is a host copy (synDmaDir {}, {} bytes): the step reads host data the \
                             replay cannot supply; stage it before the step",
                            collective.op, collective.count
                        ));
                    }
                    items.push(Item::Collective(collective));
                    continue;
                }
                if kind > 0 {
                    hccl_element_bytes(collective.datatype).or_else(|e| match kind {
                        GROUP_START | GROUP_END => Ok(0),
                        _ => Err(e),
                    })?;
                    items.push(Item::Collective(collective));
                    continue;
                }
                let count = (bridge.count)(index);
                let recorded = std::slice::from_raw_parts((bridge.infos)(index), count.max(0) as usize);
                let names: Vec<CString> = recorded
                    .iter()
                    .map(|info| {
                        if info.tensorName.is_null() { CString::default() } else { CStr::from_ptr(info.tensorName).to_owned() }
                    })
                    .collect();
                let mut infos = recorded.to_vec();
                for (info, name) in infos.iter_mut().zip(&names) {
                    info.tensorName = name.as_ptr();
                }
                let recipe = (bridge.recipe)(index);
                let bytes = binding_bytes(&infos);
                let launch_stream = (bridge.stream)(index);
                if stream.is_null() {
                    stream = launch_stream;
                }
                let size = (bridge.workspace_size)(index);
                workspace_size = workspace_size.max(size);
                items.push(Item::Launch(Launch {
                    recipe_name: CStr::from_ptr((bridge.recipe_name)(index)).to_string_lossy().into_owned(),
                    recipe,
                    workspace_size: size,
                    _names: names,
                    infos,
                    bytes,
                }));
            }
            if stream.is_null() {
                return Err("the recorded step has no recipe launch".into());
            }
            let mut timing: [ffi::synEventHandle; 2] = [std::ptr::null_mut(); 2];
            for event in timing.iter_mut() {
                check("synEventCreate", ffi::synEventCreate(event, device, EVENT_COLLECT_TIME)).map_err(|e| e.to_string())?;
            }
            Ok(Self {
                items,
                stream,
                workspace_size,
            workspace: 0,
                bridge,
                timing,
                timed: false,
                launches: 0,
                device_seconds: 0.0,
                device_samples: 0,
                host_split: [0.0; 3],
                host_copies: Vec::new(),
            })
        }
    }

    /// `(launches, collectives, copies)`.
    pub fn counts(&self) -> (usize, usize, usize) {
        let mut counts = (0, 0, 0);
        for item in &self.items {
            match item {
                Item::Launch(_) => counts.0 += 1,
                Item::Collective(c) if c.kind == COPY => counts.2 += 1,
                Item::Collective(_) => counts.1 += 1,
            }
        }
        counts
    }

    /// Each item's name: the recipe's, or the collective's kind.
    pub fn names(&self) -> Vec<String> {
        self.items
            .iter()
            .map(|item| match item {
                Item::Launch(launch) => launch.recipe_name.clone(),
                Item::Collective(c) => format!("hccl:{}", c.kind),
            })
            .collect()
    }

    /// What two recordings of one step must agree on: each item's recipe handle, or its collective's kind and size.
    /// Names do not do: an eager op's recipe is named with a running counter.
    pub fn signature(&self) -> Vec<(u64, u64)> {
        self.items
            .iter()
            .map(|item| match item {
                Item::Launch(launch) => (0, launch.recipe as u64),
                Item::Collective(c) => (c.kind as u64, c.count),
            })
            .collect()
    }

    /// `[(item, slot, offset)]`: each launch data binding's offset in its recipe section. Synapse checks a launch's
    /// sections at the binding's address minus this offset, so memory a binding is moved into must reserve those
    /// bytes before it; another buffer there fails the launch with `synFailedSectionValidation`.
    pub fn section_offsets(&self) -> Result<Vec<(usize, usize, u64)>, String> {
        let mut offsets = Vec::new();
        for (item, entry) in self.items.iter().enumerate() {
            let Item::Launch(launch) = entry else { continue };
            let slots: Vec<usize> = (0..launch.infos.len())
                .filter(|&slot| launch.infos[slot].tensorType as u32 == ffi::DATA_TENSOR as u32)
                .collect();
            if slots.is_empty() {
                continue;
            }
            let mut infos: Vec<ffi::TensorMetadataInfo> = slots
                .iter()
                .map(|&slot| ffi::TensorMetadataInfo { tensorName: launch.infos[slot].tensorName, ..Default::default() })
                .collect();
            // SAFETY: the names are owned by the launch (`_names` or the recorder) and outlive the call.
            check("synTensorRetrieveInfosByName", unsafe {
                ffi::synTensorRetrieveInfosByName(launch.recipe, infos.len() as u32, infos.as_mut_ptr())
            })
            .map_err(|e| format!("item {item} ({}): {e}", launch.recipe_name))?;
            offsets.extend(slots.iter().zip(&infos).map(|(&slot, info)| (item, slot, info.offsetInSection)));
        }
        Ok(offsets)
    }

    /// Every device address the program uses, in item order; `world` is the collectives' rank count.
    /// A launch binding's exact bytes (`tensor_bytes`); a collective's are already exact.
    pub fn exact_bytes(&self, item: usize, slot: usize) -> Result<u64, String> {
        match self.items.get(item) {
            Some(Item::Launch(launch)) => {
                let info = launch.infos.get(slot).ok_or_else(|| format!("item {item} has no binding {slot}"))?;
                tensor_bytes(launch.recipe, info)
            }
            Some(Item::Collective(_)) => Err(format!("item {item} is a collective")),
            None => Err(format!("no item {item}")),
        }
    }

    /// `[join, fence, items]` host seconds since the last call, reset.
    pub fn take_host_split(&mut self) -> [f64; 3] {
        std::mem::take(&mut self.host_split)
    }

    pub fn workspace_size(&self) -> u64 {
        self.workspace_size
    }

    /// The program's workspace from now on: `workspace_size()` bytes the caller keeps alive for the program's lifetime.
    pub fn set_workspace(&mut self, address: u64) {
        self.workspace = address;
    }

    pub fn uses(&self, world: u64) -> Result<Vec<Use>, String> {
        let mut uses = Vec::new();
        for (item, entry) in self.items.iter().enumerate() {
            match entry {
                Item::Launch(launch) => {
                    for (slot, (info, bytes)) in launch.infos.iter().zip(&launch.bytes).enumerate() {
                        uses.push(Use {
                            item,
                            slot,
                            address: info.pTensorAddress,
                            bytes: *bytes,
                            kind: "launch",
                            tensor_type: info.tensorType as u32,
                        });
                    }
                }
                Item::Collective(c) if c.kind == COPY => {
                    uses.push(Use { item, slot: 0, address: c.sendbuff, bytes: c.count, kind: "copy", tensor_type: 0 });
                    uses.push(Use { item, slot: 1, address: c.recvbuff, bytes: c.count, kind: "copy", tensor_type: 0 });
                }
                Item::Collective(c) => {
                    if matches!(c.kind, GROUP_START | GROUP_END) {
                        continue;
                    }
                    let element = hccl_element_bytes(c.datatype)?;
                    let (send, receive) = match c.kind {
                        ALL_REDUCE | ALL_TO_ALL => (c.count, c.count),
                        // `count` is the receive count: each rank sends world times as much.
                        REDUCE_SCATTER => (c.count * world, c.count),
                        // `count` is the send count: each rank receives world times as much.
                        ALL_GATHER => (c.count, c.count * world),
                        _ => (c.count, c.count),
                    };
                    if c.kind != RECV {
                        uses.push(Use { item, slot: 0, address: c.sendbuff, bytes: send * element, kind: "hccl", tensor_type: 0 });
                    }
                    if c.kind != SEND {
                        uses.push(Use { item, slot: 1, address: c.recvbuff, bytes: receive * element, kind: "hccl", tensor_type: 0 });
                    }
                }
            }
        }
        Ok(uses)
    }

    /// Points item `item`'s slot `slot` at `address`.
    pub fn set_address(&mut self, item: usize, slot: usize, address: u64) -> Result<(), String> {
        match self.items.get_mut(item).ok_or_else(|| format!("no item {item}"))? {
            Item::Launch(launch) => {
                launch.infos.get_mut(slot).ok_or_else(|| format!("item {item} has no binding {slot}"))?.pTensorAddress =
                    address;
            }
            Item::Collective(c) => match slot {
                0 => c.sendbuff = address,
                1 => c.recvbuff = address,
                _ => return Err(format!("item {item} is a collective: slot 0 sends, 1 receives")),
            },
        }
        Ok(())
    }

    /// The host copies of the next launches (see `host_copies`); the sources must be pinned host memory.
    pub fn set_host_copies(&mut self, copies: Vec<(u64, u64, u64)>) {
        self.host_copies = copies;
    }

    pub fn launch(&mut self) -> Result<(), String> {
        let bridge = &self.bridge;
        let stream = self.stream;
        if self.workspace_size > 0 && self.workspace == 0 {
            return Err(format!("a {} byte workspace is needed and none was set", self.workspace_size));
        }
        // SAFETY: every address points at a live device buffer the caller keeps for this program's lifetime, the
        // workspace included.
        let started = std::time::Instant::now();
        unsafe {
            (bridge.join)();
            let joined = std::time::Instant::now();
            // The step's inputs are written by the bridge's compute and copy streams.
            (bridge.fence)(stream);
            let fenced = std::time::Instant::now();
            self.host_split[0] += (joined - started).as_secs_f64();
            self.host_split[1] += (fenced - joined).as_secs_f64();
            if self.timed {
                self.timed = false;
                let mut nanoseconds = 0u64;
                if ffi::synEventElapsedTime(&mut nanoseconds, self.timing[0], self.timing[1]) == ffi::synSuccess {
                    self.device_seconds += nanoseconds as f64 * 1e-9;
                    self.device_samples += 1;
                }
            }
            let timing = self.launches % TIMED_EVERY == 0;
            self.launches += 1;
            if timing {
                check("synEventRecord", ffi::synEventRecord(self.timing[0], stream)).map_err(|e| e.to_string())?;
            }
            for &(source, target, bytes) in &self.host_copies {
                check("synMemCopyAsync", ffi::synMemCopyAsync(stream, source, bytes, target, ffi::HOST_TO_DRAM))
                    .map_err(|e| format!("host copy of {bytes} bytes: {e}"))?;
            }
            let workspace = self.workspace;
            let stream_word = stream as usize;
            for (index, item) in self.items.iter().enumerate() {
                match item {
                    Item::Launch(launch) => {
                        let workspace = if launch.workspace_size > 0 { workspace } else { 0 };
                        check(
                            "synLaunch",
                            ffi::synLaunch(stream, launch.infos.as_ptr(), launch.infos.len() as u32, workspace, launch.recipe, 0),
                        )
                        .map_err(|e| format!("item {index} ({}): {e}; {}", launch.recipe_name, describe(launch.recipe, &launch.infos)))?;
                    }
                    Item::Collective(c) => {
                        let hccl = &bridge.hccl;
                        let send = c.sendbuff as *const libc::c_void;
                        let receive = c.recvbuff as *mut libc::c_void;
                        let count = c.count as usize;
                        let status = match c.kind {
                            ALL_REDUCE => (hccl.all_reduce)(send, receive, count, c.datatype, c.op, c.comm, stream_word),
                            REDUCE_SCATTER => {
                                (hccl.reduce_scatter)(send, receive, count, c.datatype, c.op, c.comm, stream_word)
                            }
                            ALL_GATHER => (hccl.all_gather)(send, receive, count, c.datatype, c.comm, stream_word),
                            ALL_TO_ALL => (hccl.all_to_all)(send, receive, count, c.datatype, c.comm, stream_word),
                            SEND => (hccl.send)(send, count, c.datatype, c.peer, c.comm, stream_word),
                            RECV => (hccl.recv)(receive as *const libc::c_void, count, c.datatype, c.peer, c.comm, stream_word),
                            GROUP_START => (hccl.group_start)(),
                            GROUP_END => (hccl.group_end)(),
                            COPY => {
                                check(
                                    "synMemCopyAsync",
                                    ffi::synMemCopyAsync(stream, c.sendbuff, c.count, c.recvbuff, ffi::DRAM_TO_DRAM),
                                )
                                .map_err(|e| format!("item {index} (copy): {e}"))?;
                                0
                            }
                            other => return Err(format!("item {index}: unknown collective kind {other}")),
                        };
                        if status != 0 {
                            return Err(format!("item {index}: HCCL collective kind {} failed with {status}", c.kind));
                        }
                    }
                }
            }
            // The bridge's work queued next reads what the step wrote.
            (bridge.fence_from)(stream);
            if timing {
                check("synEventRecord", ffi::synEventRecord(self.timing[1], stream)).map_err(|e| e.to_string())?;
                self.timed = true;
            }
            self.host_split[2] += started.elapsed().as_secs_f64();
        }
        Ok(())
    }

    pub fn synchronize(&self) -> Result<(), String> {
        // SAFETY: a live stream.
        unsafe { check("synStreamSynchronize", ffi::synStreamSynchronize(self.stream)).map_err(|e| e.to_string()) }
    }

    /// `(stream, communicator)`: the stream the program launches on and its collectives' communicator (0 when it has
    /// none). A program loaded in another process takes both from a small program recorded there (`load`).
    pub fn handles(&self) -> (u64, u64) {
        let comm = self.items.iter().find_map(|item| match item {
            Item::Collective(c) if c.comm != 0 => Some(c.comm as u64),
            _ => None,
        });
        (self.stream as u64, comm.unwrap_or(0))
    }

    /// Writes each distinct recipe to `dir/recipe-<n>.bin` (`synRecipeSerialize`) and returns the program without its
    /// addresses, as JSON: a launch's recipe, workspace and bindings (name, type, dims, id), a collective's kind,
    /// type, operation, peer and count. The caller records what each address is (`set_address` binds it again).
    pub fn save(&self, dir: &str) -> Result<String, String> {
        let mut recipes: Vec<ffi::synRecipeHandle> = Vec::new();
        let mut comms = std::collections::BTreeSet::new();
        let mut items = Vec::new();
        for item in &self.items {
            match item {
                Item::Launch(launch) => {
                    let index = match recipes.iter().position(|&r| r == launch.recipe) {
                        Some(index) => index,
                        None => {
                            let path = CString::new(format!("{dir}/recipe-{}.bin", recipes.len())).map_err(|e| e.to_string())?;
                            // SAFETY: a live recipe handle and a NUL-terminated path.
                            unsafe {
                                check("synRecipeSerialize", ffi::synRecipeSerialize(launch.recipe, path.as_ptr()))
                                    .map_err(|e| format!("{}: {e}", launch.recipe_name))?;
                            }
                            recipes.push(launch.recipe);
                            recipes.len() - 1
                        }
                    };
                    let bindings: Vec<serde_json::Value> = launch
                        .infos
                        .iter()
                        .zip(&launch._names)
                        .map(|(info, name)| {
                            serde_json::json!({
                                "name": name.to_string_lossy(),
                                "type": info.tensorType as u32,
                                "sizes": info.tensorSize.iter().map(|&d| d as u64).collect::<Vec<_>>(),
                                "id": info.tensorId,
                            })
                        })
                        .collect();
                    items.push(serde_json::json!({"launch": {
                        "recipe": index, "name": launch.recipe_name, "workspace": launch.workspace_size, "bindings": bindings,
                    }}));
                }
                Item::Collective(c) => {
                    if c.comm != 0 {
                        comms.insert(c.comm);
                    }
                    items.push(serde_json::json!({"collective": {
                        "kind": c.kind, "datatype": c.datatype, "op": c.op, "peer": c.peer, "count": c.count,
                    }}));
                }
            }
        }
        if comms.len() > 1 {
            return Err(format!("the program's collectives use {} communicators; a load supplies one", comms.len()));
        }
        Ok(serde_json::json!({"recipes": recipes.len(), "items": items}).to_string())
    }

    /// A program `save` wrote, its recipes read back (`synRecipeDeSerialize`), launched on `stream` with its
    /// collectives on `comm`; every address is 0 until the caller binds it (`set_address`).
    pub fn load(device: ffi::synDeviceId, dir: &str, saved: &str, stream: u64, comm: u64) -> Result<Self, String> {
        let bridge = Bridge::get()?;
        let saved: serde_json::Value = serde_json::from_str(saved).map_err(|e| e.to_string())?;
        let count = saved["recipes"].as_u64().ok_or("no recipe count")? as usize;
        let mut recipes = Vec::with_capacity(count);
        for index in 0..count {
            let path = CString::new(format!("{dir}/recipe-{index}.bin")).map_err(|e| e.to_string())?;
            let mut recipe: ffi::synRecipeHandle = std::ptr::null_mut();
            // SAFETY: an out-pointer and a NUL-terminated path.
            unsafe {
                check("synRecipeDeSerialize", ffi::synRecipeDeSerialize(&mut recipe, path.as_ptr()))
                    .map_err(|e| format!("recipe {index}: {e}"))?;
            }
            recipes.push(recipe);
        }
        let mut items = Vec::new();
        let mut workspace_size = 0u64;
        for item in saved["items"].as_array().ok_or("no items")? {
            if let Some(launch) = item.get("launch") {
                let bindings = launch["bindings"].as_array().ok_or("no bindings")?;
                let names: Vec<CString> = bindings
                    .iter()
                    .map(|b| CString::new(b["name"].as_str().unwrap_or("")).unwrap_or_default())
                    .collect();
                let mut infos = Vec::with_capacity(bindings.len());
                for (binding, name) in bindings.iter().zip(&names) {
                    let mut info = ffi::synLaunchTensorInfo::default();
                    info.tensorName = name.as_ptr();
                    info.tensorType = binding["type"].as_u64().unwrap_or(0) as _;
                    info.tensorId = binding["id"].as_u64().unwrap_or(0);
                    for (slot, size) in info.tensorSize.iter_mut().zip(binding["sizes"].as_array().ok_or("no sizes")?) {
                        *slot = size.as_u64().unwrap_or(0) as _;
                    }
                    infos.push(info);
                }
                let recipe = *recipes.get(launch["recipe"].as_u64().unwrap_or(u64::MAX) as usize).ok_or("bad recipe index")?;
                let size = launch["workspace"].as_u64().unwrap_or(0);
                workspace_size = workspace_size.max(size);
                items.push(Item::Launch(Launch {
                    recipe_name: launch["name"].as_str().unwrap_or("").to_string(),
                    recipe,
                    workspace_size: size,
                    bytes: binding_bytes(&infos),
                    _names: names,
                    infos,
                }));
            } else if let Some(c) = item.get("collective") {
                items.push(Item::Collective(RecordedCollective {
                    kind: c["kind"].as_i64().unwrap_or(0) as i32,
                    datatype: c["datatype"].as_i64().unwrap_or(-1) as i32,
                    op: c["op"].as_i64().unwrap_or(-1) as i32,
                    peer: c["peer"].as_i64().unwrap_or(-1) as i32,
                    sendbuff: 0,
                    recvbuff: 0,
                    count: c["count"].as_u64().unwrap_or(0),
                    comm: comm as usize,
                    stream: stream as usize,
                }));
            } else {
                return Err("an item is neither a launch nor a collective".into());
            }
        }
        let mut timing: [ffi::synEventHandle; 2] = [std::ptr::null_mut(); 2];
        for event in timing.iter_mut() {
            // SAFETY: an out-pointer for a new event on the device.
            unsafe {
                check("synEventCreate", ffi::synEventCreate(event, device, EVENT_COLLECT_TIME)).map_err(|e| e.to_string())?;
            }
        }
        Ok(Self {
            items,
            stream: stream as ffi::synStreamHandle,
            workspace_size,
            workspace: 0,
            bridge,
            timing,
            timed: false,
            launches: 0,
            device_seconds: 0.0,
            device_samples: 0,
            host_split: [0.0; 3],
            host_copies: Vec::new(),
        })
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        for event in self.timing {
            // SAFETY: events this program created.
            unsafe {
                let _ = ffi::synEventDestroy(event);
            }
        }
    }
}

/// An upper bound of each binding's bytes: its launch dims times 8, the widest element a step tensor has. The recipe's
/// own element types are out of reach - `synTensorRetrieveLaunchInfoById` crashes inside `_tryGetTensorFromRecipe` on
/// the bridge's recipes, even for ids the recipe lists - and the bound only sizes the buffers that take a step's
/// intermediates, where too large costs memory and nothing else.
/// A failed launch's tensors, for the error: Synapse's section validation reports only that one of them is off, so
/// each data tensor also shows its recipe section and the section base its address implies.
fn describe(recipe: ffi::synRecipeHandle, infos: &[ffi::synLaunchTensorInfo]) -> String {
    // Section id -> (base, end, slots): what Synapse validates, from each data tensor's offset and size in its section.
    let mut sections: std::collections::BTreeMap<u32, (u64, u64, Vec<usize>)> = Default::default();
    let tensors = infos
        .iter()
        .enumerate()
        .map(|(slot, info)| {
            // SAFETY: the names are the recorder's or the manifest's NUL-terminated strings, kept with the launch.
            let name = if info.tensorName.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(info.tensorName) }.to_string_lossy().into_owned()
            };
            let sizes: Vec<u64> = info.tensorSize.iter().filter(|&&d| d > 0).map(|&d| d as u64).collect();
            let mut section = String::new();
            if info.tensorType as u32 == ffi::DATA_TENSOR as u32 {
                let mut meta = ffi::TensorMetadataInfo { tensorName: info.tensorName, ..Default::default() };
                // SAFETY: one metadata entry naming a tensor of this recipe.
                let status = unsafe { ffi::synTensorRetrieveInfosByName(recipe, 1, &mut meta) };
                section = if status == ffi::synSuccess {
                    let base = info.pTensorAddress.wrapping_sub(meta.offsetInSection);
                    // `roiSizeInBytes` reads 0 from this query; the size from the recipe's type and dimensions.
                    let elements: u64 =
                        meta.dimensionsSize[..meta.dimensions as usize].iter().map(|&d| d as u64).product();
                    let bytes = elements * element_bytes(meta.elementType);
                    let end = info.pTensorAddress + bytes;
                    let entry = sections.entry(meta.sectionId).or_insert((base, end, Vec::new()));
                    entry.1 = entry.1.max(end);
                    entry.2.push(slot);
                    format!(
                        " section {} +{:#x} base {base:#x} bytes {bytes:#x} type {:#x}",
                        meta.sectionId, meta.offsetInSection, meta.elementType
                    )
                } else {
                    format!(" section ? (status {status})")
                };
            }
            format!(
                "[{slot}] {name} id {} type {} at {:#x} sizes {sizes:?}{section}",
                info.tensorId, info.tensorType as u32, info.pTensorAddress
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let mut ordered: Vec<_> = sections.iter().collect();
    ordered.sort_by_key(|(_, (base, _, _))| *base);
    let overlaps: Vec<String> = ordered
        .windows(2)
        .filter(|pair| pair[1].1 .0 < pair[0].1 .1)
        .map(|pair| {
            let ((a, (a_base, a_end, a_slots)), (b, (b_base, b_end, b_slots))) = (pair[0], pair[1]);
            format!(
                "section {a} {a_base:#x}-{a_end:#x} (slots {a_slots:?}) overlaps section {b} {b_base:#x}-{b_end:#x} (slots {b_slots:?})"
            )
        })
        .collect();
    format!("overlaps: [{}]; tensors: {tensors}", overlaps.join(", "))
}

/// Bytes of one element of a `synDataType` (a four-bit type rounds up to a byte).
fn element_bytes(data_type: u32) -> u64 {
    match data_type {
        t if t == ffi::syn_type_int64 as u32 || t == ffi::syn_type_uint64 as u32 => 8,
        t if [ffi::syn_type_single, ffi::syn_type_int32, ffi::syn_type_uint32, ffi::syn_type_tf32, ffi::syn_type_hb_float]
            .iter()
            .any(|&k| t == k as u32) =>
        {
            4
        }
        t if [ffi::syn_type_bf16, ffi::syn_type_int16, ffi::syn_type_fp16, ffi::syn_type_uint16, ffi::syn_type_ufp16]
            .iter()
            .any(|&k| t == k as u32) =>
        {
            2
        }
        _ => 1,
    }
}

/// Each binding's upper bound, eight bytes an element (exact sizes need the recipe: `exact_bytes`).
fn binding_bytes(infos: &[ffi::synLaunchTensorInfo]) -> Vec<u64> {
    infos
        .iter()
        .map(|info| {
            let elements: u64 = info.tensorSize.iter().filter(|&&d| d > 0).map(|&d| d as u64).product();
            elements.max(1) * 8
        })
        .collect()
}

/// A data binding's exact bytes from its recipe's type and dimensions. An eager recipe keeps no tensor metadata by
/// name (`synFail`), so this is asked only where the size decides something.
fn tensor_bytes(recipe: ffi::synRecipeHandle, info: &ffi::synLaunchTensorInfo) -> Result<u64, String> {
    if info.tensorName.is_null() {
        return Err("an unnamed binding".into());
    }
    let mut meta = ffi::TensorMetadataInfo { tensorName: info.tensorName, ..Default::default() };
    // SAFETY: one metadata entry naming a tensor of this recipe.
    let status = unsafe { ffi::synTensorRetrieveInfosByName(recipe, 1, &mut meta) };
    if status != ffi::synSuccess {
        // SAFETY: checked non-null above; the recorder's or the manifest's NUL-terminated name.
        let name = unsafe { CStr::from_ptr(info.tensorName) }.to_string_lossy();
        return Err(format!("synTensorRetrieveInfosByName({name}) failed with synStatus {status}"));
    }
    let elements: u64 = meta.dimensionsSize[..meta.dimensions as usize].iter().map(|&d| d as u64).product();
    Ok(elements.max(1) * element_bytes(meta.elementType))
}
