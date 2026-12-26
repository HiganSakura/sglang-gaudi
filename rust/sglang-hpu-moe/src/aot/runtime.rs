//! A recipe compiled ahead of time, read back (`synRecipeDeSerialize`) and launched at caller addresses.

use std::collections::HashMap;
use std::ffi::{CStr, CString};

use crate::synapse::{check, ffi};

unsafe extern "C" {
    /// `bridge_order.cpp`: the bridge's ordering hooks, their C++ exceptions caught. Phase 0 before a launch (join
    /// the eager pipeline, fence the bridge's streams into `stream`), 1 after (fence `stream` into the bridge's).
    /// Returns null, or the failure's message.
    fn sglang_aot_order(stream: *mut std::ffi::c_void, phase: i32) -> *const std::ffi::c_char;
}

fn bridge_order(stream: ffi::synStreamHandle, phase: i32) -> Result<(), String> {
    // SAFETY: the shim catches every exception; `stream` is the bridge's compute stream.
    let error = unsafe { sglang_aot_order(stream.cast(), phase) };
    if error.is_null() {
        Ok(())
    } else {
        // SAFETY: a NUL-terminated message the shim keeps until its next call on this thread.
        Err(format!("the bridge's stream ordering failed: {}", unsafe { CStr::from_ptr(error) }.to_string_lossy()))
    }
}

/// One tensor a launch binds: a persistent tensor of the graph, by the name it was built with.
#[derive(Clone, Debug)]
pub struct LaunchTensor {
    pub name: String,
    pub id: u64,
    pub kind: ffi::synTensorType,
    pub dtype: ffi::synDataType,
    /// Synapse order, innermost first.
    pub sizes: Vec<u64>,
    pub is_input: bool,
}

/// A recipe read back from its file: its launch tensors and workspace size. Immutable; a `Program` launches it with
/// bindings of its own, so one recipe serves every layer of its shape.
pub struct Recipe {
    recipe: ffi::synRecipeHandle,
    tensors: Vec<LaunchTensor>,
    workspace_size: u64,
}

// SAFETY: the recipe handle is immutable once deserialized; Synapse launches it from any thread.
unsafe impl Send for Recipe {}
unsafe impl Sync for Recipe {}

impl Recipe {
    pub fn load(path: &str) -> Result<Self, String> {
        let c_path = CString::new(path).map_err(|e| e.to_string())?;
        let mut recipe: ffi::synRecipeHandle = std::ptr::null_mut();
        let mut count = 0u32;
        let mut workspace_size = 0u64;
        // SAFETY: out-pointers and a NUL-terminated path; the recipe is live for the queries.
        unsafe {
            check("synRecipeDeSerialize", ffi::synRecipeDeSerialize(&mut recipe, c_path.as_ptr()))
                .map_err(|e| format!("{path}: {e}"))?;
            check("synTensorRetrieveLaunchAmount", ffi::synTensorRetrieveLaunchAmount(recipe, &mut count))
                .map_err(|e| e.to_string())?;
            check("synWorkspaceGetSize", ffi::synWorkspaceGetSize(&mut workspace_size, recipe)).map_err(|e| e.to_string())?;
        }
        let mut ids = vec![0u64; count as usize];
        let mut retrieved = vec![ffi::synRetrievedLaunchTensorInfo::default(); count as usize];
        // SAFETY: both arrays hold `count` entries.
        unsafe {
            check("synTensorRetrieveLaunchIds", ffi::synTensorRetrieveLaunchIds(recipe, ids.as_mut_ptr(), count))
                .map_err(|e| e.to_string())?;
            for (info, &id) in retrieved.iter_mut().zip(&ids) {
                info.tensorId = id;
            }
            check(
                "synTensorRetrieveLaunchInfoById",
                ffi::synTensorRetrieveLaunchInfoById(recipe, count, retrieved.as_mut_ptr()),
            )
            .map_err(|e| e.to_string())?;
        }
        let tensors = retrieved
            .iter()
            .map(|info| {
                let dims = info.tensorDims as usize;
                LaunchTensor {
                    // SAFETY: Synapse NUL-terminates the fixed-size name.
                    name: unsafe { CStr::from_ptr(info.tensorName.as_ptr()) }.to_string_lossy().into_owned(),
                    id: info.tensorId,
                    kind: info.tensorType,
                    dtype: info.tensorDataType,
                    sizes: info.tensorMaxSize[..dims].iter().map(|&s| s as u64).collect(),
                    is_input: info.isInput != 0,
                }
            })
            .collect();
        Ok(Self { recipe, tensors, workspace_size })
    }

    pub fn tensors(&self) -> &[LaunchTensor] {
        &self.tensors
    }

    /// The launch tensors a caller binds, by base name, once each: the in-place copies (`<name>#<n>`) follow their
    /// base, which a graph that only writes a tensor (never reads it as given) does not list itself.
    pub fn bindable(&self) -> Vec<(&str, &LaunchTensor)> {
        let mut seen = std::collections::HashSet::new();
        self.tensors
            .iter()
            .map(|t| (t.name.split('#').next().unwrap(), t))
            .filter(|(base, _)| seen.insert(*base))
            .collect()
    }

    pub fn workspace_size(&self) -> u64 {
        self.workspace_size
    }
}

impl Drop for Recipe {
    fn drop(&mut self) {
        // SAFETY: the recipe is ours; no program holding it is launching (programs hold it by Arc).
        unsafe {
            ffi::synRecipeDestroy(self.recipe);
        }
    }
}

/// One launch of a program: a recipe and the address of every launch tensor.
struct Launch {
    recipe: std::sync::Arc<Recipe>,
    // `infos[i].tensorName` points into `names[i]`.
    _names: Vec<CString>,
    infos: Vec<ffi::synLaunchTensorInfo>,
}

/// A BF16 collective between two launches, on the launches' stream (`program.rs` issues recorded ones the same way).
#[derive(Clone, Copy, Debug)]
enum Collective {
    /// Sums `count` elements at `address` across the communicator's ranks, in place.
    AllReduce { address: u64, count: u64 },
    /// Every rank's `count` elements at `send`, concatenated rank by rank at `receive`.
    AllGather { send: u64, receive: u64, count: u64 },
}

enum Item {
    Launch(Launch),
    Collective { collective: Collective, comm: usize },
    /// A collective on the program's collective stream, after the launches before it on the launch stream
    /// (`ready` recorded there), overlapping the launches after it; `done` marks its end for a `Join`.
    AsyncCollective { collective: Collective, comm: usize, ready: ffi::synEventHandle, done: ffi::synEventHandle },
    /// The launch stream waits for an async collective (`done`) before the items after it.
    Join { done: ffi::synEventHandle },
}

/// The device of the process's acquired card (the bridge acquires one card a process, as id 0).
const DEVICE: ffi::synDeviceId = 0;

/// A step as a sequence of recipe launches, each with its own bindings (a layer's weights, caches and activation
/// buffers), and the collectives between them, issued together on one stream between the bridge's work before and
/// after.
#[derive(Default)]
pub struct Program {
    items: Vec<Item>,
    workspace_size: u64,
    hccl: Option<crate::program::Hccl>,
    /// The stream async collectives run on, created at the first one.
    collective_stream: Option<usize>,
    /// Async collectives not yet joined, by token.
    pending: Vec<usize>,
}

// SAFETY: the launch infos hold device addresses and pointers into the program's own names; launches are serialized
// by the caller (`&self` launches are not run concurrently on one program). HCCL handles are process-wide.
unsafe impl Send for Program {}

impl Program {
    /// Appends a launch of `recipe` with `addresses` (every bindable tensor's base name; in-place copies follow it).
    pub fn push(&mut self, recipe: std::sync::Arc<Recipe>, addresses: &HashMap<String, u64>) -> Result<(), String> {
        let mut names = Vec::with_capacity(recipe.tensors.len());
        let mut infos = Vec::with_capacity(recipe.tensors.len());
        for tensor in &recipe.tensors {
            let base = tensor.name.split('#').next().unwrap();
            let address = *addresses.get(base).ok_or_else(|| format!("launch tensor {base} is not bound"))?;
            let name = CString::new(tensor.name.clone()).map_err(|e| e.to_string())?;
            let mut info = ffi::synLaunchTensorInfo::default();
            info.tensorName = name.as_ptr();
            info.pTensorAddress = address;
            info.tensorType = tensor.kind;
            info.tensorId = tensor.id;
            for (slot, &size) in info.tensorSize.iter_mut().zip(&tensor.sizes) {
                *slot = size as _;
            }
            names.push(name);
            infos.push(info);
        }
        self.workspace_size = self.workspace_size.max(recipe.workspace_size);
        self.items.push(Item::Launch(Launch { recipe, _names: names, infos }));
        Ok(())
    }

    /// Appends an in-place BF16 sum of `count` elements at `address` over `comm` (an HCCL communicator handle).
    pub fn push_all_reduce(&mut self, address: u64, count: u64, comm: u64) -> Result<(), String> {
        self.push_collective(Collective::AllReduce { address, count }, comm)
    }

    /// Appends a BF16 all-gather of `count` elements a rank from `send` to `receive` over `comm`.
    pub fn push_all_gather(&mut self, send: u64, receive: u64, count: u64, comm: u64) -> Result<(), String> {
        self.push_collective(Collective::AllGather { send, receive, count }, comm)
    }

    fn push_collective(&mut self, collective: Collective, comm: u64) -> Result<(), String> {
        self.check_comm(comm)?;
        self.items.push(Item::Collective { collective, comm: comm as usize });
        Ok(())
    }

    fn check_comm(&mut self, comm: u64) -> Result<(), String> {
        if comm == 0 {
            return Err("a collective needs an HCCL communicator".into());
        }
        if self.hccl.is_none() {
            self.hccl = Some(crate::program::Hccl::get()?);
        }
        Ok(())
    }

    /// Appends an in-place BF16 sum like `push_all_reduce` that overlaps the launches pushed after it; returns the
    /// token a later `push_join` waits on. Every async collective must be joined before the program ends.
    pub fn push_all_reduce_async(&mut self, address: u64, count: u64, comm: u64) -> Result<usize, String> {
        self.check_comm(comm)?;
        if self.collective_stream.is_none() {
            let mut stream: ffi::synStreamHandle = std::ptr::null_mut();
            // SAFETY: an out-pointer for a new stream on the process's card.
            unsafe { check("synStreamCreateGeneric", ffi::synStreamCreateGeneric(&mut stream, DEVICE, 0)).map_err(|e| e.to_string())? };
            self.collective_stream = Some(stream as usize);
        }
        let mut events: [ffi::synEventHandle; 2] = [std::ptr::null_mut(); 2];
        for event in events.iter_mut() {
            // SAFETY: an out-pointer for a new event on the card.
            unsafe { check("synEventCreate", ffi::synEventCreate(event, DEVICE, 0)).map_err(|e| e.to_string())? };
        }
        let collective = Collective::AllReduce { address, count };
        self.items.push(Item::AsyncCollective { collective, comm: comm as usize, ready: events[0], done: events[1] });
        let token = self.items.len() - 1;
        self.pending.push(token);
        Ok(token)
    }

    /// The launches after this wait for the async collective `token`.
    pub fn push_join(&mut self, token: usize) -> Result<(), String> {
        let position = self.pending.iter().position(|&t| t == token).ok_or_else(|| format!("no pending async collective {token}"))?;
        self.pending.remove(position);
        let Item::AsyncCollective { done, .. } = self.items[token] else { unreachable!() };
        self.items.push(Item::Join { done });
        Ok(())
    }

    pub fn workspace_size(&self) -> u64 {
        self.workspace_size
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Launches every step on `stream` (the bridge's compute stream) with `workspace`, ordered after the work the
    /// bridge queued (inputs it wrote) and before the work it queues next (readers of the outputs).
    pub fn launch(&self, stream: ffi::synStreamHandle, workspace: u64) -> Result<(), String> {
        self.launch_after(stream, workspace, &[])
    }

    /// `launch` after copying `copies` (pinned host address, card address, bytes) to the card on the same stream:
    /// an input the host makes just before the launch is then in stream order with it (a torch copy would run on the
    /// bridge's DMA stream, unordered against this one).
    pub fn launch_after(&self, stream: ffi::synStreamHandle, workspace: u64, copies: &[(u64, u64, u64)]) -> Result<(), String> {
        if self.workspace_size > 0 && workspace == 0 {
            return Err(format!("the program needs {} bytes of workspace", self.workspace_size));
        }
        if !self.pending.is_empty() {
            return Err(format!("async collectives {:?} are never joined", self.pending));
        }
        bridge_order(stream, 0)?;
        for &(source, target, bytes) in copies {
            // SAFETY: the caller's pinned host buffer and card buffer, alive until the copy is done.
            unsafe {
                check("synMemCopyAsync", ffi::synMemCopyAsync(stream, source, bytes, target, ffi::HOST_TO_DRAM))
                    .map_err(|e| e.to_string())?;
            }
        }
        for (index, item) in self.items.iter().enumerate() {
            match item {
                Item::Launch(launch) => {
                    let workspace = if launch.recipe.workspace_size > 0 { workspace } else { 0 };
                    // SAFETY: the infos (and the names they point to) live in self; the recipe is held by Arc.
                    unsafe {
                        check(
                            "synLaunch",
                            ffi::synLaunch(stream, launch.infos.as_ptr(), launch.infos.len() as u32, workspace, launch.recipe.recipe, 0),
                        )
                        .map_err(|e| format!("item {index}: {e}"))?;
                    }
                }
                Item::Collective { collective, comm } => {
                    self.issue(*collective, *comm, stream).map_err(|e| format!("item {index}: {e}"))?;
                }
                Item::AsyncCollective { collective, comm, ready, done } => {
                    let side = self.collective_stream.expect("an async collective creates the stream") as ffi::synStreamHandle;
                    // SAFETY: events and streams of this card, alive for the program's lifetime.
                    unsafe {
                        check("synEventRecord", ffi::synEventRecord(*ready, stream)).map_err(|e| e.to_string())?;
                        check("synStreamWaitEvent", ffi::synStreamWaitEvent(side, *ready, 0)).map_err(|e| e.to_string())?;
                    }
                    self.issue(*collective, *comm, side).map_err(|e| format!("item {index}: {e}"))?;
                    // SAFETY: as above.
                    unsafe { check("synEventRecord", ffi::synEventRecord(*done, side)).map_err(|e| e.to_string())? };
                }
                Item::Join { done } => {
                    // SAFETY: as above.
                    unsafe { check("synStreamWaitEvent", ffi::synStreamWaitEvent(stream, *done, 0)).map_err(|e| e.to_string())? };
                }
            }
        }
        bridge_order(stream, 1)
    }

    fn issue(&self, collective: Collective, comm: usize, stream: ffi::synStreamHandle) -> Result<(), String> {
        let hccl = self.hccl.as_ref().expect("a program with a collective holds HCCL");
        let stream_word = stream as usize;
        use crate::program::{HCCL_BF16, HCCL_SUM};
        // SAFETY: the caller keeps the buffers alive for the program's lifetime; HCCL orders the collective on
        // `stream` after the work queued there before it.
        let status = unsafe {
            match collective {
                Collective::AllReduce { address, count } => (hccl.all_reduce)(
                    address as *const libc::c_void,
                    address as *mut libc::c_void,
                    count as usize,
                    HCCL_BF16,
                    HCCL_SUM,
                    comm,
                    stream_word,
                ),
                Collective::AllGather { send, receive, count } => (hccl.all_gather)(
                    send as *const libc::c_void,
                    receive as *mut libc::c_void,
                    count as usize,
                    HCCL_BF16,
                    comm,
                    stream_word,
                ),
            }
        };
        if status != 0 {
            return Err(format!("{collective:?} failed with HCCL status {status}"));
        }
        Ok(())
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        for item in &self.items {
            if let Item::AsyncCollective { ready, done, .. } = item {
                // SAFETY: events this program created; no launch of it is in flight once it is dropped.
                unsafe {
                    ffi::synEventDestroy(*ready);
                    ffi::synEventDestroy(*done);
                }
            }
        }
        if let Some(stream) = self.collective_stream {
            // SAFETY: the stream this program created.
            unsafe { ffi::synStreamDestroy(stream as ffi::synStreamHandle) };
        }
    }
}
