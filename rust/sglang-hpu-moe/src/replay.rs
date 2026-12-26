//! The decode engine's launches: a recipe the bridge compiled, launched again with one `synLaunch` at fixed addresses.
//!
//! The bridge's per-call path walks every input of a compiled program - IValue conversion, backend-tensor wrapping, a
//! hash over storage offsets, base-size fixes - before it reaches `synLaunch` with the same bindings each time (the
//! step's tensors live at fixed addresses). Its launch recorder (`backend/synapse_helpers/graph.cpp` in the bridge,
//! `hpu_launch_recorder_*`) copies one launch out: the recipe handle, its workspace size and every tensor binding.
//! A [`Replay`] owns that copy, its own workspace and stream, and launches it directly.

use crate::synapse::{check, ffi};
use std::ffi::{CStr, CString};

/// One tensor binding of a recorded launch.
pub struct Binding {
    pub name: String,
    pub address: u64,
    pub tensor_type: u32,
    pub id: u64,
}

/// The bridge's recorder, reached through the C ABI of the loaded backend library.
struct Recorder {
    arm: unsafe extern "C" fn(*const libc::c_char),
    disarm: unsafe extern "C" fn(),
    records: unsafe extern "C" fn() -> i64,
    count: unsafe extern "C" fn(i64) -> i64,
    recipe_name: unsafe extern "C" fn(i64) -> *const libc::c_char,
    recipe: unsafe extern "C" fn(i64) -> ffi::synRecipeHandle,
    stream: unsafe extern "C" fn(i64) -> ffi::synStreamHandle,
    join: unsafe extern "C" fn(),
    fence: unsafe extern "C" fn(ffi::synStreamHandle) -> i32,
    fence_from: unsafe extern "C" fn(ffi::synStreamHandle),
    workspace_buffer: unsafe extern "C" fn(u64) -> u64,
    workspace_size: unsafe extern "C" fn(i64) -> u64,
    infos: unsafe extern "C" fn(i64) -> *const ffi::synLaunchTensorInfo,
}

impl Recorder {
    fn get() -> Result<Self, String> {
        const LIBRARY: &CStr = c"libhabana_pytorch_backend.so";
        // SAFETY: RTLD_NOLOAD only returns a library the process already loaded (the bridge, through torch).
        let handle = unsafe { libc::dlopen(LIBRARY.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        if handle.is_null() {
            return Err("the bridge's backend library is not loaded (import habana_frameworks.torch first)".into());
        }
        let symbol = |name: &CStr| -> Result<*mut libc::c_void, String> {
            // SAFETY: a live handle and a NUL-terminated name.
            let address = unsafe { libc::dlsym(handle, name.as_ptr()) };
            if address.is_null() {
                Err(format!("the bridge has no {} (a build without the launch recorder)", name.to_string_lossy()))
            } else {
                Ok(address)
            }
        };
        // SAFETY: the bridge (3rdparty/gaudi-pytorch-bridge, graph.cpp) exports these with exactly these C signatures.
        unsafe {
            Ok(Self {
                arm: std::mem::transmute(symbol(c"hpu_launch_recorder_arm")?),
                disarm: std::mem::transmute(symbol(c"hpu_launch_recorder_disarm")?),
                records: std::mem::transmute(symbol(c"hpu_launch_recorder_records")?),
                count: std::mem::transmute(symbol(c"hpu_launch_recorder_count")?),
                recipe_name: std::mem::transmute(symbol(c"hpu_launch_recorder_recipe_name")?),
                recipe: std::mem::transmute(symbol(c"hpu_launch_recorder_recipe")?),
                stream: std::mem::transmute(symbol(c"hpu_launch_recorder_stream")?),
                join: std::mem::transmute(symbol(c"hpu_join_pipeline")?),
                fence: std::mem::transmute(symbol(c"hpu_fence_into")?),
                fence_from: std::mem::transmute(symbol(c"hpu_fence_from")?),
                workspace_buffer: std::mem::transmute(symbol(c"hpu_workspace_buffer")?),
                workspace_size: std::mem::transmute(symbol(c"hpu_launch_recorder_workspace_size")?),
                infos: std::mem::transmute(symbol(c"hpu_launch_recorder_infos")?),
            })
        }
    }
}

/// Records every bridge launch whose recipe name contains `pattern` (empty: every launch) until [`disarm`]. The
/// bridge's pipeline is drained first, so nothing queued before the arm is recorded.
pub fn arm(pattern: &str) -> Result<(), String> {
    let recorder = Recorder::get()?;
    let pattern = CString::new(pattern).map_err(|e| e.to_string())?;
    // SAFETY: plain C calls; the bridge copies the pattern before returning.
    unsafe {
        (recorder.join)();
        (recorder.arm)(pattern.as_ptr());
    }
    Ok(())
}

/// Stops recording once everything queued so far reached the device; returns how many launches were recorded.
pub fn disarm() -> Result<usize, String> {
    let recorder = Recorder::get()?;
    // SAFETY: plain C calls.
    unsafe {
        (recorder.join)();
        (recorder.disarm)();
        Ok((recorder.records)().max(0) as usize)
    }
}

/// A recorded launch of a bridge recipe, launched again on the bridge's own stream: after the bridge's pipeline has
/// submitted everything queued before it, so it is device-ordered after the bridge's work and before what follows.
pub struct Replay {
    pub recipe_name: String,
    recipe: ffi::synRecipeHandle,
    pub workspace_size: u64,
    names: Vec<CString>,
    infos: Vec<ffi::synLaunchTensorInfo>,
    stream: ffi::synStreamHandle,
    join: unsafe extern "C" fn(),
    fence: unsafe extern "C" fn(ffi::synStreamHandle) -> i32,
    /// Whether the recorded stream is the bridge's compute stream, from the first launch's fence.
    pub on_compute_stream: Option<bool>,
    fence_from: unsafe extern "C" fn(ffi::synStreamHandle),
    workspace_buffer: unsafe extern "C" fn(u64) -> u64,
    /// Device time of one launch in `TIMED_EVERY`: events recorded either side, read back at the next launch (the
    /// previous one is done by then - one step in flight), so timing never waits on the device.
    timing: [ffi::synEventHandle; 2],
    timed: bool,
    launches: u64,
    pub device_seconds: f64,
    pub device_samples: u64,
}

/// Launches between two timed ones. Timing events on every launch cost a one-card decode step ~7 ms (34.8 against
/// 27.6 ms a token, the same suite and build otherwise).
const TIMED_EVERY: u64 = 256;

/// Synapse's `EVENT_COLLECT_TIME` (`synapse_api_types.h`, `eventCreateFlags`).
const EVENT_COLLECT_TIME: u32 = 1;

// SAFETY: the handles are process-wide Synapse objects; a Replay is used from one thread at a time.
unsafe impl Send for Replay {}

impl Replay {
    /// Recorded launch `index` (in launch order since [`arm`]), or `None` if there is no such record.
    pub fn take(device: ffi::synDeviceId, index: usize) -> Result<Option<Self>, String> {
        let recorder = Recorder::get()?;
        let index = index as i64;
        // SAFETY: the recorder's pointers stay valid until the next arm; everything is copied out here.
        unsafe {
            let count = (recorder.count)(index);
            if count < 0 {
                return Ok(None);
            }
            if (recorder.recipe)(index).is_null() {
                return Err(format!("record {index} is a collective or a copy, not a recipe launch (program.rs replays those)"));
            }
            let recorded = std::slice::from_raw_parts((recorder.infos)(index), count as usize);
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
            let stream = (recorder.stream)(index);
            if stream.is_null() {
                return Err(format!("record {index} has no stream"));
            }
            let mut timing: [ffi::synEventHandle; 2] = [std::ptr::null_mut(); 2];
            for event in timing.iter_mut() {
                check("synEventCreate", ffi::synEventCreate(event, device, EVENT_COLLECT_TIME)).map_err(|e| e.to_string())?;
            }
            Ok(Some(Self {
                recipe_name: CStr::from_ptr((recorder.recipe_name)(index)).to_string_lossy().into_owned(),
                recipe: (recorder.recipe)(index),
                workspace_size: (recorder.workspace_size)(index),
                names,
                infos,
                stream,
                join: recorder.join,
                fence: recorder.fence,
                on_compute_stream: None,
                fence_from: recorder.fence_from,
                workspace_buffer: recorder.workspace_buffer,
                timing,
                timed: false,
                launches: 0,
                device_seconds: 0.0,
                device_samples: 0,
            }))
        }
    }

    pub fn bindings(&self) -> Vec<Binding> {
        self.infos
            .iter()
            .zip(&self.names)
            .map(|(info, name)| Binding {
                name: name.to_string_lossy().into_owned(),
                address: info.pTensorAddress,
                tensor_type: info.tensorType as u32,
                id: info.tensorId,
            })
            .collect()
    }

    /// Points binding `index` at another device buffer of the same size (an engine's fixed working tensor).
    pub fn set_address(&mut self, index: usize, address: u64) -> Result<(), String> {
        let info = self.infos.get_mut(index).ok_or_else(|| format!("no binding {index}"))?;
        info.pTensorAddress = address;
        Ok(())
    }

    pub fn launch(&mut self) -> Result<(), String> {
        // SAFETY: the bindings point at live device buffers the caller keeps for this replay's lifetime; the
        // workspace is the bridge's own, current at this launch (it moves when it grows).
        unsafe {
            (self.join)();
            // Its inputs are written by the bridge's compute and copy streams, ordered only for the bridge's own launches.
            let on_compute = (self.fence)(self.stream) == 1;
            self.on_compute_stream.get_or_insert(on_compute);
            if self.timed {
                self.timed = false;
                let mut nanoseconds = 0u64;
                // Not done yet (a launch issued before the last one finished) is a sample skipped, not an error.
                if ffi::synEventElapsedTime(&mut nanoseconds, self.timing[0], self.timing[1]) == ffi::synSuccess {
                    self.device_seconds += nanoseconds as f64 * 1e-9;
                    self.device_samples += 1;
                }
            }
            let workspace = if self.workspace_size > 0 { (self.workspace_buffer)(self.workspace_size) } else { 0 };
            let timing = self.launches % TIMED_EVERY == 0;
            self.launches += 1;
            if timing {
                check("synEventRecord", ffi::synEventRecord(self.timing[0], self.stream)).map_err(|e| e.to_string())?;
            }
            check(
                "synLaunch",
                ffi::synLaunch(self.stream, self.infos.as_ptr(), self.infos.len() as u32, workspace, self.recipe, 0),
            )
            .map_err(|e| e.to_string())?;
            // The bridge's work queued next (the engram producers, the copies of its outputs) reads what it writes.
            (self.fence_from)(self.stream);
            if timing {
                check("synEventRecord", ffi::synEventRecord(self.timing[1], self.stream)).map_err(|e| e.to_string())?;
                self.timed = true;
            }
            Ok(())
        }
    }

    pub fn synchronize(&self) -> Result<(), String> {
        // SAFETY: a live stream.
        unsafe { check("synStreamSynchronize", ffi::synStreamSynchronize(self.stream)).map_err(|e| e.to_string()) }
    }
}

impl Drop for Replay {
    fn drop(&mut self) {
        for event in self.timing {
            // SAFETY: events this replay created; a failed destroy at teardown has nothing left to protect.
            unsafe {
                let _ = ffi::synEventDestroy(event);
            }
        }
    }
}
