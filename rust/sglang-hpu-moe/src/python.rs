//! The CPU expert lane as a Python class: `sglang.srt.hardware_backend.hpu._native_moe.ExpertLane`.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use std::sync::{Arc, Mutex};

use crate::lane::Lane;
use crate::mailbox::{server_affinity_bits as server_bits, DeviceReader as Reader, Endpoint, Server};
use crate::mxfp4::MAX_TOKENS;

/// Computes a layer's missed routed experts on the host, from the checkpoint's MXFP4 tensors, on its own thread pool.
#[pyclass]
struct ExpertLane {
    lane: Arc<Lane>,
}

#[pymethods]
impl ExpertLane {
    #[new]
    fn new(checkpoint_dir: &str, threads: usize) -> PyResult<Self> {
        Ok(Self { lane: Arc::new(Lane::open(checkpoint_dir, threads).map_err(PyRuntimeError::new_err)?) })
    }

    /// `out[row] = sum of weights[i] * expert(x[row])` over the misses `(rows[i], experts[i], weights[i])` of `layer`.
    /// `x` is the layer's MoE input, `[rows, hidden]` float32; the result has its shape.
    fn compute<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        rows: Vec<usize>,
        experts: Vec<usize>,
        weights: Vec<f32>,
        x: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
        let shape = x.shape().to_vec();
        let hidden = self.lane.hidden;
        if shape[1] != hidden {
            return Err(PyValueError::new_err(format!("x is [{}, {}], the experts take {}", shape[0], shape[1], hidden)));
        }
        if rows.len() != experts.len() || rows.len() != weights.len() {
            return Err(PyValueError::new_err("rows, experts and weights must have one entry a miss"));
        }
        let x = x.as_slice()?.to_vec();
        let out = py.detach(|| self.lane.run(layer, &rows, &experts, &weights, &x, shape[0]));
        PyArray1::from_vec(py, out).reshape([shape[0], hidden])
    }

    #[getter]
    fn max_rows(&self) -> usize {
        MAX_TOKENS
    }
}

/// The decode step's host side (`mailbox.rs`): answers every bound layer's in-graph wait with the experts its card
/// does not hold. `doorbells` is the `[layers, 64]` int32 doorbells tensor; `endpoints` is one
/// `(layer, mailbox, rows, flag, table)` a doorbell row. Addresses are fixed device addresses
/// (`custom_op::dsv41_fixed_address`). `misses_per_row` bounds the experts the lane computes for a row of a layer, its
/// heaviest misses: 6 is exact, fewer is inexact routing, counted in `stats`.
#[pyclass]
struct MissServer {
    server: Server,
}

#[pymethods]
impl MissServer {
    #[new]
    fn new(
        lane: &ExpertLane,
        device: u32,
        doorbells: u64,
        endpoints: Vec<(usize, u64, u64, u64, Vec<i32>)>,
        misses_per_row: usize,
    ) -> Self {
        let endpoints = endpoints
            .into_iter()
            .map(|(layer, mailbox, rows, flag, table)| Endpoint { layer, mailbox, rows, flag, table })
            .collect();
        Self { server: Server::start(device, doorbells, endpoints, lane.lane.clone(), misses_per_row) }
    }

    /// `(answers, misses, dropped, dropped_weight, routed_weight, answer_seconds, lane_seconds)`; raises if the server
    /// thread failed.
    fn stats(&self) -> PyResult<(u64, u64, u64, f64, f64, f64, f64)> {
        let stats = self.server.stats();
        if let Some(error) = stats.error {
            return Err(PyRuntimeError::new_err(format!("the host-wait server failed: {error}")));
        }
        Ok((
            stats.answers,
            stats.misses,
            stats.dropped,
            stats.dropped_weight,
            stats.routed_weight,
            stats.answer_seconds,
            stats.lane_seconds,
        ))
    }

    /// Answers for a layer whose routed experts the card all held (nothing for the lane).
    fn zero_miss_answers(&self) -> u64 {
        self.server.stats().zero_miss_answers
    }

    /// How often each expert was routed since the server started, one list an endpoint, by global expert id.
    fn demand(&self) -> Vec<Vec<u64>> {
        self.server.stats().demand
    }

    fn stop(&mut self) {
        self.server.stop();
    }
}

/// Reads device words into the host through the server's own DMA path (no bridge stream, no device-side wait).
#[pyclass]
struct DeviceReader {
    reader: Mutex<Reader>,
}

#[pymethods]
impl DeviceReader {
    #[new]
    fn new(device: u32, words: usize) -> PyResult<Self> {
        Ok(Self { reader: Mutex::new(Reader::new(device, words).map_err(PyRuntimeError::new_err)?) })
    }

    /// `count` int32 words at the device `address`.
    fn read_i32(&self, address: u64, count: usize) -> PyResult<Vec<i32>> {
        self.reader.lock().unwrap().read_i32(address, count).map_err(PyRuntimeError::new_err)
    }
}

/// A recipe the bridge compiled, launched again with one `synLaunch` at fixed addresses (`replay.rs`).
/// A whole recorded step - recipe launches, collectives and device copies - launched again from Rust
/// (`program.rs`). Recorded with `RecipeReplay.arm` / `disarm` around one step.
#[pyclass]
struct StepProgram {
    program: Mutex<crate::program::Program>,
}

#[pymethods]
impl StepProgram {
    /// Every record since the last arm, as one program.
    #[staticmethod]
    fn take(device: u32) -> PyResult<Self> {
        let program = crate::program::Program::take(device).map_err(PyRuntimeError::new_err)?;
        Ok(Self { program: Mutex::new(program) })
    }

    /// A program `save` wrote to `dir`, launched on `stream` with its collectives on `comm` (`handles` of a program
    /// recorded in this process); addresses are bound with `set_address`.
    #[staticmethod]
    fn load(device: u32, dir: &str, saved: &str, stream: u64, comm: u64) -> PyResult<Self> {
        let program = crate::program::Program::load(device, dir, saved, stream, comm).map_err(PyRuntimeError::new_err)?;
        Ok(Self { program: Mutex::new(program) })
    }

    /// Writes the recipes to `dir` and returns the program without its addresses, as JSON.
    fn save(&self, dir: &str) -> PyResult<String> {
        self.program.lock().unwrap().save(dir).map_err(PyRuntimeError::new_err)
    }

    /// `(stream, communicator)`.
    fn handles(&self) -> (u64, u64) {
        self.program.lock().unwrap().handles()
    }

    /// `(launches, collectives, copies)`.
    fn counts(&self) -> (usize, usize, usize) {
        self.program.lock().unwrap().counts()
    }

    fn names(&self) -> Vec<String> {
        self.program.lock().unwrap().names()
    }

    /// `[(kind, recipe handle or count)]`: what two recordings of one step must agree on.
    fn signature(&self) -> Vec<(u64, u64)> {
        self.program.lock().unwrap().signature()
    }

    /// `[(item, slot, address, bytes, kind, tensor_type)]`: every address the program uses, in item order; `bytes`
    /// is an upper bound for a launch binding; `world` is the collectives' rank count.
    fn uses(&self, world: u64) -> PyResult<Vec<(usize, usize, u64, u64, &'static str, u32)>> {
        let uses = self.program.lock().unwrap().uses(world).map_err(PyRuntimeError::new_err)?;
        Ok(uses.into_iter().map(|u| (u.item, u.slot, u.address, u.bytes, u.kind, u.tensor_type)).collect())
    }

    /// `[(item, slot, offset)]`: each launch data binding's offset in its recipe section.
    fn section_offsets(&self) -> PyResult<Vec<(usize, usize, u64)>> {
        self.program.lock().unwrap().section_offsets().map_err(PyRuntimeError::new_err)
    }

    fn set_address(&self, item: usize, slot: usize, address: u64) -> PyResult<()> {
        self.program.lock().unwrap().set_address(item, slot, address).map_err(PyValueError::new_err)
    }

    /// `[(host source, device target, bytes)]` copied on the program's stream ahead of its items at each launch.
    fn set_host_copies(&self, copies: Vec<(u64, u64, u64)>) {
        self.program.lock().unwrap().set_host_copies(copies)
    }

    /// `(join, fence, launch)` host seconds since the last call (the launch's total, join and fence included).
    fn take_host_split(&self) -> (f64, f64, f64) {
        let [join, fence, total] = self.program.lock().unwrap().take_host_split();
        (join, fence, total)
    }

    fn exact_bytes(&self, item: usize, slot: usize) -> PyResult<u64> {
        self.program.lock().unwrap().exact_bytes(item, slot).map_err(PyRuntimeError::new_err)
    }

    fn workspace_size(&self) -> u64 {
        self.program.lock().unwrap().workspace_size()
    }

    fn set_workspace(&self, address: u64) {
        self.program.lock().unwrap().set_workspace(address)
    }

    /// Launches the step without the GIL: a full device queue blocks synLaunch, and the scheduler's overlap thread
    /// prepares the next step in Python meanwhile.
    fn launch(&self, py: Python<'_>) -> PyResult<()> {
        // The program holds raw device pointers and is not Send; its Mutex outlives this call.
        let program = &self.program as *const Mutex<crate::program::Program> as usize;
        py.detach(move || {
            // SAFETY: `self` is borrowed for the whole call, so the Mutex is alive; the Mutex serialises access.
            let program = unsafe { &*(program as *const Mutex<crate::program::Program>) };
            program.lock().unwrap().launch()
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// `(samples, seconds)`: device time of the timed launches so far (one in 256).
    fn device_time(&self) -> (u64, f64) {
        let program = self.program.lock().unwrap();
        (program.device_samples, program.device_seconds)
    }

    fn synchronize(&self) -> PyResult<()> {
        self.program.lock().unwrap().synchronize().map_err(PyRuntimeError::new_err)
    }
}

#[pyclass]
struct RecipeReplay {
    replay: Mutex<crate::replay::Replay>,
}

#[pymethods]
impl RecipeReplay {
    /// Records every bridge launch whose recipe name contains `pattern` (empty: every launch) until `disarm`.
    #[staticmethod]
    fn arm(pattern: &str) -> PyResult<()> {
        crate::replay::arm(pattern).map_err(PyRuntimeError::new_err)
    }

    /// Stops recording; returns how many launches were recorded since `arm`.
    #[staticmethod]
    fn disarm() -> PyResult<usize> {
        crate::replay::disarm().map_err(PyRuntimeError::new_err)
    }

    /// Recorded launch `index` (in launch order since `arm`), or None if there is no such record.
    #[staticmethod]
    #[pyo3(signature = (device, index=0))]
    fn take(device: u32, index: usize) -> PyResult<Option<Self>> {
        let replay = crate::replay::Replay::take(device, index).map_err(PyRuntimeError::new_err)?;
        Ok(replay.map(|replay| Self { replay: Mutex::new(replay) }))
    }

    #[getter]
    fn recipe_name(&self) -> String {
        self.replay.lock().unwrap().recipe_name.clone()
    }

    #[getter]
    fn workspace_size(&self) -> u64 {
        self.replay.lock().unwrap().workspace_size
    }

    /// `[(name, address, tensor_type, id)]`, in launch order.
    fn bindings(&self) -> Vec<(String, u64, u32, u64)> {
        self.replay.lock().unwrap().bindings().into_iter().map(|b| (b.name, b.address, b.tensor_type, b.id)).collect()
    }

    fn set_address(&self, index: usize, address: u64) -> PyResult<()> {
        self.replay.lock().unwrap().set_address(index, address).map_err(PyValueError::new_err)
    }

    fn launch(&self) -> PyResult<()> {
        self.replay.lock().unwrap().launch().map_err(PyRuntimeError::new_err)
    }

    /// `(samples, seconds)`: device time of the timed launches so far (one in 256), each from just before it to just
    /// after it.
    fn device_time(&self) -> (u64, f64) {
        let replay = self.replay.lock().unwrap();
        (replay.device_samples, replay.device_seconds)
    }

    fn synchronize(&self) -> PyResult<()> {
        self.replay.lock().unwrap().synchronize().map_err(PyRuntimeError::new_err)
    }

    /// Whether the recorded stream is the bridge's compute stream (None before the first launch).
    fn on_compute_stream(&self) -> Option<bool> {
        self.replay.lock().unwrap().on_compute_stream
    }

    /// Host seconds a launch, the median of `count` launches issued back to back (synchronized after).
    fn time_launches(&self, count: usize) -> PyResult<f64> {
        let mut replay = self.replay.lock().unwrap();
        let mut seconds = Vec::with_capacity(count);
        for _ in 0..count {
            let start = std::time::Instant::now();
            replay.launch().map_err(PyRuntimeError::new_err)?;
            seconds.push(start.elapsed().as_secs_f64());
        }
        replay.synchronize().map_err(PyRuntimeError::new_err)?;
        seconds.sort_by(f64::total_cmp);
        Ok(seconds.get(count / 2).copied().unwrap_or(0.0))
    }
}

/// `(server bit, another bit)`: the host-wait server's affinity and one a bridge stream can take instead
/// (`mailbox::server_affinity_bits`).
/// Maps `bytes` of host memory at `address` for the card's DMA (`synHostMap`), once per buffer for its lifetime: a
/// program's host copy (`StepProgram.set_host_copies`) reads its source through the mapping.
#[pyfunction]
fn host_map(device: u32, address: u64, bytes: u64) -> PyResult<()> {
    // SAFETY: the caller keeps the buffer alive and mapped for as long as copies read it.
    let status = unsafe { crate::synapse::ffi::synHostMap(device, bytes, address as *const std::os::raw::c_void) };
    if status != crate::synapse::ffi::synSuccess {
        return Err(PyRuntimeError::new_err(format!("synHostMap of {bytes} bytes failed: {status}")));
    }
    Ok(())
}

#[pyfunction]
fn server_affinity_bits(device: u32) -> PyResult<(u64, u64)> {
    server_bits(device).map_err(PyRuntimeError::new_err)
}

/// A hot-path recipe compiled ahead of time (`crate::aot`), read back from its file. Launched through `AotProgram`,
/// which binds it per launch, so one recipe serves every layer of its shape.
#[pyclass]
struct AotRecipe {
    recipe: std::sync::Arc<crate::aot::Recipe>,
}

#[pymethods]
impl AotRecipe {
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let recipe = crate::aot::Recipe::load(path).map_err(PyRuntimeError::new_err)?;
        Ok(Self { recipe: std::sync::Arc::new(recipe) })
    }

    /// `[(name, synDataType, sizes innermost first, is_input)]` of the launch tensors a caller binds (the copies a
    /// graph writes in place follow their base).
    fn tensors(&self) -> Vec<(String, u32, Vec<u64>, bool)> {
        self.recipe.bindable().iter().map(|(base, t)| (base.to_string(), t.dtype as u32, t.sizes.clone(), t.is_input)).collect()
    }

    fn workspace_size(&self) -> u64 {
        self.recipe.workspace_size()
    }
}

/// A step as a sequence of AOT recipe launches, each with its own bindings, issued on one stream in one call.
#[pyclass]
struct AotProgram {
    program: Mutex<crate::aot::Program>,
}

#[pymethods]
impl AotProgram {
    #[new]
    fn new() -> Self {
        Self { program: Mutex::new(crate::aot::Program::default()) }
    }

    /// Appends a launch of `recipe` with `addresses` {launch tensor name: card address} (every one it binds).
    fn push(&self, recipe: &AotRecipe, addresses: std::collections::HashMap<String, u64>) -> PyResult<()> {
        self.program.lock().unwrap().push(recipe.recipe.clone(), &addresses).map_err(PyValueError::new_err)
    }

    /// Appends an in-place BF16 sum of `count` elements at card address `address` over HCCL communicator `comm`.
    fn push_all_reduce(&self, address: u64, count: u64, comm: u64) -> PyResult<()> {
        self.program.lock().unwrap().push_all_reduce(address, count, comm).map_err(PyRuntimeError::new_err)
    }

    /// Appends an in-place BF16 sum like `push_all_reduce` on a second stream, overlapping the launches pushed after
    /// it until `push_join(token)`; returns that token.
    fn push_all_reduce_async(&self, address: u64, count: u64, comm: u64) -> PyResult<usize> {
        self.program.lock().unwrap().push_all_reduce_async(address, count, comm).map_err(PyRuntimeError::new_err)
    }

    /// The launches pushed after this wait for the async all-reduce `token`.
    fn push_join(&self, token: usize) -> PyResult<()> {
        self.program.lock().unwrap().push_join(token).map_err(PyValueError::new_err)
    }

    /// Appends a BF16 all-gather of `count` elements a rank from `send` to `receive` (rank-major) over `comm`.
    fn push_all_gather(&self, send: u64, receive: u64, count: u64, comm: u64) -> PyResult<()> {
        self.program.lock().unwrap().push_all_gather(send, receive, count, comm).map_err(PyRuntimeError::new_err)
    }

    fn workspace_size(&self) -> u64 {
        self.program.lock().unwrap().workspace_size()
    }

    fn __len__(&self) -> usize {
        self.program.lock().unwrap().len()
    }

    /// `launch` after copying `copies` [(pinned host address, card address, bytes)] on the same stream.
    fn launch_after(&self, py: Python<'_>, stream: u64, workspace: u64, copies: Vec<(u64, u64, u64)>) -> PyResult<()> {
        let program = &self.program as *const Mutex<crate::aot::Program> as usize;
        py.detach(move || {
            // SAFETY: as in `launch`.
            let program = unsafe { &*(program as *const Mutex<crate::aot::Program>) };
            program.lock().unwrap().launch_after(stream as crate::synapse::ffi::synStreamHandle, workspace, &copies)
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// Launches every step on `stream` (the bridge's compute stream, a synStreamHandle as an integer) without the
    /// GIL, ordered after the work PyTorch queued and before the work it queues next.
    fn launch(&self, py: Python<'_>, stream: u64, workspace: u64) -> PyResult<()> {
        let program = &self.program as *const Mutex<crate::aot::Program> as usize;
        py.detach(move || {
            // SAFETY: `self` is borrowed for the whole call, so the Mutex is alive; the Mutex serialises access.
            let program = unsafe { &*(program as *const Mutex<crate::aot::Program>) };
            program.lock().unwrap().launch(stream as crate::synapse::ffi::synStreamHandle, workspace)
        })
        .map_err(PyRuntimeError::new_err)
    }
}

#[pymodule]
fn _native_moe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(server_affinity_bits, m)?)?;
    m.add_function(wrap_pyfunction!(host_map, m)?)?;
    m.add_class::<ExpertLane>()?;
    m.add_class::<RecipeReplay>()?;
    m.add_class::<StepProgram>()?;
    m.add_class::<AotRecipe>()?;
    m.add_class::<AotProgram>()?;
    m.add_class::<DeviceReader>()?;
    m.add_class::<MissServer>()
}
