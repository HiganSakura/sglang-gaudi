//! P0b: what one hop of a per-layer launch chain costs on Gaudi, driven from Rust.
//!
//! A hop is a layer's shape with the work taken out:
//!   launch the producer (its output stands for the router's ids) -> copy the ids to pinned host memory -> the host waits
//!   for that copy -> writes a plan -> copies the plan to the card -> launch the consumer.
//! Against a baseline that queues the same launches with no host round trip, the difference is the per-layer price of
//! asking the host. Also checks that `synLaunchWithExternalEvents` fires an event for an external output.
//!
//! usage: chain_probe [HOPS] [ROUNDS]   (acquires the first free card; needs GC_KERNEL_PATH)

use std::ffi::CString;
use std::time::Instant;

use sglang_hpu_moe::synapse::{GraphBuilder, Result, check, ffi};

const ELEMENTS: u64 = 1024; // a decode step's ids and plan are a few dozen values; this is small on purpose

struct Recipe {
    handle: ffi::synRecipeHandle,
    workspace: u64,
    names: Vec<CString>,
    ids: Vec<u64>,
}

fn add_recipe(device: ffi::synDeviceId, name: &str, inputs: [&str; 2], output: &str, external: bool) -> Result<Recipe> {
    let mut graph = GraphBuilder::new()?;
    let a = graph.persistent(inputs[0], ffi::syn_type_bf16, &[ELEMENTS])?;
    let b = graph.persistent(inputs[1], ffi::syn_type_bf16, &[ELEMENTS])?;
    let out = graph.persistent(output, ffi::syn_type_bf16, &[ELEMENTS])?;
    if external {
        // SAFETY: a live tensor of a live graph.
        check("synTensorSetExternal", unsafe { ffi::synTensorSetExternal(out, true) })?;
    }
    graph.node("add_fwd_bf16", &format!("{name}_add"), &[a, b], &[out])?;
    let handle = graph.compile(name)?;
    let mut workspace_bytes = 0u64;
    let mut workspace = 0u64;
    // SAFETY: a compiled recipe and a live device.
    unsafe {
        check("synWorkspaceGetSize", ffi::synWorkspaceGetSize(&mut workspace_bytes, handle))?;
        if workspace_bytes > 0 {
            check("synDeviceMalloc", ffi::synDeviceMalloc(device, workspace_bytes, 0, 0, &mut workspace))?;
        }
    }
    let names: Vec<CString> = [inputs[0], inputs[1], output].iter().map(|n| CString::new(*n).unwrap()).collect();
    let pointers: Vec<*const std::os::raw::c_char> = names.iter().map(|n| n.as_ptr()).collect();
    let mut ids = vec![0u64; 3];
    // SAFETY: three names in, three ids out.
    check("synTensorRetrieveIds", unsafe {
        ffi::synTensorRetrieveIds(handle, pointers.as_ptr() as *mut _, ids.as_mut_ptr(), 3)
    })?;
    Ok(Recipe { handle, workspace, names, ids })
}

fn launch_info(recipe: &Recipe, addresses: [u64; 3]) -> Vec<ffi::synLaunchTensorInfo> {
    (0..3)
        .map(|i| {
            let mut info = ffi::synLaunchTensorInfo::default();
            info.tensorName = recipe.names[i].as_ptr();
            info.pTensorAddress = addresses[i];
            info.tensorType = ffi::DATA_TENSOR;
            info.tensorId = recipe.ids[i];
            info
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let hops: usize = args.get(1).map_or(40, |v| v.parse().unwrap());
    let rounds: usize = args.get(2).map_or(20, |v| v.parse().unwrap());
    let bytes = ELEMENTS * 2;
    // SAFETY: straight-line use of the C API on one thread; every handle is created before it is used.
    unsafe {
        check("synInitialize", ffi::synInitialize())?;
        let mut device: ffi::synDeviceId = 0;
        check("synDeviceAcquire", ffi::synDeviceAcquire(&mut device, std::ptr::null()))?;
        let mut stream = std::ptr::null_mut();
        check("synStreamCreateGeneric", ffi::synStreamCreateGeneric(&mut stream, device, 0))?;

        let producer = add_recipe(device, "probe_producer", ["p_a", "p_b"], "p_ids", true)?;
        let consumer = add_recipe(device, "probe_consumer", ["c_plan", "c_b"], "c_out", false)?;
        let mut buffers = [0u64; 5];
        for buffer in buffers.iter_mut() {
            check("synDeviceMalloc", ffi::synDeviceMalloc(device, bytes, 0, 0, buffer))?;
        }
        let [p_a, p_b, ids, plan, out] = buffers;
        let mut host_ids: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut host_plan: *mut std::ffi::c_void = std::ptr::null_mut();
        check("synHostMalloc", ffi::synHostMalloc(device, bytes, 0, &mut host_ids))?;
        check("synHostMalloc", ffi::synHostMalloc(device, bytes, 0, &mut host_plan))?;
        let mut copied = std::ptr::null_mut();
        let mut produced = std::ptr::null_mut();
        check("synEventCreate", ffi::synEventCreate(&mut copied, device, 0))?;
        check("synEventCreate", ffi::synEventCreate(&mut produced, device, 0))?;

        let producer_info = launch_info(&producer, [p_a, p_b, ids]);
        let consumer_info = launch_info(&consumer, [plan, ids, out]);
        // The external output's event: mapped once, after compilation.
        check("synEventMapTensor", ffi::synEventMapTensor(&mut produced, 1, producer_info.as_ptr().add(2), producer.handle))?;

        let launch = |recipe: &Recipe, info: &Vec<ffi::synLaunchTensorInfo>| {
            check("synLaunch", ffi::synLaunch(stream, info.as_ptr(), 3, recipe.workspace, recipe.handle, 0))
        };

        // The external event fires for the producer's output.
        check(
            "synLaunchWithExternalEvents",
            ffi::synLaunchWithExternalEvents(
                stream,
                producer_info.as_ptr(),
                3,
                producer.workspace,
                producer.handle,
                &mut produced,
                1,
                0,
            ),
        )?;
        check("synEventSynchronize(external)", ffi::synEventSynchronize(produced))?;
        check("synStreamSynchronize", ffi::synStreamSynchronize(stream))?;
        println!("external event: fired for the producer's output");

        let mut baseline = f64::INFINITY;
        let mut chained = f64::INFINITY;
        for round in 0..rounds + 1 {
            // Baseline: every launch queued, one sync at the end.
            let start = Instant::now();
            for _ in 0..hops {
                launch(&producer, &producer_info)?;
                launch(&consumer, &consumer_info)?;
            }
            check("synStreamSynchronize", ffi::synStreamSynchronize(stream))?;
            let queued = start.elapsed().as_secs_f64();

            // The chain: the host reads each hop's ids and writes its plan before the consumer runs.
            let start = Instant::now();
            for _ in 0..hops {
                launch(&producer, &producer_info)?;
                check("synMemCopyAsync(D2H)", ffi::synMemCopyAsync(stream, ids, bytes, host_ids as u64, ffi::DRAM_TO_HOST))?;
                check("synEventRecord", ffi::synEventRecord(copied, stream))?;
                check("synEventSynchronize", ffi::synEventSynchronize(copied))?;
                let first = *(host_ids as *const u16);
                *(host_plan as *mut u16) = first ^ 1;
                check("synMemCopyAsync(H2D)", ffi::synMemCopyAsync(stream, host_plan as u64, bytes, plan, ffi::HOST_TO_DRAM))?;
                launch(&consumer, &consumer_info)?;
            }
            check("synStreamSynchronize", ffi::synStreamSynchronize(stream))?;
            let chain = start.elapsed().as_secs_f64();
            if round > 0 {
                baseline = baseline.min(queued);
                chained = chained.min(chain);
            }
        }
        let per = |s: f64| s * 1e3 / hops as f64;
        println!(
            "{hops} hops, best of {rounds}: queued {:.3} ms a hop, chained {:.3} ms a hop, round trip {:.3} ms a hop",
            per(baseline),
            per(chained),
            per(chained - baseline),
        );
        check("synDeviceRelease", ffi::synDeviceRelease(device))?;
    }
    Ok(())
}
