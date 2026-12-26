//! Can a Gaudi2 graph wait, inside the graph, for the CPU? (Avalon's polling kernel.)
//!
//! One graph:  poll(flag, params) -> result -> add(result, result) -> after   (the dependent node)
//!             gemm(a, b) -> c                                                 (independent; its output is external)
//! `flag` and `params` are host pages mapped to the card (`synHostMap`); the poll kernel
//! (`csrc/hpu/deepseek_v4/probes/host_poll`) spins on flag[0] until it reaches params[0], up to params[2] iterations,
//! with params[1] choosing the load: 0 plain `ld_g`, 1 `cache_invalidate` before each, 2 `ld_g` with `SW_L0CS`.
//!
//! Per mode it measures:
//!   preset  the flag is already set: the poll's floor, launch to done;
//!   delay   the host writes the flag D ms after the launch: whether the graph finishes, how long after the write,
//!           and when the independent GEMM's event fires (before the write = the graph runs past a spinning member);
//!   never   the cap ends the spin: the iterations a millisecond, and the device survives.
//!
//! usage: GC_KERNEL_PATH=<build>/libdsv41_host_poll_probe.so poll_probe [MODES] [CAP]

use std::ffi::CString;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

use sglang_hpu_moe::synapse::{GraphBuilder, Result, check, ffi};

const SMALL: u64 = 64; // int32 elements of flag, params, result
const GEMM: u64 = 8192; // bf16 square; ~1.1 TFLOP-ms of independent MME work
const NAMES: [&str; 9] = ["flag", "params", "result", "after", "a", "b", "c", "seed", "ids"];

struct Mapped {
    base: *mut i32,
}

impl Mapped {
    /// A page of anonymous host memory mapped to the card, as the TP2 bridge maps the device Engram tables.
    unsafe fn new(device: ffi::synDeviceId) -> Result<Self> {
        let bytes = 4096;
        // SAFETY: an anonymous private mapping; checked below.
        let base = unsafe {
            libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
        };
        assert!(base != libc::MAP_FAILED, "mmap");
        // SAFETY: a live page-aligned mapping of `bytes`.
        unsafe {
            std::ptr::write_bytes(base as *mut u8, 0, bytes);
            check("synHostMap", ffi::synHostMap(device, bytes as u64, base))?;
        }
        Ok(Self { base: base as *mut i32 })
    }

    fn set(&self, index: usize, value: i32) {
        // SAFETY: index < 1024 on a live page; volatile so the store is not elided or deferred.
        unsafe { std::ptr::write_volatile(self.base.add(index), value) };
        fence(Ordering::SeqCst);
    }

    fn address(&self) -> u64 {
        self.base as u64
    }
}

fn build(device: ffi::synDeviceId) -> Result<(ffi::synRecipeHandle, u64, Vec<u64>)> {
    let mut graph = GraphBuilder::new()?;
    let flag = graph.persistent("flag", ffi::syn_type_int32, &[SMALL])?;
    let params = graph.host_mapped("params", ffi::syn_type_int32, &[SMALL])?;
    let result = graph.persistent("result", ffi::syn_type_int32, &[SMALL])?;
    let after = graph.persistent("after", ffi::syn_type_int32, &[SMALL])?;
    let a = graph.persistent("a", ffi::syn_type_bf16, &[GEMM, GEMM])?;
    let b = graph.persistent("b", ffi::syn_type_bf16, &[GEMM, GEMM])?;
    let c = graph.persistent("c", ffi::syn_type_bf16, &[GEMM, GEMM])?;
    let seed = graph.persistent("seed", ffi::syn_type_int32, &[SMALL])?;
    let ids = graph.persistent("ids", ffi::syn_type_int32, &[SMALL])?;
    for external in [c, ids, after] {
        // SAFETY: a live tensor of a live graph.
        check("synTensorSetExternal", unsafe { ffi::synTensorSetExternal(external, true) })?;
    }
    // A layer's shape: the router's ids are published (an external output's event), the host answers through the flag.
    graph.node("add_fwd_i32", "router", &[seed, seed], &[ids])?;
    graph.node("custom_deepseek_v41_host_poll_i32_gaudi2", "poll", &[flag, params], &[result])?;
    graph.node("add_fwd_i32", "after_poll", &[result, result], &[after])?;
    graph.node("gemm", "independent", &[a, b], &[c])?;
    let recipe = graph.compile("host_poll_probe")?;
    let mut workspace_bytes = 0u64;
    let mut workspace = 0u64;
    let names: Vec<CString> = NAMES.iter().map(|n| CString::new(*n).unwrap()).collect();
    let pointers: Vec<*const std::os::raw::c_char> = names.iter().map(|n| n.as_ptr()).collect();
    let mut ids = vec![0u64; NAMES.len()];
    // SAFETY: a compiled recipe and a live device; NAMES.len() names in, as many ids out.
    unsafe {
        check("synWorkspaceGetSize", ffi::synWorkspaceGetSize(&mut workspace_bytes, recipe))?;
        if workspace_bytes > 0 {
            check("synDeviceMalloc", ffi::synDeviceMalloc(device, workspace_bytes, 0, 0, &mut workspace))?;
        }
        check("synTensorRetrieveIds", ffi::synTensorRetrieveIds(recipe, pointers.as_ptr() as *mut _, ids.as_mut_ptr(), ids.len() as u32))?;
    }
    Ok((recipe, workspace, ids))
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let modes: Vec<i32> = args.get(1).map_or(vec![1, 2, 0], |v| v.split(',').map(|m| m.parse().unwrap()).collect());
    let cap: i32 = args.get(2).map_or(200_000, |v| v.parse().unwrap());
    // SAFETY: straight-line use of the C API on one thread; every handle is created before it is used.
    unsafe {
        check("synInitialize", ffi::synInitialize())?;
        let mut device: ffi::synDeviceId = 0;
        check("synDeviceAcquire", ffi::synDeviceAcquire(&mut device, std::ptr::null()))?;
        let mut stream = std::ptr::null_mut();
        check("synStreamCreateGeneric", ffi::synStreamCreateGeneric(&mut stream, device, 0))?;
        let (recipe, workspace, ids) = build(device)?;
        println!("compiled: poll -> add, gemm {GEMM}x{GEMM} independent");

        // A HOST_TO_DEVICE tensor is copied at launch (a kernel's write-back never reaches the host page), so params
        // is read once and the flag lives in HBM, written by a DMA on a second stream while the graph spins.
        let params = Mapped::new(device)?;
        let mut copies = std::ptr::null_mut();
        check("synStreamCreateGeneric", ffi::synStreamCreateGeneric(&mut copies, device, 0))?;
        let mut staged: *mut std::ffi::c_void = std::ptr::null_mut();
        check("synHostMalloc", ffi::synHostMalloc(device, SMALL * 4, 0, &mut staged))?;
        let mut device_buffers = [0u64; 8];
        let sizes = [SMALL * 4, SMALL * 4, SMALL * 4, GEMM * GEMM * 2, GEMM * GEMM * 2, GEMM * GEMM * 2, SMALL * 4, SMALL * 4];
        for (buffer, bytes) in device_buffers.iter_mut().zip(sizes) {
            check("synDeviceMalloc", ffi::synDeviceMalloc(device, bytes, 0, 0, buffer))?;
        }
        let [flag_device, result, after, a, b, c, seed, ids_device] = device_buffers;
        let addresses = [flag_device, params.address(), result, after, a, b, c, seed, ids_device];
        let set_flag = |value: i32| -> Result<()> {
            *(staged as *mut i32) = value;
            check("synMemCopyAsync(flag)", ffi::synMemCopyAsync(copies, staged as u64, 4, flag_device, ffi::HOST_TO_DRAM))
        };
        let names: Vec<CString> = NAMES.iter().map(|n| CString::new(*n).unwrap()).collect();
        let info: Vec<ffi::synLaunchTensorInfo> = (0..NAMES.len())
            .map(|i| {
                let mut t = ffi::synLaunchTensorInfo::default();
                t.tensorName = names[i].as_ptr();
                t.pTensorAddress = addresses[i];
                t.tensorType = if i == 1 { ffi::HOST_TO_DEVICE_TENSOR } else { ffi::DATA_TENSOR };
                t.tensorId = ids[i];
                t
            })
            .collect();
        let mut gemm_done = std::ptr::null_mut();
        check("synEventCreate", ffi::synEventCreate(&mut gemm_done, device, 0))?;
        check("synEventMapTensor", ffi::synEventMapTensor(&mut gemm_done, 1, info.as_ptr().add(6), recipe))?;
        // The hop's two ends: the ids are out, and the node after the poll is done.
        let mut hop_events = [std::ptr::null_mut(); 2];
        for (event, index) in hop_events.iter_mut().zip([8usize, 3]) {
            check("synEventCreate", ffi::synEventCreate(event, device, 0))?;
            check("synEventMapTensor", ffi::synEventMapTensor(event, 1, info.as_ptr().add(index), recipe))?;
        }
        let mut readback: *mut std::ffi::c_void = std::ptr::null_mut();
        check("synHostMalloc", ffi::synHostMalloc(device, SMALL * 8, 0, &mut readback))?;

        // PROBE_LAUNCH: external (events for the GEMM), plain (flags 0), named (SYN_FLAGS_TENSOR_NAME, the bridge's).
        let how = std::env::var("PROBE_LAUNCH").unwrap_or_else(|_| "external".into());
        let launch = |mut event: ffi::synEventHandle| match how.as_str() {
            "external" => check(
                "synLaunchWithExternalEvents",
                ffi::synLaunchWithExternalEvents(stream, info.as_ptr(), info.len() as u32, workspace, recipe, &mut event, 1, 0),
            ),
            "plain" => check("synLaunch", ffi::synLaunch(stream, info.as_ptr(), info.len() as u32, workspace, recipe, 0)),
            _ => check(
                "synLaunch(named)",
                ffi::synLaunch(stream, info.as_ptr(), info.len() as u32, workspace, recipe, ffi::SYN_FLAGS_TENSOR_NAME),
            ),
        };
        let read = || -> Result<[i32; 3]> {
            check("synMemCopyAsync", ffi::synMemCopyAsync(stream, result, SMALL * 4, readback as u64, ffi::DRAM_TO_HOST))?;
            check("synStreamSynchronize", ffi::synStreamSynchronize(stream))?;
            let r = readback as *const i32;
            Ok([*r, *r.add(1), *r.add(2)])
        };
        let done = |what: &'static str| -> Result<bool> {
            let status = ffi::synStreamQuery(stream);
            if status == ffi::synBusy { Ok(false) } else { check(what, status).map(|_| true) }
        };
        let gemm_fired = || ffi::synEventQuery(gemm_done) == ffi::synSuccess;

        let mut sequence = 0i32;
        // hop: launch with all three events, wait for the ids, answer through the flag, wait for the node after the poll.
        {
            params.set(1, 2);
            params.set(2, cap);
            let mut events = [gemm_done, hop_events[0], hop_events[1]];
            let mut hops = Vec::new();
            for _ in 0..50 {
                sequence += 1;
                params.set(0, sequence);
                check(
                    "synLaunchWithExternalEvents",
                    ffi::synLaunchWithExternalEvents(stream, info.as_ptr(), info.len() as u32, workspace, recipe, events.as_mut_ptr(), 3, 0),
                )?;
                check("synEventSynchronize(ids)", ffi::synEventSynchronize(hop_events[0]))?;
                let published = Instant::now();
                set_flag(sequence)?;
                while ffi::synEventQuery(hop_events[1]) != ffi::synSuccess {}
                hops.push(ms(published.elapsed()) * 1e3);
                check("synStreamSynchronize", ffi::synStreamSynchronize(stream))?;
            }
            let r = read()?;
            hops.sort_by(|x, y| x.partial_cmp(y).unwrap());
            println!(
                "hop (ids event seen -> flag DMA -> poll -> next node's event): median {:.1} us, p10 {:.1}, p90 {:.1}; \
                 last reached {}",
                hops[hops.len() / 2],
                hops[hops.len() / 10],
                hops[hops.len() * 9 / 10],
                r[2]
            );
        }
        for &mode in &modes {
            params.set(1, mode);
            params.set(2, cap);
            println!("--- mode {mode} ({})", ["plain ld_g", "cache_invalidate + ld_g", "ld_g l0cs"][mode as usize]);

            // preset: the floor.
            let mut best = f64::INFINITY;
            for _ in 0..10 {
                sequence += 1;
                params.set(0, sequence);
                set_flag(sequence)?;
                check("synStreamSynchronize(copies)", ffi::synStreamSynchronize(copies))?;
                let start = Instant::now();
                launch(gemm_done)?;
                check("synStreamSynchronize", ffi::synStreamSynchronize(stream))?;
                best = best.min(ms(start.elapsed()));
            }
            let r = read()?;
            println!("preset: launch->done {best:.3} ms (best of 10), poll iterations {}, reached {}", r[0], r[2]);

            // delay: the host answers D ms after the launch.
            for delay_ms in [0.5f64, 2.0, 10.0] {
                sequence += 1;
                params.set(0, sequence);
                let start = Instant::now();
                launch(gemm_done)?;
                let mut gemm_at = None;
                let deadline = start + Duration::from_secs_f64(delay_ms / 1e3);
                let mut finished_early = false;
                while Instant::now() < deadline {
                    if gemm_at.is_none() && gemm_fired() {
                        gemm_at = Some(ms(start.elapsed()));
                    }
                    if done("synStreamQuery")? {
                        finished_early = true;
                        break;
                    }
                }
                let wrote = Instant::now();
                set_flag(sequence)?;
                while !done("synStreamQuery")? {
                    if gemm_at.is_none() && gemm_fired() {
                        gemm_at = Some(ms(start.elapsed()));
                    }
                }
                let after_write = ms(wrote.elapsed());
                if gemm_at.is_none() && gemm_fired() {
                    gemm_at = Some(ms(start.elapsed()));
                }
                let r = read()?;
                println!(
                    "delay {delay_ms:>4} ms: {} done {after_write:.3} ms after the write; gemm event at {} ms; \
                     iterations {}, seen {}, reached {}",
                    if finished_early { "FINISHED BEFORE THE WRITE," } else { "" },
                    gemm_at.map_or("never".into(), |t| format!("{t:.3}")),
                    r[0],
                    r[1],
                    r[2],
                );
            }

            // never: the cap ends it.
            sequence += 1;
            params.set(0, sequence);
            let start = Instant::now();
            launch(gemm_done)?;
            check("synStreamSynchronize", ffi::synStreamSynchronize(stream))?;
            let spent = ms(start.elapsed());
            let r = read()?;
            println!(
                "never: {spent:.3} ms for {} iterations ({:.0} a ms), seen {}, reached {}",
                r[0],
                r[0] as f64 / spent,
                r[1],
                r[2]
            );
        }
        // The device is usable afterwards: one more preset launch.
        sequence += 1;
        params.set(0, sequence);
        set_flag(sequence)?;
        check("synStreamSynchronize(copies)", ffi::synStreamSynchronize(copies))?;
        launch(gemm_done)?;
        check("synStreamSynchronize", ffi::synStreamSynchronize(stream))?;
        println!("device healthy: a launch after the probes completes");
        check("synDeviceRelease", ffi::synDeviceRelease(device))?;
    }
    Ok(())
}
