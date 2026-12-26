//! Can a recipe be compiled and serialized with no card acquired? Builds one graph (a stock TPC node, a GEMM and the
//! flashinfer_gaudi BF16 GDN state update), compiles it for Gaudi2 and writes it with synRecipeSerialize, never
//! calling synDeviceAcquire. Run with GC_KERNEL_PATH naming the flashinfer_gaudi kernel library.

use sglang_hpu_moe::synapse::{GraphBuilder, Result, check, ffi};
use std::ffi::CString;

fn main() -> Result<()> {
    // SAFETY: process-wide initialization, no device.
    unsafe { check("synInitialize", ffi::synInitialize())? };
    let mut graph = GraphBuilder::new()?;
    // Which nodes to build: "add", "gemm", "gdn" (comma separated; the GEMM needs "add").
    let nodes = std::env::args().nth(2).unwrap_or_else(|| "add,gemm,gdn".into());
    let has = |node: &str| nodes.split(',').any(|n| n == node);

    let a = graph.persistent("a", ffi::syn_type_bf16, &[1024, 64])?;
    let b = graph.persistent("b", ffi::syn_type_bf16, &[1024, 64])?;
    let sum = graph.persistent("sum", ffi::syn_type_bf16, &[1024, 64])?;
    graph.node("add_fwd_bf16", "add", &[a, b], &[sum])?;

    if has("gemm") {
        let weight = graph.persistent("weight", ffi::syn_type_bf16, &[512, 1024])?;
        let product = graph.persistent("product", ffi::syn_type_bf16, &[512, 64])?;
        graph.node("gemm", "gemm", &[sum, weight], &[product])?;
    }

    if has("gdn") {
    // The BF16 GDN state update: stacked state [layers, slots, HV, V, K], key/delta/out [B, HV, 128], decay [B, HV].
    let (layers, slots, heads, batch) = (2u64, 8u64, 48u64, 4u64);
    let state = graph.persistent("state", ffi::syn_type_bf16, &[128, 128, heads, slots, layers])?;
    let key = graph.persistent("key", ffi::syn_type_bf16, &[128, heads, batch])?;
    let delta = graph.persistent("delta", ffi::syn_type_single, &[128, heads, batch])?;
    let decay = graph.persistent("decay", ffi::syn_type_single, &[heads, batch])?;
    let indices = graph.persistent("indices", ffi::syn_type_int32, &[batch])?;
    let out_in = graph.persistent("out_in", ffi::syn_type_single, &[128, heads, batch])?;
    let out = graph.persistent("out", ffi::syn_type_single, &[128, heads, batch])?;
    graph.node(
        "flashinfer_gaudi_gdn_state_update_bf16_gaudi2",
        "gdn_update",
        &[state, key, delta, decay, indices, out_in],
        &[out],
    )?;
    }

    let recipe = graph.compile("aot_probe")?;
    let path = CString::new(std::env::args().nth(1).unwrap_or_else(|| "aot_probe.recipe".into())).unwrap();
    // SAFETY: a live recipe and a NUL-terminated path.
    unsafe { check("synRecipeSerialize", ffi::synRecipeSerialize(recipe, path.as_ptr()))? };
    println!("compiled and serialized {} with no device acquired", path.to_string_lossy());
    Ok(())
}
