//! Compiles the Qwen3.8 GDN decode core (`aot::qwen::gdn_decode_core`) card-free, for a numerical check against the
//! PyTorch path: `aot_gdn_core <out> <batch> <layers> <slots> <layer> [probes]`.

use sglang_hpu_moe::aot::ops::Graph;
use sglang_hpu_moe::aot::qwen::{GdnShape, gdn_decode_core_graph};
use sglang_hpu_moe::synapse::{Result, check, ffi};
use std::ffi::CString;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let num = |i: usize| args[i].parse::<u64>().unwrap();
    // SAFETY: process-wide initialization, no device.
    unsafe { check("synInitialize", ffi::synInitialize())? };
    let shape = GdnShape { key_heads: 16, value_heads: 48, head_dim: 128, conv_taps: 4 };
    let mut graph = Graph::new()?;
    let probes = args.get(6).is_some_and(|a| a == "probes");
    gdn_decode_core_graph(&mut graph, shape, num(2), num(3), num(4), num(5), probes)?;
    let recipe = graph.compile("gdn_decode_core")?;
    let path = CString::new(args[1].as_str()).unwrap();
    // SAFETY: a live recipe and a NUL-terminated path.
    unsafe { check("synRecipeSerialize", ffi::synRecipeSerialize(recipe, path.as_ptr()))? };
    println!("compiled {} card-free", args[1]);
    Ok(())
}
