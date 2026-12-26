//! Card-free compile of the two compound nodes the Qwen3.8 hot path needs, laid out as the bridge lays them out
//! (hpu_ops/backend/fp8_gemm_gen.cpp, sdpa_gen.cpp): an FP8 GEMM with scales and a recompute-mode fused SDPA that
//! returns its row max and inverse sum. Never acquires a device. Shapes are Synapse order (innermost first).

use sglang_hpu_moe::synapse::params::root::{_SdpaSoftmaxMode_t_SDPA_FP32_SOFTMAX, ns_Fp8Gemm, ns_Sdpa};
use sglang_hpu_moe::synapse::{GraphBuilder, Result, check, ffi};
use std::ffi::CString;

fn serialize(recipe: ffi::synRecipeHandle, path: &str) -> Result<()> {
    let path = CString::new(path).unwrap();
    // SAFETY: a live recipe and a NUL-terminated path.
    unsafe { check("synRecipeSerialize", ffi::synRecipeSerialize(recipe, path.as_ptr())) }
}

fn fp8_gemm(dir: &str) -> Result<()> {
    let (m, k, n) = (64u64, 5120u64, 17408u64);
    let mut graph = GraphBuilder::new()?;
    let a = graph.persistent("a", ffi::syn_type_fp8_143, &[k, m])?;
    let b = graph.persistent("b", ffi::syn_type_fp8_143, &[k, n])?; // [N, K], used transposed
    let scale_a = graph.persistent("scale_a", ffi::syn_type_single, &[1])?;
    let scale_b = graph.persistent("scale_b", ffi::syn_type_single, &[1])?;
    let out = graph.persistent("out", ffi::syn_type_bf16, &[n, m])?;
    let mut params = ns_Fp8Gemm::ParamsV2::default();
    params._base.transpose_a = false;
    params._base.transpose_b = true;
    let null = std::ptr::null_mut();
    graph.node_with("fp8_gemm_bf16", "fp8_gemm", &[a, b, scale_a, scale_b, null, null, null], &[out], &params)?;
    serialize(graph.compile("fp8_gemm")?, &format!("{dir}/fp8_gemm.recipe"))
}

fn sdpa(dir: &str) -> Result<()> {
    let (batch, heads, q_len, k_len, dim) = (1u64, 4u64, 6 * 4096u64, 32768u64, 256u64);
    let mut graph = GraphBuilder::new()?;
    let q = graph.persistent("q", ffi::syn_type_bf16, &[dim, q_len, heads, batch])?;
    let k = graph.persistent("k", ffi::syn_type_bf16, &[dim, k_len, heads, batch])?;
    let v = graph.persistent("v", ffi::syn_type_bf16, &[dim, k_len, heads, batch])?;
    let out = graph.persistent("out", ffi::syn_type_bf16, &[dim, q_len, heads, batch])?;
    let row_max = graph.persistent("row_max", ffi::syn_type_single, &[1, q_len, heads, batch])?;
    let inv_sum = graph.persistent("inv_sum", ffi::syn_type_single, &[1, q_len, heads, batch])?;
    let mut params = ns_Sdpa::ParamsV7::default();
    params._base._base._base._base._base._base.scale = 1.0 / (dim as f32).sqrt();
    params._base._base._base._base._base._base.is_inference = false; // keep the row statistics
    params._base._base._base._base._base.softmax_mode = _SdpaSoftmaxMode_t_SDPA_FP32_SOFTMAX;
    params.wl = -1;
    params.wr = -1;
    let null = std::ptr::null_mut();
    let mut inputs = vec![q, k, v, null, null];
    inputs.extend(std::iter::repeat_n(null, 7));
    graph.node_with("sdpa_recomp_fwd_bf16", "sdpa", &inputs, &[out, row_max, inv_sum], &params)?;
    serialize(graph.compile("sdpa")?, &format!("{dir}/sdpa.recipe"))
}

fn main() -> Result<()> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".into());
    // SAFETY: process-wide initialization, no device.
    unsafe { check("synInitialize", ffi::synInitialize())? };
    for (name, build) in [("fp8_gemm", fp8_gemm as fn(&str) -> Result<()>), ("sdpa", sdpa)] {
        match build(&dir) {
            Ok(()) => println!("{name}: compiled card-free"),
            Err(error) => println!("{name}: {error}"),
        }
    }
    Ok(())
}
