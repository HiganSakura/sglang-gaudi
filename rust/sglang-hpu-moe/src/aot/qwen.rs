//! Qwen3.8 (model_type qwen3_5) hot-path graphs, op for op what the PyTorch path computes on Gaudi
//! (`hardware_backend/hpu/gdn.py`, `layers/attention/linear/kernels/gdn_hpu.py`).

use super::ops::{Dtype, Graph, Tensor};
use crate::synapse::Result;
use crate::synapse::params::root as kernel;

/// E4M3's largest finite value on Gaudi2 (`torch.finfo(torch.float8_e4m3fnuz).max`).
const FP8_MAX: f32 = 240.0;

/// `linear_fp8_online._quantize_rows`: FP8 rows of `x` [M, K] BF16 and their scales [M, 1] F32.
pub fn quantize_rows(g: &mut Graph, x: &Tensor) -> Result<(Tensor, Tensor)> {
    let magnitude = g.unary("abs", x)?;
    let peak = g.amax(&magnitude, &[-1], true)?;
    let peak = g.cast(&peak, Dtype::F32)?;
    let floor = g.constant(Dtype::F32, &[1, 1], 1e-8)?;
    let peak = g.add(&peak, &floor)?;
    let scale = g.scale(&peak, 1.0 / FP8_MAX)?;
    let inverse = g.unary("reciprocal", &scale)?;
    let params = kernel::ns_ConvertToFp8::ParamsV2::default();
    let rows = g.node("convert_to_fp8_bf16", &[Some(x), Some(&inverse)], &[(Dtype::Fp8, &x.shape)], Some(&params))?.remove(0);
    Ok((rows, scale))
}

/// `HPUOnlineFp8LinearMethod.apply`: `x` [M, K] BF16 against an FP8 weight [N, K] with per-channel scales [1, N].
pub fn fp8_linear(g: &mut Graph, x: &Tensor, weight: &Tensor, weight_scale: &Tensor) -> Result<Tensor> {
    let (rows, scale) = quantize_rows(g, x)?;
    fp8_gemm(g, &rows, &scale, weight, weight_scale)
}

/// `rows` [M, K] FP8 with their per-row `scale` [M, 1] times `weight` [N, K] FP8: [M, N] BF16.
pub fn fp8_gemm(g: &mut Graph, rows: &Tensor, scale: &Tensor, weight: &Tensor, weight_scale: &Tensor) -> Result<Tensor> {
    let mut params = kernel::ns_Fp8Gemm::ParamsV2::default();
    params._base.transpose_b = true;
    let out = [rows.shape[0], weight.shape[0]];
    Ok(g.node(
        "fp8_gemm_bf16",
        &[Some(rows), Some(weight), Some(scale), Some(weight_scale), None, None, None],
        &[(Dtype::Bf16, &out)],
        Some(&params),
    )?
    .remove(0))
}

/// One FP8 linear layer's persistent weights, by its module path.
pub fn fp8_weights(g: &mut Graph, module: &str, out_features: u64, in_features: u64) -> Result<(Tensor, Tensor)> {
    let weight = g.input(&format!("{module}.weight"), Dtype::Fp8, &[out_features, in_features])?;
    let scale = g.input(&format!("{module}.weight_scale"), Dtype::F32, &[1, out_features])?;
    Ok((weight, scale))
}

/// `GemmaRMSNorm.forward_native` without a residual: `x * rsqrt(mean(x^2) + eps) * (1 + w)` in F32, back to BF16.
pub fn gemma_norm(g: &mut Graph, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let width = *x.shape.last().unwrap();
    let xf = g.cast(x, Dtype::F32)?;
    let square = g.mul(&xf, &xf)?;
    let total = g.sum(&square, &[-1], true)?;
    let variance = g.scale(&total, 1.0 / width as f32)?;
    let eps = g.constant(Dtype::F32, &vec![1; x.rank()], eps)?;
    let variance = g.add(&variance, &eps)?;
    let inverse = g.unary("rsqrt", &variance)?;
    let normed = g.mul(&xf, &inverse)?;
    let w = g.cast(weight, Dtype::F32)?;
    let mut w_shape = vec![1; x.rank()];
    *w_shape.last_mut().unwrap() = width;
    let w = g.reshape(&w, &w_shape)?;
    let one = g.constant(Dtype::F32, &vec![1; x.rank()], 1.0)?;
    let w = g.add(&w, &one)?;
    let out = g.mul(&normed, &w)?;
    g.cast(&out, x.dtype)
}

/// `GemmaRMSNorm.forward_native(x, residual)`: (norm(x + residual), x + residual).
/// `AddRmsNormQuantParams` (csrc/hpu/flashinfer_gaudi/norm_quant_params.h).
#[repr(C)]
#[derive(Clone, Copy)]
struct NormQuantParams {
    epsilon: f32,
    inverse_width: f32,
    inverse_range: f32,
}

/// `add_gemma_norm` then `quantize_rows` in one native kernel (one pass a row instead of two reduction chains):
/// the FP8 rows [M, K], their scales [M, 1] and the new residual x + residual. `weight_plus_one` is the norm's 1 + w
/// in BF16 (`{norm}.weight_plus_one`, made at load); the kernel's BF16 product rounds where the F32 one did not.
pub fn add_norm_quant(
    g: &mut Graph,
    x: &Tensor,
    residual: &Tensor,
    weight_plus_one: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (rows, width) = (x.shape[0], x.shape[1]);
    let params = NormQuantParams { epsilon: eps, inverse_width: 1.0 / width as f32, inverse_range: 1.0 / FP8_MAX };
    let mut out = g.node(
        "flashinfer_gaudi_add_rmsnorm_quant_bf16_gaudi2",
        &[Some(x), Some(residual), Some(weight_plus_one)],
        &[(Dtype::Fp8, &[rows, width]), (Dtype::F32, &[rows, 1]), (Dtype::Bf16, &[rows, width]), (Dtype::Bf16, &[rows, width])],
        Some(&params),
    )?;
    let sum = out.remove(3);
    let scale = out.remove(1);
    Ok((out.remove(0), scale, sum))
}

/// `GatedRmsNormQuantParams` (csrc/hpu/flashinfer_gaudi/host/gated_rmsnorm_quant_bf16_gaudi2.hpp).
#[repr(C)]
#[derive(Clone, Copy)]
struct GatedNormQuantParams {
    epsilon: f32,
    inverse_head: f32,
}

/// `gated_norm` over each 128-wide head of `x` [rows, H * 128] with gate SiLU(`z`), then `quantize_rows`, in one native
/// kernel: the FP8 rows and their scales [rows, 1]. SiLU(z) enters in BF16 (one rounding the F32 path did not have).
pub fn gated_norm_quant(g: &mut Graph, x: &Tensor, z: &Tensor, weight: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    let (rows, width) = (x.shape[0], x.shape[1]);
    let gate = g.cast(z, Dtype::F32)?;
    let gate = g.unary("silu", &gate)?;
    let gate = g.cast(&gate, Dtype::Bf16)?;
    let params = GatedNormQuantParams { epsilon: eps, inverse_head: 1.0 / weight.shape[0] as f32 };
    let mut out = g.node(
        "flashinfer_gaudi_gated_rmsnorm_quant_bf16_gaudi2",
        &[Some(x), Some(&gate), Some(weight)],
        &[(Dtype::Fp8, &[rows, width]), (Dtype::F32, &[rows, 1])],
        Some(&params),
    )?;
    let scale = out.remove(1);
    Ok((out.remove(0), scale))
}

/// A Gemma norm's 1 + w, bound by name (BF16 [width]).
pub fn norm_plus_one(g: &mut Graph, module: &str, width: u64) -> Result<Tensor> {
    g.input(&format!("{module}.weight_plus_one"), Dtype::Bf16, &[width])
}

pub fn add_gemma_norm(g: &mut Graph, x: &Tensor, residual: &Tensor, weight: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    let sum = g.add(x, residual)?;
    Ok((gemma_norm(g, &sum, weight, eps)?, sum))
}


/// `Qwen2MoeMLP` with FP8 projections: down(silu(gate) * up).
/// Rows from which the MLP runs gate and up as separate GEMMs (prefill chunks); decode batches overlap the SiLU with
/// one gate/up GEMM already.
const SPLIT_MLP_ROWS: u64 = 512;

/// The MLP from quantized input rows: SiLU(gate) * up and its row quantization in one native kernel. SiLU stays a graph
/// node, which overlaps the gate/up GEMM; computing it in the kernel measured slower (its lookup table leaves too
/// little VLM to hold a row).
pub fn mlp_quantized(g: &mut Graph, rows: &Tensor, scale: &Tensor, prefix: &str, hidden: u64, intermediate: u64) -> Result<Tensor> {
    let (down_w, down_s) = fp8_weights(g, &format!("{prefix}.down_proj"), hidden, intermediate)?;
    let m = rows.shape[0];
    if m >= SPLIT_MLP_ROWS {
        // Gate and up as two GEMMs so the TPC's SiLU(gate) runs while the MME computes up; over one gate/up output the
        // SiLU only started after the whole GEMM (2048 rows: ~0.6 ms with the MME idle).
        let half = |g: &mut Graph, part: &str| -> Result<(Tensor, Tensor)> {
            let module = format!("{prefix}.gate_up_proj");
            let weight = g.input(&format!("{module}.weight_{part}"), Dtype::Fp8, &[intermediate, hidden])?;
            let scale = g.input(&format!("{module}.weight_scale_{part}"), Dtype::F32, &[1, intermediate])?;
            Ok((weight, scale))
        };
        let (gate_w, gate_s) = half(g, "gate")?;
        let (up_w, up_s) = half(g, "up")?;
        let gate = fp8_gemm(g, rows, scale, &gate_w, &gate_s)?;
        let gate = g.cast(&gate, Dtype::F32)?;
        let gate = g.unary("silu", &gate)?;
        let gate = g.cast(&gate, Dtype::Bf16)?;
        let up = fp8_gemm(g, rows, scale, &up_w, &up_s)?;
        let mut act = g.node::<u8>(
            "flashinfer_gaudi_silu_mul_quant_bf16_gaudi2",
            &[Some(&up), Some(&gate)],
            &[(Dtype::Fp8, &[m, intermediate]), (Dtype::F32, &[m, 1])],
            None,
        )?;
        let act_scale = act.remove(1);
        return fp8_gemm(g, &act.remove(0), &act_scale, &down_w, &down_s);
    }
    let (gate_up_w, gate_up_s) = fp8_weights(g, &format!("{prefix}.gate_up_proj"), 2 * intermediate, hidden)?;
    let gate_up = fp8_gemm(g, rows, scale, &gate_up_w, &gate_up_s)?;
    let gate = g.slice(&gate_up, -1, 0, intermediate)?;
    let gate = g.cast(&gate, Dtype::F32)?;
    let gate = g.unary("silu", &gate)?;
    let gate = g.cast(&gate, Dtype::Bf16)?;
    let m = rows.shape[0];
    let mut act = g.node::<u8>(
        "flashinfer_gaudi_silu_mul_quant_bf16_gaudi2",
        &[Some(&gate_up), Some(&gate)],
        &[(Dtype::Fp8, &[m, intermediate]), (Dtype::F32, &[m, 1])],
        None,
    )?;
    let act_scale = act.remove(1);
    fp8_gemm(g, &act.remove(0), &act_scale, &down_w, &down_s)
}

/// TP1 GDN geometry: key heads, value heads, head dim (keys and values), conv taps.
#[derive(Clone, Copy, Debug)]
pub struct GdnShape {
    pub key_heads: u64,
    pub value_heads: u64,
    pub head_dim: u64,
    pub conv_taps: u64,
}

impl GdnShape {
    pub fn conv_width(&self) -> u64 {
        (2 * self.key_heads + self.value_heads) * self.head_dim
    }
}

/// One model's state pools, every GDN layer's slots in one flat leading axis (`layer * slots + slot`).
#[derive(Clone)]
pub struct GdnPools {
    /// [layers * slots, taps - 1, W] BF16, taps-major.
    pub conv: Tensor,
    /// [layers * slots, HV, V, K] BF16.
    pub ssm: Tensor,
    pub slots: u64,
}

impl GdnPools {
    pub fn inputs(g: &mut Graph, shape: GdnShape, layers: u64, slots: u64) -> Result<Self> {
        Self::named(g, "", shape, layers, slots)
    }

    /// Pools bound as `{prefix}conv_pool` and `{prefix}ssm_pool`.
    pub fn named(g: &mut Graph, prefix: &str, shape: GdnShape, layers: u64, slots: u64) -> Result<Self> {
        let w = shape.conv_width();
        let conv = g.input(&format!("{prefix}conv_pool"), Dtype::Bf16, &[layers * slots, shape.conv_taps - 1, w])?;
        let d = shape.head_dim;
        let ssm = g.input(&format!("{prefix}ssm_pool"), Dtype::Bf16, &[layers * slots, shape.value_heads, d, d])?;
        Ok(Self { conv, ssm, slots })
    }
}

/// The largest decode batch whose GDN step runs the packed native kernel instead of the MME dots: measured per
/// layer, packed wins through 8 rows (0.317 vs 0.361 ms) and loses from 12 (0.401 vs 0.388 ms).
pub const PACKED_DECODE_MAX_BATCH: u64 = 8;

/// GDN gating for `a`/`b` [rows, HV] BF16: g = -exp(A_log) * softplus(a + dt_bias) (threshold 20) and
/// beta = sigmoid(b) rounded to BF16. Returns decay = exp(g) and beta, [rows, HV] F32.
pub fn gdn_gating(g: &mut Graph, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)> {
    let hv = *a.shape.last().unwrap();
    let a = g.cast(a, Dtype::F32)?;
    let dt_bias = g.cast(dt_bias, Dtype::F32)?;
    let dt_bias = g.reshape(&dt_bias, &[1, hv])?;
    let x = g.add(&a, &dt_bias)?;
    let exp_x = g.unary("exp", &x)?;
    let soft = g.unary("log1p", &exp_x)?;
    let threshold = g.constant(Dtype::F32, &[1, 1], 20.0)?;
    let above = g.compare("greater", &x, &threshold)?;
    let softplus = g.where_(&above, &x, &soft)?;
    let a_log = g.reshape(a_log, &[1, hv])?;
    let rate = g.unary("exp", &a_log)?;
    let rate = g.unary("neg", &rate)?;
    let gate = g.mul(&rate, &softplus)?;
    let b = g.cast(b, Dtype::F32)?;
    let beta = g.unary("sigmoid", &b)?;
    let beta = g.cast(&beta, Dtype::Bf16)?;
    let beta = g.cast(&beta, Dtype::F32)?;
    Ok((g.unary("exp", &gate)?, beta))
}

/// The GDN decode core on a BF16 state pool (`gdn_hpu._decode_step_graph_mme`): one token a request.
///
/// `mixed_qkv` [B, W] BF16, `a`/`b` [B, HV] BF16, `conv_weights` [W, taps] BF16, `a_log` [HV] F32, `dt_bias` [HV],
/// `pool_index` [B] I32 (`layer * slots + slot`). Updates the request's conv window and state in place; returns the
/// core output [B, HV, V] BF16.
#[allow(clippy::too_many_arguments)]
pub fn gdn_core(
    g: &mut Graph,
    shape: GdnShape,
    mixed_qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    conv_weights: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    pools: &mut GdnPools,
    pool_index: &Tensor,
    probes: bool,
) -> Result<Tensor> {
    let probe = |g: &mut Graph, name: &str, t: &Tensor| -> Result<()> {
        if !probes {
            return Ok(());
        }
        let out = g.input(&format!("probe_{name}"), Dtype::F32, &t.shape)?;
        g.cast_into(t, &out)
    };
    let (h, hv, d, taps) = (shape.key_heads, shape.value_heads, shape.head_dim, shape.conv_taps);
    let w = shape.conv_width();
    let batch = mixed_qkv.shape[0];

    let (decay, beta) = gdn_gating(g, a, b, a_log, dt_bias)?; // [B, HV]
    probe(g, "decay", &decay)?;
    probe(g, "beta", &beta)?;

    // Small batches: native kernels for the conv (spread over the channels, the window shifted in place) and for the
    // recurrence (q/k normalized, S' = d S + delta k^T in place, S'.q returned); their TPC scans beat the graph's
    // gathers and the MME dots until the batch fills the MME (single-stream latency).
    if batch <= PACKED_DECODE_MAX_BATCH && !probes {
        let mixed = g
            .node::<u8>(
                "flashinfer_gaudi_gdn_conv_silu_bf16_gaudi2",
                &[Some(mixed_qkv), Some(&pools.conv), Some(conv_weights), Some(pool_index)],
                &[(Dtype::Bf16, &[batch, w])],
                None,
            )?
            .remove(0);
        let beta = g.cast(&beta, Dtype::Bf16)?;
        return Ok(g
            .node::<u8>(
                "flashinfer_gaudi_gdn_decode_packed_bf16_f32state_gaudi2",
                &[Some(&pools.ssm), Some(&mixed), Some(&decay), Some(&beta), Some(pool_index)],
                &[(Dtype::Bf16, &[batch, hv, d])],
                None,
            )?
            .remove(0));
    }

    // Conv window [old taps, x], the shifted window written back, depthwise taps, SiLU.
    let index = g.cast(pool_index, Dtype::I64)?;
    let history = g.index_select(&pools.conv, 0, &index)?;
    let x = g.reshape(mixed_qkv, &[batch, 1, w])?;
    let window = g.concat(&[&history, &x], 1)?;
    let shifted = g.slice(&window, 1, 1, taps)?;
    // Later readers take the written pool: the graph compiler orders accesses to shared memory by data dependency.
    pools.conv = g.index_copy_(&pools.conv, 0, &index, &shifted)?;
    let window = g.cast(&window, Dtype::F32)?;
    let weights = g.cast(conv_weights, Dtype::F32)?;
    let weights = g.reshape(&weights, &[1, taps, w])?;
    let taps_out = g.mul(&window, &weights)?;
    let conv = g.sum(&taps_out, &[1], false)?;
    let mixed = g.unary("silu", &conv)?;
    probe(g, "mixed", &mixed)?;

    let decay3 = g.reshape(&decay, &[batch, hv, 1])?;
    let beta3 = g.reshape(&beta, &[batch, hv, 1])?;

    // q/k L2-normalized and repeated over the value heads; q scaled by head_dim^-0.5.
    let repeat = hv / h;
    let head = |g: &mut Graph, start: u64, heads: u64| -> Result<Tensor> {
        let part = g.slice(&mixed, -1, start, start + heads * d)?;
        g.reshape(&part, &[batch, heads, d])
    };
    let l2_repeat = |g: &mut Graph, x: &Tensor| -> Result<Tensor> {
        let square = g.mul(x, x)?;
        let total = g.sum(&square, &[-1], true)?;
        let eps = g.constant(Dtype::F32, &[1, 1, 1], 1e-6)?;
        let total = g.add(&total, &eps)?;
        let inv = g.unary("rsqrt", &total)?;
        let normed = g.mul(x, &inv)?;
        let normed = g.reshape(&normed, &[batch, h, 1, d])?;
        let normed = g.expand(&normed, &[batch, h, repeat, d])?;
        g.reshape(&normed, &[batch, hv, d])
    };
    let q = head(g, 0, h)?;
    let k = head(g, h * d, h)?;
    let v = head(g, 2 * h * d, hv)?;
    let q = l2_repeat(g, &q)?;
    let q = g.scale(&q, (d as f32).powf(-0.5))?;
    let k = l2_repeat(g, &k)?;
    probe(g, "q", &q)?;
    probe(g, "k", &k)?;

    // S.[k q] on the MME over the request's gathered state.
    let state = g.index_select(&pools.ssm, 0, &index)?;
    let key = g.cast(&k, Dtype::Bf16)?;
    let query = g.cast(&q, Dtype::Bf16)?;
    let key4 = g.reshape(&key, &[batch, hv, d, 1])?;
    let query4 = g.reshape(&query, &[batch, hv, d, 1])?;
    let kq = g.concat(&[&key4, &query4], -1)?;
    let dots = g.bmm(&state, &kq, false)?;
    let dots = g.cast(&dots, Dtype::F32)?;
    probe(g, "dots", &dots)?;
    let dot_k = g.slice(&dots, -1, 0, 1)?;
    let dot_k = g.reshape(&dot_k, &[batch, hv, d])?;
    let dot_q = g.slice(&dots, -1, 1, 2)?;
    let dot_q = g.reshape(&dot_q, &[batch, hv, d])?;

    // delta = (v - d S.k) beta; out = d S.q + delta (q.k); the native kernel writes S' = d S + delta k^T in place.
    let decayed = g.mul(&decay3, &dot_k)?;
    let residual = g.sub(&v, &decayed)?;
    let delta = g.mul(&residual, &beta3)?;
    let qk = g.mul(&q, &k)?;
    let qk = g.sum(&qk, &[-1], true)?;
    let out = g.mul(&decay3, &dot_q)?;
    let correction = g.mul(&delta, &qk)?;
    let core = g.add(&out, &correction)?;
    probe(g, "delta", &delta)?;
    probe(g, "core_pre", &core)?;
    let core = g
        .node::<u8>(
            "flashinfer_gaudi_gdn_state_update_bf16_gaudi2",
            &[Some(&pools.ssm), Some(&key), Some(&delta), Some(&decay), Some(pool_index), Some(&core)],
            &[(Dtype::F32, &[batch, hv, d])],
            None,
        )?
        .remove(0);
    g.cast(&core, Dtype::Bf16)
}

/// Model-wide sizes the decoder layers need.
#[derive(Clone, Copy, Debug)]
pub struct QwenShape {
    pub hidden: u64,
    pub intermediate: u64,
    pub eps: f32,
    pub gdn: GdnShape,
}

/// Speculative verify's GDN core: request b's `steps` tokens (rows b * steps + t) run in order from its pool row
/// (`pools` at `pool_index` [B]), the window and state after token t going to row `step_index` [B] of `step_pools[t]`;
/// the pools are not touched (`verify_commit_graph` copies the accepted step back). One buffer a step: a graph
/// materializes only the last write of a persistent tensor, and two sections may not overlap, so every step's store is
/// its own tensor's only write. Returns [B * steps, HV, V] BF16.
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_core(
    g: &mut Graph,
    shape: GdnShape,
    mixed_qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    conv_weights: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    pools: &GdnPools,
    pool_index: &Tensor,
    step_pools: &[GdnPools],
    step_index: &Tensor,
) -> Result<Tensor> {
    let steps = step_pools.len() as u64;
    let batch = step_index.shape[0];
    let (hv, d, w) = (shape.value_heads, shape.head_dim, shape.conv_width());
    assert!(batch <= PACKED_DECODE_MAX_BATCH, "verify runs the packed decode kernels: at most {PACKED_DECODE_MAX_BATCH} requests");
    let (decay, beta) = gdn_gating(g, a, b, a_log, dt_bias)?;
    let beta = g.cast(&beta, Dtype::Bf16)?;
    let mixed = g.reshape(mixed_qkv, &[batch, steps, w])?;
    let decay = g.reshape(&decay, &[batch, steps, hv])?;
    let beta = g.reshape(&beta, &[batch, steps, hv])?;
    let at = |g: &mut Graph, x: &Tensor, t: u64| -> Result<Tensor> {
        let row = g.slice(x, 1, t, t + 1)?;
        let mut shape = x.shape.clone();
        shape.remove(1);
        g.reshape(&row, &shape)
    };
    // Step t reads the previous step's buffer (the pool for the first) and stores its own through the kernels' store
    // variants, which name that buffer as their second output: the next step's read is ordered after it.
    let (mut from, mut index_from) = (pools.clone(), pool_index.clone());
    let mut cores = Vec::new();
    for (t, into) in step_pools.iter().enumerate() {
        let t = t as u64;
        let x = at(g, &mixed, t)?;
        let conv_out = g.tmp(Dtype::Bf16, &[batch, w])?;
        let conv_into = g.written(&into.conv)?;
        g.node_into::<u8>(
            "flashinfer_gaudi_gdn_conv_silu_bf16_gaudi2",
            &[Some(&x), Some(&from.conv), Some(conv_weights), Some(&index_from), Some(step_index)],
            &[&conv_out, &conv_into],
            None,
        )?;
        let (step_decay, step_beta) = (at(g, &decay, t)?, at(g, &beta, t)?);
        let core = g.tmp(Dtype::Bf16, &[batch, hv, d])?;
        let ssm_into = g.written(&into.ssm)?;
        g.node_into::<u8>(
            "flashinfer_gaudi_gdn_decode_packed_bf16_f32state_gaudi2",
            &[Some(&from.ssm), Some(&conv_out), Some(&step_decay), Some(&step_beta), Some(&index_from), Some(step_index)],
            &[&core, &ssm_into],
            None,
        )?;
        cores.push(g.reshape(&core, &[batch, 1, hv, d])?);
        from = GdnPools { conv: conv_into, ssm: ssm_into, slots: into.slots };
        index_from = step_index.clone();
    }
    let cores: Vec<&Tensor> = cores.iter().collect();
    let out = g.concat(&cores, 1)?;
    g.reshape(&out, &[batch * steps, hv, d])
}

/// A GDN decoder layer's decode step (`Qwen3_5LinearDecoderLayer.forward` on Gaudi): returns (hidden, residual).
/// `residual` is None for the model's first layer. Weights are inputs named by their module path under `prefix`.
pub fn gdn_decoder_layer(
    g: &mut Graph,
    shape: QwenShape,
    prefix: &str,
    hidden: &Tensor,
    residual: &Tensor,
    pools: &mut GdnPools,
    pool_index: &Tensor,
) -> Result<(Tensor, Tensor)> {
    gdn_layer(g, shape, prefix, hidden, residual, |g, gdn, mixed_qkv, a, b, conv_weights, a_log, dt_bias| {
        gdn_core(g, gdn, mixed_qkv, a, b, conv_weights, a_log, dt_bias, pools, pool_index, false)
    })
}

/// A GDN decoder layer around `core`, which takes (mixed qkv [rows, W], a, b [rows, HV], conv weight [taps, W], A_log,
/// dt_bias) and returns [rows, HV, V] BF16: one token a request for decode, a chain of them for speculative verify.
pub fn gdn_layer(
    g: &mut Graph,
    shape: QwenShape,
    prefix: &str,
    hidden: &Tensor,
    residual: &Tensor,
    core: impl FnOnce(&mut Graph, GdnShape, &Tensor, &Tensor, &Tensor, &Tensor, &Tensor, &Tensor) -> Result<Tensor>,
) -> Result<(Tensor, Tensor)> {
    let gdn = shape.gdn;
    let (h, hv, d, taps) = (gdn.key_heads, gdn.value_heads, gdn.head_dim, gdn.conv_taps);
    let batch = hidden.shape[0];
    let input_norm = norm_plus_one(g, &format!("{prefix}.input_layernorm"), shape.hidden)?;
    let (rows, scale, residual) = add_norm_quant(g, hidden, residual, &input_norm, shape.eps)?;

    let attn = format!("{prefix}.linear_attn");
    let (key_dim, value_dim) = (h * d, hv * d);
    let (qkvz_w, qkvz_s) = fp8_weights(g, &format!("{attn}.in_proj_qkvz"), 2 * key_dim + 2 * value_dim, shape.hidden)?;
    let (ba_w, ba_s) = fp8_weights(g, &format!("{attn}.in_proj_ba"), 2 * hv, shape.hidden)?;
    let qkvz = fp8_gemm(g, &rows, &scale, &qkvz_w, &qkvz_s)?;
    let ba = fp8_gemm(g, &rows, &scale, &ba_w, &ba_s)?;
    let mixed_qkv = g.slice(&qkvz, -1, 0, 2 * key_dim + value_dim)?;
    let z = g.slice(&qkvz, -1, 2 * key_dim + value_dim, 2 * key_dim + 2 * value_dim)?;
    let b = g.slice(&ba, -1, 0, hv)?;
    let a = g.slice(&ba, -1, hv, 2 * hv)?;

    // Taps-major [taps, W]: `{conv}.weight_taps`, made at load (each tap one contiguous row for the conv kernel).
    let conv_weights = g.input(&format!("{attn}.conv1d.weight_taps"), Dtype::Bf16, &[taps, gdn.conv_width()])?;
    let a_log = g.input(&format!("{attn}.A_log"), Dtype::F32, &[hv])?;
    let dt_bias = g.input(&format!("{attn}.dt_bias"), Dtype::Bf16, &[hv])?;
    let core = core(g, gdn, &mixed_qkv, &a, &b, &conv_weights, &a_log, &dt_bias)?;

    let norm_w = g.input(&format!("{attn}.norm.weight"), Dtype::Bf16, &[d])?;
    let core = g.reshape(&core, &[batch, hv * d])?;
    let (rows, scale) = gated_norm_quant(g, &core, &z, &norm_w, shape.eps)?;
    let (out_w, out_s) = fp8_weights(g, &format!("{attn}.out_proj"), shape.hidden, value_dim)?;
    let attn_out = fp8_gemm(g, &rows, &scale, &out_w, &out_s)?;

    let post_norm = norm_plus_one(g, &format!("{prefix}.post_attention_layernorm"), shape.hidden)?;
    let (rows, scale, residual) = add_norm_quant(g, &attn_out, &residual, &post_norm, shape.eps)?;
    let out = mlp_quantized(g, &rows, &scale, &format!("{prefix}.mlp"), shape.hidden, shape.intermediate)?;
    Ok((out, residual))
}

/// Full-attention geometry (TP1): query heads, KV heads, head dim, rotary dims and the M-RoPE sections' width.
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rotary_dim: u64,
}

/// What a decode step's attention layers share: the batch's KV rows and positions (`paged_backend._Plan`), the rotary
/// table and the M-RoPE axis selection. Every one is a launch input.
pub struct AttentionPlan {
    /// [B, Lk] I64 rows of the KV buffers (padded with row 0).
    pub kv_index: Tensor,
    /// [B] I32 tokens of KV each request holds, this step's included (comparisons have no I64 kernel).
    pub kv_len: Tensor,
    /// [B, 1] I32 position of this step's token.
    pub q_pos: Tensor,
    /// [B] I64 KV row this step's token is written to.
    pub out_cache_loc: Tensor,
    /// [Lk] I32 0..Lk.
    pub key_positions: Tensor,
    /// [B, 1, rotary_dim / 2] BF16 cos and sin of this step's tokens.
    pub rope: (Tensor, Tensor),
}

/// The widest decode batch whose attention layers read the step's rotary cos/sin from the embed launch instead of
/// gathering them each (measured per layer: 128 rows 2.735 -> 2.712 ms, 256 rows 5.516 -> 5.589 ms).
const SHARED_ROPE_MAX_BATCH: u64 = 128;

impl AttentionPlan {
    pub fn inputs(g: &mut Graph, shape: AttentionShape, batch: u64, kv_len: u64, max_positions: u64) -> Result<Self> {
        let half = shape.rotary_dim / 2;
        let rope = if batch <= SHARED_ROPE_MAX_BATCH {
            (g.input("rope_cos", Dtype::Bf16, &[batch, 1, half])?, g.input("rope_sin", Dtype::Bf16, &[batch, 1, half])?)
        } else {
            let positions = g.input("positions", Dtype::I64, &[3 * batch])?;
            let mrope_select = g.input("mrope_select", Dtype::I64, &[half])?;
            let cos_sin_cache = g.input("cos_sin_cache", Dtype::Bf16, &[max_positions, shape.rotary_dim])?;
            mrope_cos_sin(g, shape, &cos_sin_cache, &mrope_select, &positions, batch)?
        };
        Ok(Self {
            kv_index: g.input("kv_index", Dtype::I64, &[batch, kv_len])?,
            kv_len: g.input("kv_len", Dtype::I32, &[batch])?,
            q_pos: g.input("q_pos", Dtype::I32, &[batch, 1])?,
            out_cache_loc: g.input("out_cache_loc", Dtype::I64, &[batch])?,
            key_positions: g.input("key_positions", Dtype::I32, &[kv_len])?,
            rope,
        })
    }
}

/// cos and sin [T, 1, rotary_dim / 2] BF16 for `tokens` tokens whose M-RoPE positions are `positions` [3 * T]
/// (temporal, height, width), the axes interleaved as `mrope_select` picks them.
pub fn mrope_cos_sin(
    g: &mut Graph,
    shape: AttentionShape,
    cos_sin_cache: &Tensor,
    mrope_select: &Tensor,
    positions: &Tensor,
    tokens: u64,
) -> Result<(Tensor, Tensor)> {
    let half = shape.rotary_dim / 2;
    let rows = g.index_select(cos_sin_cache, 0, positions)?; // [3T, rotary_dim]
    let rows = g.reshape(&rows, &[3, tokens, shape.rotary_dim])?;
    let pick = |g: &mut Graph, start: u64| -> Result<Tensor> {
        let part = g.slice(&rows, -1, start, start + half)?; // [3, T, half]
        let part = g.permute(&part, &[1, 2, 0])?; // [T, half, 3]
        let part = g.reshape(&part, &[tokens, 3 * half])?;
        let part = g.index_select(&part, 1, mrope_select)?; // [T, half]
        g.reshape(&part, &[tokens, 1, half])
    };
    Ok((pick(g, 0)?, pick(g, half)?))
}

/// NeoX rotary on the first `rotary_dim` dims of x [B, heads, head_dim] BF16 (`apply_rotary_emb`, in x's dtype).
pub(super) fn rotate(g: &mut Graph, x: &Tensor, cos: &Tensor, sin: &Tensor, rotary_dim: u64) -> Result<Tensor> {
    let head_dim = *x.shape.last().unwrap();
    let half = rotary_dim / 2;
    let x1 = g.slice(x, -1, 0, half)?;
    let x2 = g.slice(x, -1, half, rotary_dim)?;
    let rest = g.slice(x, -1, rotary_dim, head_dim)?;
    let a = g.mul(&x1, cos)?;
    let b = g.mul(&x2, sin)?;
    let o1 = g.sub(&a, &b)?;
    let c = g.mul(&x2, cos)?;
    let d = g.mul(&x1, sin)?;
    let o2 = g.add(&c, &d)?;
    g.concat(&[&o1, &o2, &rest], -1)
}

/// A full-attention layer's KV buffer [rows, KV heads, D]: BF16, or FP8 E4M3 bytes bound as BF16 [rows, KV heads,
/// D / 2]. FP8 rows move as BF16 and are reinterpreted only once gathered: Synapse's FP8 gather reserves a copy of its
/// whole input, so a 1M-row FP8 cache stopped compiling past 48 decode blocks (~96 GB of copies).
#[derive(Clone)]
pub struct KvBuffer {
    pub tensor: Tensor,
    pub fp8: bool,
    head_dim: u64,
}

impl KvBuffer {
    pub fn input(g: &mut Graph, name: &str, layout: &DecodeLayout, attention: AttentionShape) -> Result<Self> {
        let fp8 = match layout.kv_dtype {
            Dtype::Bf16 => false,
            Dtype::Fp8 => true,
            other => panic!("a KV buffer is BF16 or FP8, not {other:?}"),
        };
        let width = if fp8 { attention.head_dim / 2 } else { attention.head_dim };
        let tensor = g.input(name, Dtype::Bf16, &[layout.kv_rows, attention.kv_heads, width])?;
        Ok(Self { tensor, fp8, head_dim: attention.head_dim })
    }

    /// `x` [N, KV heads, D] BF16 written at the rows `index` [N] I64; reads of the returned buffer follow the write.
    pub fn write(&self, g: &mut Graph, index: &Tensor, x: &Tensor) -> Result<Self> {
        let source = if self.fp8 {
            // cast_bf16_to_f8 refuses an output that is reinterpreted (GLUE_INCOMPATIBLE_DATA_TYPE); the quantizer
            // at scale 1.0 writes the same E4M3 values.
            let unit = g.constant(Dtype::F32, &[1], 1.0)?;
            let quantized = g.convert_to_fp8(x, &unit)?;
            let mut packed = x.shape.clone();
            *packed.last_mut().unwrap() /= 2;
            g.reinterpret(&quantized, Dtype::Bf16, &packed)?
        } else {
            x.clone()
        };
        Ok(Self { tensor: g.index_copy_(&self.tensor, 0, index, &source)?, ..self.clone() })
    }

    /// The rows `index` [N] I64 as [N, KV heads, D] in `dtype`.
    pub fn read(&self, g: &mut Graph, index: &Tensor, dtype: Dtype) -> Result<Tensor> {
        let rows = g.index_select(&self.tensor, 0, index)?;
        if !self.fp8 {
            return g.cast(&rows, dtype);
        }
        let rows = g.reinterpret(&rows, Dtype::Fp8, &[index.shape[0], self.tensor.shape[1], self.head_dim])?;
        // cast_f8_to_bf16 on a reinterpreted input fails some graphs ("required data type is less precise").
        let unit = g.constant(Dtype::F32, &[1], 1.0)?;
        g.convert_from_fp8(&rows, &unit, dtype)
    }
}

/// Decode attention over the plan's KV rows (`paged_backend._paged_attend_eager` with one query a request): `q`
/// [B, heads, D] BF16 against the layer's cache; returns [B, heads * Dv] BF16.
fn paged_decode_attention(
    g: &mut Graph,
    shape: AttentionShape,
    q: &Tensor,
    k_cache: &KvBuffer,
    v_cache: &KvBuffer,
    plan: &AttentionPlan,
    scaling: f32,
) -> Result<Tensor> {
    // One request attends in a single block: at one row each block's softmax chain is a run of latency-bound small
    // nodes (128K keys: 1.236 -> 0.755 ms, 275 MB workspace). Wider batches keep 4096-key blocks: longer ones measured
    // slower from two rows up (8 x 128K: 3.10 -> 4.93 ms) and their workspace grows past a gigabyte.
    const BLOCK: u64 = 4096;
    const MASKED: f32 = -1e30;
    let (heads, kv_heads, d) = (shape.heads, shape.kv_heads, shape.head_dim);
    let group = heads / kv_heads;
    let batch = q.shape[0];
    let keys_total = plan.kv_index.shape[1];
    let block_keys = if batch == 1 { keys_total } else { BLOCK };
    let qh = g.reshape(q, &[batch, kv_heads, group, d])?;
    let q_pos = g.reshape(&plan.q_pos, &[batch, 1, 1, 1])?;
    let kv_len = g.reshape(&plan.kv_len, &[batch, 1, 1, 1])?;
    let mut state: Option<(Tensor, Tensor, Tensor)> = None;
    let mut start = 0;
    while start < keys_total {
        let block = block_keys.min(keys_total - start);
        let index = g.slice(&plan.kv_index, 1, start, start + block)?;
        let rows = g.reshape(&index, &[batch * block])?;
        let keys = k_cache.read(g, &rows, q.dtype)?;
        let keys = g.reshape(&keys, &[batch, block, kv_heads, d])?;
        let keys = g.permute(&keys, &[0, 2, 1, 3])?;
        let values = v_cache.read(g, &rows, q.dtype)?;
        let values = g.reshape(&values, &[batch, block, kv_heads, d])?;
        let values = g.permute(&values, &[0, 2, 1, 3])?;
        let scores = g.bmm(&qh, &keys, true)?; // [B, KVH, g, block]
        let scores = g.cast(&scores, Dtype::F32)?;
        let scores = g.scale(&scores, scaling)?;
        let key_pos = g.slice(&plan.key_positions, 0, start, start + block)?;
        let key_pos = g.reshape(&key_pos, &[1, 1, 1, block])?;
        let causal = g.compare("less_equal", &key_pos, &q_pos)?;
        let inside = g.compare("less", &key_pos, &kv_len)?;
        let valid = g.and(&causal, &inside)?;
        let invalid = g.unary("not", &valid)?;
        let scores = g.masked_fill(&scores, &invalid, MASKED)?;
        let block_max = g.amax(&scores, &[-1], true)?;
        let (running_max, running_sum, acc) = match state.take() {
            None => {
                let shifted = g.sub(&scores, &block_max)?;
                let probs = g.unary("exp", &shifted)?;
                let total = g.sum(&probs, &[-1], true)?;
                let probs = g.cast(&probs, q.dtype)?;
                let part = g.bmm(&probs, &values, false)?;
                (block_max, total, g.cast(&part, Dtype::F32)?)
            }
            Some((running_max, running_sum, acc)) => {
                let new_max = g.maximum(&running_max, &block_max)?;
                let gap = g.sub(&running_max, &new_max)?;
                let rescale = g.unary("exp", &gap)?;
                let shifted = g.sub(&scores, &new_max)?;
                let probs = g.unary("exp", &shifted)?;
                let total = g.sum(&probs, &[-1], true)?;
                let kept = g.mul(&running_sum, &rescale)?;
                let running_sum = g.add(&kept, &total)?;
                let probs = g.cast(&probs, q.dtype)?;
                let part = g.bmm(&probs, &values, false)?;
                let part = g.cast(&part, Dtype::F32)?;
                let kept = g.mul(&acc, &rescale)?;
                (new_max, running_sum, g.add(&kept, &part)?)
            }
        };
        state = Some((running_max, running_sum, acc));
        start += block;
    }
    let (_, running_sum, acc) = state.expect("an attention over no keys");
    let out = g.div(&acc, &running_sum)?; // [B, KVH, g, D]
    let out = g.cast(&out, q.dtype)?;
    g.reshape(&out, &[batch, heads * d])
}

/// A full-attention decoder layer's decode step (`Qwen3_5AttentionDecoderLayer.forward` on Gaudi): returns (hidden,
/// residual). `k_cache`/`v_cache` are the layer's KV buffers [rows, KV heads, D], persistent, BF16 or FP8.
#[allow(clippy::too_many_arguments)]
pub fn attention_decoder_layer(
    g: &mut Graph,
    shape: QwenShape,
    attention: AttentionShape,
    prefix: &str,
    k_cache: &KvBuffer,
    v_cache: &KvBuffer,
    hidden: &Tensor,
    residual: &Tensor,
    plan: &AttentionPlan,
) -> Result<(Tensor, Tensor)> {
    let (heads, kv_heads, d) = (attention.heads, attention.kv_heads, attention.head_dim);
    let batch = hidden.shape[0];
    let input_norm = norm_plus_one(g, &format!("{prefix}.input_layernorm"), shape.hidden)?;
    let (rows, scale, residual) = add_norm_quant(g, hidden, residual, &input_norm, shape.eps)?;

    // Qwen3_5AttentionDecoderLayer holds its projections, norms and rotary itself (no self_attn submodule).
    let attn = prefix.to_string();
    let (q_size, kv_size) = (heads * d, kv_heads * d);
    let (qkv_w, qkv_s) = fp8_weights(g, &format!("{attn}.qkv_proj"), 2 * q_size + 2 * kv_size, shape.hidden)?;
    let qkv = fp8_gemm(g, &rows, &scale, &qkv_w, &qkv_s)?;
    let q_gate = g.slice(&qkv, -1, 0, 2 * q_size)?;
    let q_gate = g.reshape(&q_gate, &[batch, heads, 2 * d])?;
    let q = g.slice(&q_gate, -1, 0, d)?;
    let gate = g.slice(&q_gate, -1, d, 2 * d)?;
    let k = g.slice(&qkv, -1, 2 * q_size, 2 * q_size + kv_size)?;
    let v = g.slice(&qkv, -1, 2 * q_size + kv_size, 2 * q_size + 2 * kv_size)?;

    let q_norm = g.input(&format!("{attn}.q_norm.weight"), Dtype::Bf16, &[d])?;
    let k_norm = g.input(&format!("{attn}.k_norm.weight"), Dtype::Bf16, &[d])?;
    let q = gemma_norm(g, &q, &q_norm, shape.eps)?;
    let k = g.reshape(&k, &[batch, kv_heads, d])?;
    let k = gemma_norm(g, &k, &k_norm, shape.eps)?;
    let (cos, sin) = plan.rope.clone();
    let q = rotate(g, &q, &cos, &sin, attention.rotary_dim)?;
    let k = rotate(g, &k, &cos, &sin, attention.rotary_dim)?;

    let v = g.reshape(&v, &[batch, kv_heads, d])?;
    // The attention reads the caches as written, so the write is ordered before it.
    let k_cache = k_cache.write(g, &plan.out_cache_loc, &k)?;
    let v_cache = v_cache.write(g, &plan.out_cache_loc, &v)?;
    let attended = paged_decode_attention(g, attention, &q, &k_cache, &v_cache, plan, (d as f32).powf(-0.5))?;

    let gate = g.reshape(&gate, &[batch, heads * d])?;
    let gate = g.unary("sigmoid", &gate)?;
    let attended = g.mul(&attended, &gate)?;
    let (o_w, o_s) = fp8_weights(g, &format!("{attn}.o_proj"), shape.hidden, q_size)?;
    let attn_out = fp8_linear(g, &attended, &o_w, &o_s)?;

    let post_norm = norm_plus_one(g, &format!("{prefix}.post_attention_layernorm"), shape.hidden)?;
    let (rows, scale, residual) = add_norm_quant(g, &attn_out, &residual, &post_norm, shape.eps)?;
    let out = mlp_quantized(g, &rows, &scale, &format!("{prefix}.mlp"), shape.hidden, shape.intermediate)?;
    Ok((out, residual))
}

/// The text model's configuration (`config.json`, its `text_config` when nested).
#[derive(Clone, Debug)]
pub struct QwenConfig {
    pub shape: QwenShape,
    pub attention: AttentionShape,
    pub vocab: u64,
    /// Per decoder layer: true for full attention, false for GDN.
    pub full_attention: Vec<bool>,
}

impl QwenConfig {
    pub fn from_json(text: &str) -> std::result::Result<Self, String> {
        let root: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let c = root.get("text_config").unwrap_or(&root);
        let num = |key: &str| c[key].as_u64().ok_or_else(|| format!("config.json has no integer {key}"));
        let partial = c["partial_rotary_factor"]
            .as_f64()
            .or_else(|| c["rope_parameters"]["partial_rotary_factor"].as_f64())
            .ok_or("config.json has no partial_rotary_factor")?;
        let head_dim = num("head_dim")?;
        let layers = num("num_hidden_layers")? as usize;
        let full_attention = match c["layer_types"].as_array() {
            Some(types) => types.iter().map(|t| t.as_str() == Some("full_attention")).collect(),
            None => {
                let interval = num("full_attention_interval")? as usize;
                (0..layers).map(|i| (i + 1) % interval == 0).collect()
            }
        };
        Ok(Self {
            shape: QwenShape {
                hidden: num("hidden_size")?,
                intermediate: num("intermediate_size")?,
                eps: c["rms_norm_eps"].as_f64().ok_or("config.json has no rms_norm_eps")? as f32,
                gdn: GdnShape {
                    key_heads: num("linear_num_key_heads")?,
                    value_heads: num("linear_num_value_heads")?,
                    head_dim: num("linear_key_head_dim")?,
                    conv_taps: num("linear_conv_kernel_dim")?,
                },
            },
            attention: AttentionShape {
                heads: num("num_attention_heads")?,
                kv_heads: num("num_key_value_heads")?,
                head_dim,
                rotary_dim: (head_dim as f64 * partial) as u64,
            },
            vocab: num("vocab_size")?,
            full_attention,
        })
    }

    pub fn gdn_layers(&self) -> u64 {
        self.full_attention.iter().filter(|&&f| !f).count() as u64
    }
}

/// Where the serving process's tensors are, for the names a decode step binds.
#[derive(Clone, Debug)]
pub struct DecodeLayout {
    /// The decoder layers' module path ("model.layers").
    pub layers_prefix: String,
    pub embed: String,
    pub final_norm: String,
    /// Rows of each full-attention layer's KV buffers.
    pub kv_rows: u64,
    /// The KV buffers' element type: BF16, or FP8 E4M3 at scale 1.0 (the PyTorch backend's FP8 KV with no checkpoint
    /// scales, `paged_backend._kv_scales`).
    pub kv_dtype: Dtype,
    /// GDN state slots a layer holds.
    pub slots: u64,
    /// Rows a layer's speculative verify buffers hold a step (the most requests a verify takes; 0 without).
    pub spec_slots: u64,
    pub max_positions: u64,
}

/// The weight prefix of a layer graph: a launch binds `layer.<path>` to `<layers_prefix>.<index>.<path>`.
pub const LAYER: &str = "layer";

/// A layer graph's activations in and out: `hidden_in`/`residual_in` [rows, hidden] BF16 to `hidden_out`/
/// `residual_out`. The model's first layer reads a zero residual (x + 0 == x, as the first layer's `residual=None`).
pub struct LayerIo {
    pub hidden_in: Tensor,
    pub residual_in: Tensor,
}

impl LayerIo {
    pub fn inputs(g: &mut Graph, rows: u64, hidden: u64) -> Result<Self> {
        Ok(Self {
            hidden_in: g.input("hidden_in", Dtype::Bf16, &[rows, hidden])?,
            residual_in: g.input("residual_in", Dtype::Bf16, &[rows, hidden])?,
        })
    }

    pub fn outputs(g: &mut Graph, hidden: &Tensor, residual: &Tensor) -> Result<()> {
        let hidden_out = g.input("hidden_out", Dtype::Bf16, &hidden.shape)?;
        let residual_out = g.input("residual_out", Dtype::Bf16, &residual.shape)?;
        g.cast_into(hidden, &hidden_out)?;
        g.cast_into(residual, &residual_out)
    }
}

/// The embedding gather for `rows` tokens: `input_ids` [rows] I64 to `hidden_out` [rows, hidden].
pub fn embed_graph(g: &mut Graph, config: &QwenConfig, layout: &DecodeLayout, rows: u64) -> Result<()> {
    let input_ids = g.input("input_ids", Dtype::I64, &[rows])?;
    let embed = g.input(&format!("{}.weight", layout.embed), Dtype::Bf16, &[config.vocab, config.shape.hidden])?;
    let hidden = g.index_select(&embed, 0, &input_ids)?;
    let out = g.input("hidden_out", Dtype::Bf16, &[rows, config.shape.hidden])?;
    g.cast_into(&hidden, &out)?;
    // The step's rotary cos/sin, once for every attention layer of the step (each gathered them itself).
    let attention = config.attention;
    let positions = g.input("positions", Dtype::I64, &[3 * rows])?;
    let mrope_select = g.input("mrope_select", Dtype::I64, &[attention.rotary_dim / 2])?;
    let cos_sin_cache = g.input("cos_sin_cache", Dtype::Bf16, &[layout.max_positions, attention.rotary_dim])?;
    let (cos, sin) = mrope_cos_sin(g, attention, &cos_sin_cache, &mrope_select, &positions, rows)?;
    let half = attention.rotary_dim / 2;
    let rope_cos = g.input("rope_cos", Dtype::Bf16, &[rows, 1, half])?;
    let rope_sin = g.input("rope_sin", Dtype::Bf16, &[rows, 1, half])?;
    g.cast_into(&cos, &rope_cos)?;
    g.cast_into(&sin, &rope_sin)
}

/// The model's final norm over the last layer's (hidden, residual): `hidden_out` [rows, hidden].
pub fn final_graph(g: &mut Graph, config: &QwenConfig, layout: &DecodeLayout, rows: u64) -> Result<()> {
    let shape = config.shape;
    let io = LayerIo::inputs(g, rows, shape.hidden)?;
    let weight = g.input(&format!("{}.weight", layout.final_norm), Dtype::Bf16, &[shape.hidden])?;
    let (normed, _) = add_gemma_norm(g, &io.hidden_in, &io.residual_in, &weight, shape.eps)?;
    let out = g.input("hidden_out", Dtype::Bf16, &[rows, shape.hidden])?;
    g.cast_into(&normed, &out)
}

/// The MTP draft head's input for `rows` tokens (`Qwen3_5ForCausalLMMTP.forward` before its decoder layer): the
/// token embeddings `hidden_in` and the target's hidden states `target_hidden` [rows, hidden], each Gemma-normed,
/// concatenated and projected by `mtp.fc` (BF16 [hidden, 2 * hidden]) to `hidden_out`.
pub fn mtp_head_graph(g: &mut Graph, config: &QwenConfig, rows: u64) -> Result<()> {
    let (h, eps) = (config.shape.hidden, config.shape.eps);
    let embeds = g.input("hidden_in", Dtype::Bf16, &[rows, h])?;
    let target = g.input("target_hidden", Dtype::Bf16, &[rows, h])?;
    let embed_norm = g.input("mtp.pre_fc_norm_embedding.weight", Dtype::Bf16, &[h])?;
    let hidden_norm = g.input("mtp.pre_fc_norm_hidden.weight", Dtype::Bf16, &[h])?;
    let embeds = gemma_norm(g, &embeds, &embed_norm, eps)?;
    let target = gemma_norm(g, &target, &hidden_norm, eps)?;
    let joined = g.concat(&[&embeds, &target], -1)?;
    let fc = g.input("mtp.fc.weight", Dtype::Bf16, &[h, 2 * h])?;
    let out = g.bmm(&joined, &fc, true)?;
    let hidden_out = g.input("hidden_out", Dtype::Bf16, &[rows, h])?;
    g.cast_into(&out, &hidden_out)
}

/// Any GDN layer's decode step for `batch` requests: its pool layer is `pool_offset` [1] I32 (`layer * slots`),
/// bound per launch, so the 48 GDN layers share this one recipe.
pub fn decode_gdn_graph(g: &mut Graph, config: &QwenConfig, layout: &DecodeLayout, batch: u64) -> Result<()> {
    let shape = config.shape;
    let io = LayerIo::inputs(g, batch, shape.hidden)?;
    let cache_indices = g.input("cache_indices", Dtype::I32, &[batch])?;
    let pool_offset = g.input("pool_offset", Dtype::I32, &[1])?;
    let mut pools = GdnPools::inputs(g, shape.gdn, config.gdn_layers(), layout.slots)?;
    let pool_index = g.add(&cache_indices, &pool_offset)?;
    let (hidden, residual) =
        gdn_decoder_layer(g, shape, LAYER, &io.hidden_in, &io.residual_in, &mut pools, &pool_index)?;
    LayerIo::outputs(g, &hidden, &residual)
}

/// Any GDN layer's speculative verify for `batch` requests of `steps` tokens each, rows request-major. The full
/// attention layers run their decode graph at `batch * steps` rows (each token one row over its request's keys).
pub fn verify_gdn_graph(g: &mut Graph, config: &QwenConfig, layout: &DecodeLayout, batch: u64, steps: u64) -> Result<()> {
    let shape = config.shape;
    let io = LayerIo::inputs(g, batch * steps, shape.hidden)?;
    let cache_indices = g.input("cache_indices", Dtype::I32, &[batch])?;
    let pool_offset = g.input("pool_offset", Dtype::I32, &[1])?;
    let pools = GdnPools::inputs(g, shape.gdn, config.gdn_layers(), layout.slots)?;
    let pool_index = g.add(&cache_indices, &pool_offset)?;
    // Each launch binds its layer's rows of the step buffers ([spec_slots, ...]), request b at row b (`step_rows`):
    // a launch may write a whole output tensor back (a step's last buffer, only written, measured clobbering the rows
    // an earlier layer's launch wrote when bound whole), so no two launches share a bound tensor's rows.
    let step_index = g.input("step_rows", Dtype::I32, &[batch])?;
    let step_pools = (0..steps)
        .map(|t| GdnPools::named(g, &format!("step{t}_"), shape.gdn, 1, layout.spec_slots))
        .collect::<Result<Vec<_>>>()?;
    let (hidden, residual) = gdn_layer(g, shape, LAYER, &io.hidden_in, &io.residual_in, |g, gdn, mixed, a, b, conv, a_log, dt_bias| {
        gdn_verify_core(g, gdn, mixed, a, b, conv, a_log, dt_bias, &pools, &pool_index, &step_pools, &step_index)
    })?;
    LayerIo::outputs(g, &hidden, &residual)
}

/// After a verify of `batch` requests: every GDN layer's pool row of request b takes its window and state after its
/// last accepted token, `step<last[b]>`'s row (layer * spec_slots + b); a request with no accepted step (last < 0)
/// keeps its own. `pool_rows` / `step_rows` [layers * B] I64 index the pools and the step buffers, `last` [layers * B]
/// I32 is each row's request's step.
pub fn verify_commit_graph(g: &mut Graph, config: &QwenConfig, layout: &DecodeLayout, batch: u64, steps: u64) -> Result<()> {
    let gdn = config.shape.gdn;
    let rows = config.gdn_layers() * batch;
    let pool_rows = g.input("commit_pool_rows", Dtype::I64, &[rows])?;
    let step_rows = g.input("commit_step_rows", Dtype::I64, &[rows])?;
    let last = g.input("commit_last", Dtype::I32, &[rows])?;
    let pools = GdnPools::inputs(g, gdn, config.gdn_layers(), layout.slots)?;
    let step_pools = (0..steps)
        .map(|t| GdnPools::named(g, &format!("step{t}_"), gdn, config.gdn_layers(), layout.spec_slots))
        .collect::<Result<Vec<_>>>()?;
    let pick = |g: &mut Graph, pool: &Tensor, buffers: Vec<&Tensor>| -> Result<()> {
        let mut value = g.index_select(pool, 0, &pool_rows)?;
        for (t, buffer) in buffers.into_iter().enumerate() {
            let step = g.index_select(buffer, 0, &step_rows)?;
            let t = g.constant(Dtype::I32, &[1], t as f32)?;
            let chosen = g.compare("equal", &last, &t)?;
            let mut shape = vec![rows];
            shape.extend(std::iter::repeat_n(1, pool.shape.len() - 1));
            let chosen = g.reshape(&chosen, &shape)?;
            value = g.where_(&chosen, &step, &value)?;
        }
        g.index_copy_(pool, 0, &pool_rows, &value)?;
        Ok(())
    };
    pick(g, &pools.conv, step_pools.iter().map(|p| &p.conv).collect())?;
    pick(g, &pools.ssm, step_pools.iter().map(|p| &p.ssm).collect())
}

/// Any full-attention layer's decode step for `batch` requests over a KV bucket of `kv_len` keys; its KV buffers
/// (`k_cache`/`v_cache`) are bound per launch.
pub fn decode_attention_graph(
    g: &mut Graph,
    config: &QwenConfig,
    layout: &DecodeLayout,
    batch: u64,
    kv_len: u64,
) -> Result<()> {
    let shape = config.shape;
    let attention = config.attention;
    let io = LayerIo::inputs(g, batch, shape.hidden)?;
    let plan = AttentionPlan::inputs(g, attention, batch, kv_len, layout.max_positions)?;
    let k_cache = KvBuffer::input(g, "k_cache", layout, attention)?;
    let v_cache = KvBuffer::input(g, "v_cache", layout, attention)?;
    let (hidden, residual) =
        attention_decoder_layer(g, shape, attention, LAYER, &k_cache, &v_cache, &io.hidden_in, &io.residual_in, &plan)?;
    LayerIo::outputs(g, &hidden, &residual)
}

/// The LM head over `rows` hidden states (`LogitsProcessor._compute_lm_head`: `hidden @ lm_head.weight.T` in
/// BF16): `hidden_in` [R, hidden] in, `logits` [R, vocab] out.
pub fn logits_step(g: &mut Graph, config: &QwenConfig, rows: u64) -> Result<()> {
    let hidden = g.input("hidden_in", Dtype::Bf16, &[rows, config.shape.hidden])?;
    let weight = g.input("lm_head.weight", Dtype::Bf16, &[config.vocab, config.shape.hidden])?;
    let logits = g.bmm(&hidden, &weight, true)?;
    let out = g.input("logits", Dtype::Bf16, &[rows, config.vocab])?;
    g.cast_into(&logits, &out)
}

/// The GDN decode core alone as a graph, with every operand an input (for checking against the PyTorch step).
pub fn gdn_decode_core_graph(g: &mut Graph, shape: GdnShape, batch: u64, layers: u64, slots: u64, layer: u64, probes: bool) -> Result<()> {
    let (hv, d) = (shape.value_heads, shape.head_dim);
    let mixed_qkv = g.input("mixed_qkv", Dtype::Bf16, &[batch, shape.conv_width()])?;
    let a = g.input("a", Dtype::Bf16, &[batch, hv])?;
    let b = g.input("b", Dtype::Bf16, &[batch, hv])?;
    let conv_weights = g.input("conv_weights", Dtype::Bf16, &[shape.conv_taps, shape.conv_width()])?;
    let a_log = g.input("A_log", Dtype::F32, &[hv])?;
    let dt_bias = g.input("dt_bias", Dtype::F32, &[hv])?;
    let mut pools = GdnPools::inputs(g, shape, layers, slots)?;
    let cache_indices = g.input("cache_indices", Dtype::I32, &[batch])?;
    let offset = g.constant(Dtype::I32, &[1], (layer * slots) as f32)?;
    let pool_index = g.add(&cache_indices, &offset)?;
    let core = gdn_core(g, shape, &mixed_qkv, &a, &b, &conv_weights, &a_log, &dt_bias, &mut pools, &pool_index, probes)?;
    let core = g.reshape(&core, &[1, batch, hv, d])?;
    let out = g.input("core", Dtype::Bf16, &[1, batch, hv, d])?;
    g.cast_into(&core, &out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_derives_layer_pattern_and_rotary_dims() {
        // Qwen3.8-27B's text_config, trimmed: no layer_types, so the pattern comes from full_attention_interval.
        let config = QwenConfig::from_json(
            r#"{"text_config": {"hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 8,
                "full_attention_interval": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 248320,
                "rms_norm_eps": 1e-6, "rope_parameters": {"partial_rotary_factor": 0.25}}}"#,
        )
        .unwrap();
        assert_eq!(config.full_attention, [false, false, false, true, false, false, false, true]);
        assert_eq!(config.gdn_layers(), 6);
        assert_eq!(config.attention.rotary_dim, 64);
        assert_eq!(config.shape.gdn.conv_width(), (2 * 16 + 48) * 128);
    }
}
