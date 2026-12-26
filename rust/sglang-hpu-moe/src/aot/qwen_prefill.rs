//! Qwen3.8 prefill, one sequence's chunk a launch: `T` token rows (the chunk's `n` real tokens, then padding) after a
//! cached prefix of up to `P` tokens. Op for op the PyTorch prefill on Gaudi: `gdn._conv_core_eager`,
//! `gdn._chunk_core_eager` (one sequence), and `paged_backend._extend_attend_eager` (fused-attention passes over the
//! chunk and the prefix, merged by their row statistics). Padding rows are zero in the recurrence, so they leave
//! the state unchanged, and write their K/V to the reserved row 0.

use super::ops::{Dtype, Graph, Tensor};
use super::qwen::{
    AttentionShape, DecodeLayout, GdnPools, GdnShape, KvBuffer, LAYER, LayerIo, QwenConfig, QwenShape, add_norm_quant,
    fp8_gemm, fp8_linear, fp8_weights, gated_norm_quant, gemma_norm, mlp_quantized, norm_plus_one, rotate,
};
use crate::synapse::Result;

/// The prefill token buckets' unit (`gdn.CHUNK`, the PyTorch path's chunk length).
pub const CHUNK: u64 = 64;

/// The chunked rule's chunk length for a `tokens` bucket: 128 where it divides, halving the serial state recurrence
/// (a chain of small matmuls a chunk) against more parallel work inside each chunk.
fn chunk_len(tokens: u64) -> u64 {
    if tokens % 128 == 0 { 128 } else { CHUNK }
}
/// `unit_lower_inverse`'s Newton base size (`gdn._INVERSE_BASE`).
const INVERSE_BASE: u64 = 16;
/// Keys of the cached prefix a fused-attention call takes: its scores are materialized ([KV heads, g * T, block]
/// BF16, 0.8 GB at a 2048-token chunk).
const PREFIX_BLOCK: u64 = 8192;

/// A prefill launch's inputs besides the model's tensors.
pub struct PrefillPlan {
    /// [T, 1, rotary_dim / 2] BF16 cos and sin of the chunk's tokens, written once a chunk by the embed launch.
    pub rope_cos: Tensor,
    pub rope_sin: Tensor,
    /// [T] I64 KV rows the chunk's tokens are written to, padding the reserved row 0.
    pub out_cache_loc: Tensor,
    /// [1] I32 real tokens in the chunk.
    pub seq_len: Tensor,
    /// [1] I32 cached tokens before the chunk.
    pub prefix_len: Tensor,
    /// [P] I64 KV rows of the cached prefix (padding row 0), or None for a P = 0 bucket.
    pub prefix_index: Option<Tensor>,
    /// [1] I32 the sequence's GDN state slot.
    pub cache_index: Tensor,
    /// [1, 1] BF16: 1 when the sequence carries state from an earlier chunk, else 0 (`has_initial_state`).
    pub has_state: Tensor,
    /// [taps - 1] I64 rows n.. of [history; tokens]: the conv window after the chunk's last real token.
    pub conv_tail: Tensor,
    /// [>= max(T, P, CHUNK)] I32 0, 1, 2, ...
    pub key_positions: Tensor,
}

impl PrefillPlan {
    pub fn inputs(g: &mut Graph, config: &QwenConfig, tokens: u64, prefix: u64) -> Result<Self> {
        let attention = config.attention;
        Ok(Self {
            rope_cos: g.input("rope_cos", Dtype::Bf16, &[tokens, 1, attention.rotary_dim / 2])?,
            rope_sin: g.input("rope_sin", Dtype::Bf16, &[tokens, 1, attention.rotary_dim / 2])?,
            out_cache_loc: g.input("out_cache_loc", Dtype::I64, &[tokens])?,
            seq_len: g.input("seq_len", Dtype::I32, &[1])?,
            prefix_len: g.input("prefix_len", Dtype::I32, &[1])?,
            prefix_index: if prefix > 0 { Some(g.input("prefix_index", Dtype::I64, &[prefix])?) } else { None },
            cache_index: g.input("cache_indices", Dtype::I32, &[1])?,
            has_state: g.input("has_state", Dtype::Bf16, &[1, 1])?,
            conv_tail: g.input("conv_tail", Dtype::I64, &[config.shape.gdn.conv_taps - 1])?,
            key_positions: g.input("key_positions", Dtype::I32, &[tokens.max(prefix).max(CHUNK)])?,
        })
    }

    /// [len] I32 0..len.
    fn arange(&self, g: &mut Graph, len: u64) -> Result<Tensor> {
        g.slice(&self.key_positions, 0, 0, len)
    }

    /// [T] F32: 1 for the chunk's real tokens, 0 for padding.
    fn valid(&self, g: &mut Graph, tokens: u64) -> Result<Tensor> {
        let rows = self.arange(g, tokens)?;
        let inside = g.compare("less", &rows, &self.seq_len)?;
        g.cast(&inside, Dtype::F32)
    }
}

/// (j <= i, j < i, j == i) over an n x n grid, I8.
fn triangle(g: &mut Graph, plan: &PrefillPlan, n: u64) -> Result<(Tensor, Tensor, Tensor)> {
    let index = plan.arange(g, n)?;
    let rows = g.reshape(&index, &[n, 1])?;
    let cols = g.reshape(&index, &[1, n])?;
    Ok((g.compare("less_equal", &cols, &rows)?, g.compare("less", &cols, &rows)?, g.compare("equal", &cols, &rows)?))
}

/// `gdn.unit_lower_inverse`: `(I + L)^-1` of `lower` [N, n, n] F32 (L strictly lower), Newton steps below
/// `INVERSE_BASE`, blocks above.
fn unit_lower_inverse(g: &mut Graph, plan: &PrefillPlan, lower: &Tensor) -> Result<Tensor> {
    let (batch, n) = (lower.shape[0], lower.shape[1]);
    if n <= INVERSE_BASE {
        let (_, strict, eye) = triangle(g, plan, n)?;
        let strict = g.cast(&strict, Dtype::F32)?;
        let strict = g.reshape(&strict, &[1, n, n])?;
        let eye = g.cast(&eye, Dtype::F32)?;
        let eye = g.reshape(&eye, &[1, n, n])?;
        let twice = g.add(&eye, &eye)?;
        let mut inverse = g.sub(&twice, lower)?;
        for _ in 0..((n - 1).ilog2() + 1 - 1) {
            let a = g.bmm(lower, &inverse, false)?;
            let a = g.mul(&a, &strict)?;
            let b = g.bmm(&inverse, &a, false)?;
            inverse = g.sub(&inverse, &b)?;
        }
        return Ok(inverse);
    }
    let half = n / 2;
    let top_left = g.slice(lower, 1, 0, half)?;
    let top_left = g.slice(&top_left, 2, 0, half)?;
    let bottom_right = g.slice(lower, 1, half, n)?;
    let bottom_right = g.slice(&bottom_right, 2, half, n)?;
    let diagonal = g.concat(&[&top_left, &bottom_right], 0)?;
    let diagonal = unit_lower_inverse(g, plan, &diagonal)?;
    let top = g.slice(&diagonal, 0, 0, batch)?;
    let bottom = g.slice(&diagonal, 0, batch, 2 * batch)?;
    let bottom_left = g.slice(lower, 1, half, n)?;
    let bottom_left = g.slice(&bottom_left, 2, 0, half)?;
    let corner = g.bmm(&bottom, &bottom_left, false)?;
    let corner = g.bmm(&corner, &top, false)?;
    let corner = g.unary("neg", &corner)?;
    let zeros = g.constant(Dtype::F32, &[batch, half, half], 0.0)?;
    let upper = g.concat(&[&top, &zeros], -1)?;
    let lower_rows = g.concat(&[&corner, &bottom], -1)?;
    g.concat(&[&upper, &lower_rows], -2)
}

/// [T, heads, ...] -> [heads, chunks, chunk, ...] with padding rows zeroed (`blocks` of `_chunk_core_eager`).
fn blocks(g: &mut Graph, x: &Tensor, valid: &Tensor, chunk: u64) -> Result<Tensor> {
    let tokens = x.shape[0];
    let mut valid_shape = vec![1u64; x.rank()];
    valid_shape[0] = tokens;
    let valid = g.reshape(valid, &valid_shape)?;
    let x = g.mul(x, &valid)?;
    let mut shape = vec![tokens / chunk, chunk];
    shape.extend_from_slice(&x.shape[1..]);
    let x = g.reshape(&x, &shape)?;
    let mut perm = vec![2, 0, 1];
    perm.extend(3..x.rank());
    g.permute(&x, &perm)
}

/// The GDN prefill core for one sequence's chunk: conv over [history; tokens] with SiLU, the conv window and the
/// chunked delta rule's final state written back in place; returns the core output [T, HV, V] BF16.
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_core(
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
    plan: &PrefillPlan,
) -> Result<Tensor> {
    let (h, hv, d, taps) = (shape.key_heads, shape.value_heads, shape.head_dim, shape.conv_taps);
    let w = shape.conv_width();
    let tokens = mixed_qkv.shape[0];
    let chunk = chunk_len(tokens);
    let chunks = tokens / chunk;

    // Conv: rows = [history (zero without state); tokens]; out[t] = sum_tap w[tap] rows[t + tap]; SiLU, to BF16.
    let index = g.cast(pool_index, Dtype::I64)?;
    let history = g.index_select(&pools.conv, 0, &index)?;
    let history = g.reshape(&history, &[taps - 1, w])?;
    let history = g.mul(&history, &plan.has_state)?;
    let rows = g.concat(&[&history, mixed_qkv], 0)?;
    let weights = g.cast(conv_weights, Dtype::F32)?;
    let mut conv: Option<Tensor> = None;
    for tap in 0..taps {
        let window = g.slice(&rows, 0, tap, tap + tokens)?;
        let window = g.cast(&window, Dtype::F32)?;
        let weight = g.slice(&weights, 1, tap, tap + 1)?;
        let weight = g.permute(&weight, &[1, 0])?; // [1, W]
        let term = g.mul(&window, &weight)?;
        conv = Some(match conv {
            None => term,
            Some(sum) => g.add(&sum, &term)?,
        });
    }
    let mixed = g.unary("silu", &conv.unwrap())?;
    let mixed = g.cast(&mixed, Dtype::Bf16)?;
    let window = g.index_select(&rows, 0, &plan.conv_tail)?;
    let window = g.reshape(&window, &[1, taps - 1, w])?;
    pools.conv = g.index_copy_(&pools.conv, 0, &index, &window)?;

    // Gating over every token: g = -exp(A_log) * softplus(a + dt_bias) (threshold 20); beta = sigmoid(b) in BF16.
    let af = g.cast(a, Dtype::F32)?;
    let dt = g.cast(dt_bias, Dtype::F32)?;
    let dt = g.reshape(&dt, &[1, hv])?;
    let x = g.add(&af, &dt)?;
    let exp_x = g.unary("exp", &x)?;
    let soft = g.unary("log1p", &exp_x)?;
    let threshold = g.constant(Dtype::F32, &[1, 1], 20.0)?;
    let above = g.compare("greater", &x, &threshold)?;
    let softplus = g.where_(&above, &x, &soft)?;
    let a_log = g.reshape(a_log, &[1, hv])?;
    let rate = g.unary("exp", &a_log)?;
    let rate = g.unary("neg", &rate)?;
    let gate = g.mul(&rate, &softplus)?; // [T, HV]
    let bf = g.cast(b, Dtype::F32)?;
    let beta = g.unary("sigmoid", &bf)?;
    let beta = g.cast(&beta, Dtype::Bf16)?;
    let beta = g.cast(&beta, Dtype::F32)?;

    // q/k L2-normalized, chunked and repeated over the value heads; q scaled.
    let valid = plan.valid(g, tokens)?;
    let mixed = g.cast(&mixed, Dtype::F32)?;
    let l2 = |g: &mut Graph, x: &Tensor| -> Result<Tensor> {
        let square = g.mul(x, x)?;
        let total = g.sum(&square, &[-1], true)?;
        let eps = g.constant(Dtype::F32, &[1, 1, 1], 1e-6)?;
        let total = g.add(&total, &eps)?;
        let inv = g.unary("rsqrt", &total)?;
        g.mul(x, &inv)
    };
    let repeat_heads = |g: &mut Graph, x: &Tensor| -> Result<Tensor> {
        // [H, chunks, C, d] -> [HV, chunks, C, d], each key head repeated hv / h times in a row.
        let x = g.reshape(x, &[h, 1, chunks, chunk, d])?;
        let x = g.expand(&x, &[h, hv / h, chunks, chunk, d])?;
        g.reshape(&x, &[hv, chunks, chunk, d])
    };
    let q = g.slice(&mixed, -1, 0, h * d)?;
    let q = g.reshape(&q, &[tokens, h, d])?;
    let q = l2(g, &q)?;
    let q = blocks(g, &q, &valid, chunk)?;
    let q = repeat_heads(g, &q)?;
    let qc = g.scale(&q, (d as f32).powf(-0.5))?;
    let k = g.slice(&mixed, -1, h * d, 2 * h * d)?;
    let k = g.reshape(&k, &[tokens, h, d])?;
    let k = l2(g, &k)?;
    let k = blocks(g, &k, &valid, chunk)?;
    let kc = repeat_heads(g, &k)?;
    let v = g.slice(&mixed, -1, 2 * h * d, 2 * h * d + hv * d)?;
    let v = g.reshape(&v, &[tokens, hv, d])?;
    let vc = blocks(g, &v, &valid, chunk)?; // [HV, chunks, C, d]
    let gc = blocks(g, &gate, &valid, chunk)?; // [HV, chunks, C]
    let gc = g.cumsum(&gc, -1)?;
    let bc = blocks(g, &beta, &valid, chunk)?;

    // decay[i, j] = exp(gc_i - gc_j) on and below the diagonal, 0 above.
    let (incl, strict, eye) = triangle(g, plan, chunk)?;
    let gi = g.reshape(&gc, &[hv, chunks, chunk, 1])?;
    let gj = g.reshape(&gc, &[hv, chunks, 1, chunk])?;
    let gap = g.sub(&gi, &gj)?;
    let above = g.unary("not", &incl)?;
    let above = g.reshape(&above, &[1, 1, chunk, chunk])?;
    let gap = g.masked_fill(&gap, &above, f32::NEG_INFINITY)?;
    let decay = g.unary("exp", &gap)?;
    let strict = g.cast(&strict, Dtype::F32)?;
    let strict = g.reshape(&strict, &[1, 1, chunk, chunk])?;
    let strict_decay = g.mul(&decay, &strict)?;
    let b4 = g.reshape(&bc, &[hv, chunks, chunk, 1])?;
    let kb = g.mul(&kc, &b4)?;
    let kk = g.bmm(&kb, &kc, true)?;
    let kk = g.mul(&kk, &strict_decay)?;
    let eye = g.cast(&eye, Dtype::F32)?;
    let eye = g.reshape(&eye, &[1, 1, chunk, chunk])?;
    let lower = g.add(&kk, &eye)?;
    let lower = g.reshape(&lower, &[hv * chunks, chunk, chunk])?;
    let inverse = unit_lower_inverse(g, plan, &lower)?;
    let inverse = g.reshape(&inverse, &[hv, chunks, chunk, chunk])?;
    let vb = g.mul(&vc, &b4)?;
    let u = g.bmm(&inverse, &vb, false)?;
    let eg = g.unary("exp", &gc)?;
    let eg4 = g.reshape(&eg, &[hv, chunks, chunk, 1])?;
    let kbe = g.mul(&kb, &eg4)?;
    let wmat = g.bmm(&inverse, &kbe, false)?;
    let local = g.bmm(&qc, &kc, true)?;
    let local = g.mul(&local, &decay)?;
    let q_decayed = g.mul(&qc, &eg4)?;
    let last = g.slice(&gc, -1, chunk - 1, chunk)?; // [HV, chunks, 1]
    let tail = g.sub(&last, &gc)?;
    let tail = g.unary("exp", &tail)?;
    let tail = g.reshape(&tail, &[hv, chunks, chunk, 1])?;
    let k_decayed = g.mul(&kc, &tail)?;
    let k_decayed = g.permute(&k_decayed, &[0, 1, 3, 2])?; // [HV, chunks, d, C]
    let chunk_decay = g.unary("exp", &last)?;
    let chunk_decay = g.reshape(&chunk_decay, &[hv, chunks, 1, 1])?;

    // The sequence's state [HV, K, V] F32 through the chunks.
    let state = g.index_select(&pools.ssm, 0, &index)?; // [1, HV, V, K]
    let state = g.cast(&state, Dtype::F32)?;
    // A new request's slot is not cleared on HPU (`MambaPool.clear_slots`): its state starts from zero here.
    let has_state = g.cast(&plan.has_state, Dtype::F32)?;
    let has_state = g.reshape(&has_state, &[1, 1, 1, 1])?;
    let state = g.mul(&state, &has_state)?;
    let state = g.reshape(&state, &[hv, d, d])?;
    let mut state = g.permute(&state, &[0, 2, 1])?;
    let mut outputs = Vec::with_capacity(chunks as usize);
    let pick = |g: &mut Graph, x: &Tensor, c: u64| -> Result<Tensor> {
        let part = g.slice(x, 1, c, c + 1)?;
        let mut shape = x.shape.clone();
        shape.remove(1);
        g.reshape(&part, &shape)
    };
    for c in 0..chunks {
        let w_c = pick(g, &wmat, c)?;
        let ws = g.bmm(&w_c, &state, false)?;
        let u_c = pick(g, &u, c)?;
        let v_new = g.sub(&u_c, &ws)?;
        let qd = pick(g, &q_decayed, c)?;
        let qs = g.bmm(&qd, &state, false)?;
        let local_c = pick(g, &local, c)?;
        let lv = g.bmm(&local_c, &v_new, false)?;
        outputs.push(g.add(&qs, &lv)?);
        let decay_c = pick(g, &chunk_decay, c)?;
        let kept = g.mul(&state, &decay_c)?;
        let kd = pick(g, &k_decayed, c)?;
        let added = g.bmm(&kd, &v_new, false)?;
        state = g.add(&kept, &added)?;
    }
    let refs: Vec<&Tensor> = outputs.iter().collect();
    let out = g.concat(&refs, 1)?; // [HV, T, V]
    let out = g.permute(&out, &[1, 0, 2])?; // [T, HV, V]
    let out = g.cast(&out, Dtype::Bf16)?;

    let state = g.permute(&state, &[0, 2, 1])?; // [HV, V, K]
    let state = g.cast(&state, Dtype::Bf16)?;
    let state = g.reshape(&state, &[1, hv, d, d])?;
    pools.ssm = g.index_copy_(&pools.ssm, 0, &index, &state)?;
    Ok(out)
}

/// A GDN decoder layer over one sequence's chunk.
pub fn gdn_prefill_layer(
    g: &mut Graph,
    shape: QwenShape,
    prefix: &str,
    hidden: &Tensor,
    residual: &Tensor,
    pools: &mut GdnPools,
    pool_index: &Tensor,
    plan: &PrefillPlan,
) -> Result<(Tensor, Tensor)> {
    let gdn = shape.gdn;
    let (h, hv, d, taps) = (gdn.key_heads, gdn.value_heads, gdn.head_dim, gdn.conv_taps);
    let tokens = hidden.shape[0];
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
    let conv_weights = g.input(&format!("{attn}.conv1d.weight"), Dtype::Bf16, &[gdn.conv_width(), taps])?;
    let a_log = g.input(&format!("{attn}.A_log"), Dtype::F32, &[hv])?;
    let dt_bias = g.input(&format!("{attn}.dt_bias"), Dtype::Bf16, &[hv])?;
    let core = gdn_prefill_core(g, gdn, &mixed_qkv, &a, &b, &conv_weights, &a_log, &dt_bias, pools, pool_index, plan)?;
    let norm_w = g.input(&format!("{attn}.norm.weight"), Dtype::Bf16, &[d])?;
    let core = g.reshape(&core, &[tokens, hv * d])?;
    let (rows, scale) = gated_norm_quant(g, &core, &z, &norm_w, shape.eps)?;
    let (out_w, out_s) = fp8_weights(g, &format!("{attn}.out_proj"), shape.hidden, value_dim)?;
    let attn_out = fp8_gemm(g, &rows, &scale, &out_w, &out_s)?;
    let post_norm = norm_plus_one(g, &format!("{prefix}.post_attention_layernorm"), shape.hidden)?;
    let (rows, scale, residual) = add_norm_quant(g, &attn_out, &residual, &post_norm, shape.eps)?;
    let out = mlp_quantized(g, &rows, &scale, &format!("{prefix}.mlp"), shape.hidden, shape.intermediate)?;
    Ok((out, residual))
}

/// The chunk's attention: causal over its own keys, unmasked over the cached prefix, merged.
fn prefill_attention(
    g: &mut Graph,
    shape: AttentionShape,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    k_cache: &KvBuffer,
    v_cache: &KvBuffer,
    plan: &PrefillPlan,
    scaling: f32,
) -> Result<Tensor> {
    let (heads, kv_heads, d) = (shape.heads, shape.kv_heads, shape.head_dim);
    let group = heads / kv_heads;
    let tokens = q.shape[0];
    // The chunk: q [1, H, T, D] against its keys repeated per head; padding queries keep key 0 (no empty row).
    let qh = g.permute(q, &[1, 0, 2])?;
    let qh = g.reshape(&qh, &[1, heads, tokens, d])?;
    let repeat = |g: &mut Graph, x: &Tensor| -> Result<Tensor> {
        let x = g.permute(x, &[1, 0, 2])?; // [KVH, T, D]
        let x = g.reshape(&x, &[kv_heads, 1, tokens, d])?;
        let x = g.expand(&x, &[kv_heads, group, tokens, d])?;
        g.reshape(&x, &[1, heads, tokens, d])
    };
    let keys = repeat(g, k)?;
    let values = repeat(g, v)?;
    let (causal, _, _) = triangle(g, plan, tokens)?;
    let cols = plan.arange(g, tokens)?;
    let cols = g.reshape(&cols, &[1, tokens])?;
    let seq_len = g.reshape(&plan.seq_len, &[1, 1])?;
    let inside = g.compare("less", &cols, &seq_len)?;
    let mask = g.and(&causal, &inside)?;
    let zero = g.constant(Dtype::I32, &[1, 1], 0.0)?;
    let first = g.compare("equal", &cols, &zero)?;
    let mask = g.unary("not", &mask)?;
    let not_first = g.unary("not", &first)?;
    let mask = g.and(&mask, &not_first)?;
    let mask = g.unary("not", &mask)?; // causal & inside, or key 0
    let mask = g.reshape(&mask, &[1, 1, tokens, tokens])?;
    let (out, row_max, inv_sum) = g.sdpa_stats(&qh, &keys, &values, &mask, scaling)?;
    let Some(prefix_index) = &plan.prefix_index else {
        let out = g.permute(&out, &[0, 2, 1, 3])?;
        return g.reshape(&out, &[tokens, heads * d]);
    };

    // The prefix in blocks of PREFIX_BLOCK keys, grouped heads folded into the query rows (the cache read once a KV
    // head): a fused-attention call over a whole long prefix materializes its scores (12.9 GB at 2048 x 128K).
    let length = prefix_index.shape[0];
    let folded = g.reshape(&qh, &[1, kv_heads, group * tokens, d])?;
    let stat = [1, heads, tokens, 1];
    let prefix_len = g.reshape(&plan.prefix_len, &[1, 1])?;
    // (output, row max, inverse row sum, valid): the chunk's own pass always counts.
    let mut passes = vec![(out, g.reshape(&row_max, &stat)?, g.reshape(&inv_sum, &stat)?, None)];
    let mut block_start = 0;
    while block_start < length {
        let block_end = (block_start + PREFIX_BLOCK).min(length);
        let block = block_end - block_start;
        let rows = g.slice(prefix_index, 0, block_start, block_end)?;
        let gather = |g: &mut Graph, cache: &KvBuffer| -> Result<Tensor> {
            let x = cache.read(g, &rows, q.dtype)?;
            let x = g.permute(&x, &[1, 0, 2])?;
            g.reshape(&x, &[1, kv_heads, block, d])
        };
        let pk = gather(g, k_cache)?;
        let pv = gather(g, v_cache)?;
        let key = g.slice(&plan.key_positions, 0, block_start, block_end)?;
        let key = g.reshape(&key, &[1, block])?;
        // Keys of the request's prefix; a block's first key stays visible so no row is empty (a block past the
        // prefix is dropped by `valid`).
        let inside = g.compare("less", &key, &prefix_len)?;
        let first = g.constant(Dtype::I32, &[1, 1], block_start as f32)?;
        let first = g.compare("equal", &key, &first)?;
        let outside = g.unary("not", &inside)?;
        let not_first = g.unary("not", &first)?;
        let hidden_keys = g.and(&outside, &not_first)?;
        let mask = g.unary("not", &hidden_keys)?;
        let mask = g.reshape(&mask, &[1, 1, 1, block])?;
        let (p_out, p_max, p_inv) = g.sdpa_stats(&folded, &pk, &pv, &mask, scaling)?;
        let start_c = g.constant(Dtype::I32, &[1], block_start as f32)?;
        let valid = g.compare("greater", &plan.prefix_len, &start_c)?;
        let valid = g.reshape(&valid, &[1, 1, 1, 1])?;
        passes.push((g.reshape(&p_out, &[1, heads, tokens, d])?, g.reshape(&p_max, &stat)?, g.reshape(&p_inv, &stat)?, Some(valid)));
        block_start = block_end;
    }

    // Merge by the row statistics: weight exp(max - top) / inverse sum, zero for a dropped block.
    let own_max = passes[0].1.clone();
    let maxima: Vec<Tensor> = passes
        .iter()
        .map(|(_, m, _, valid)| match valid {
            Some(valid) => g.where_(valid, m, &own_max),
            None => Ok(m.clone()),
        })
        .collect::<Result<_>>()?;
    let mut top = maxima[0].clone();
    for m in &maxima[1..] {
        top = g.maximum(&top, m)?;
    }
    let zero_f = g.constant(Dtype::F32, &[1, 1, 1, 1], 0.0)?;
    let mut num: Option<Tensor> = None;
    let mut den: Option<Tensor> = None;
    for ((o, _, inv, valid), m) in passes.iter().zip(&maxima) {
        let gap = g.sub(m, &top)?;
        let weight = g.unary("exp", &gap)?;
        let weight = g.div(&weight, inv)?;
        let weight = match valid {
            Some(valid) => g.where_(valid, &weight, &zero_f)?,
            None => weight,
        };
        let o = g.cast(o, Dtype::F32)?;
        let term = g.mul(&o, &weight)?;
        num = Some(match num {
            None => term,
            Some(acc) => g.add(&acc, &term)?,
        });
        den = Some(match den {
            None => weight,
            Some(acc) => g.add(&acc, &weight)?,
        });
    }
    let merged = g.div(&num.unwrap(), &den.unwrap())?;
    let merged = g.cast(&merged, q.dtype)?;
    let merged = g.permute(&merged, &[0, 2, 1, 3])?;
    g.reshape(&merged, &[tokens, heads * d])
}

/// A full-attention decoder layer over one sequence's chunk (BF16 or FP8 KV cache).
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_layer(
    g: &mut Graph,
    shape: QwenShape,
    attention: AttentionShape,
    prefix: &str,
    k_cache: &KvBuffer,
    v_cache: &KvBuffer,
    hidden: &Tensor,
    residual: &Tensor,
    plan: &PrefillPlan,
) -> Result<(Tensor, Tensor)> {
    let (heads, kv_heads, d) = (attention.heads, attention.kv_heads, attention.head_dim);
    let tokens = hidden.shape[0];
    let input_norm = norm_plus_one(g, &format!("{prefix}.input_layernorm"), shape.hidden)?;
    let (rows, scale, residual) = add_norm_quant(g, hidden, residual, &input_norm, shape.eps)?;
    let (q_size, kv_size) = (heads * d, kv_heads * d);
    let (qkv_w, qkv_s) = fp8_weights(g, &format!("{prefix}.qkv_proj"), 2 * q_size + 2 * kv_size, shape.hidden)?;
    let qkv = fp8_gemm(g, &rows, &scale, &qkv_w, &qkv_s)?;
    let q_gate = g.slice(&qkv, -1, 0, 2 * q_size)?;
    let q_gate = g.reshape(&q_gate, &[tokens, heads, 2 * d])?;
    let q = g.slice(&q_gate, -1, 0, d)?;
    let gate = g.slice(&q_gate, -1, d, 2 * d)?;
    let k = g.slice(&qkv, -1, 2 * q_size, 2 * q_size + kv_size)?;
    let v = g.slice(&qkv, -1, 2 * q_size + kv_size, 2 * q_size + 2 * kv_size)?;
    let q_norm = g.input(&format!("{prefix}.q_norm.weight"), Dtype::Bf16, &[d])?;
    let k_norm = g.input(&format!("{prefix}.k_norm.weight"), Dtype::Bf16, &[d])?;
    let q = gemma_norm(g, &q, &q_norm, shape.eps)?;
    let k = g.reshape(&k, &[tokens, kv_heads, d])?;
    let k = gemma_norm(g, &k, &k_norm, shape.eps)?;
    let (cos, sin) = (plan.rope_cos.clone(), plan.rope_sin.clone());
    let q = rotate(g, &q, &cos, &sin, attention.rotary_dim)?;
    let k = rotate(g, &k, &cos, &sin, attention.rotary_dim)?;
    let v = g.reshape(&v, &[tokens, kv_heads, d])?;
    let k_cache = k_cache.write(g, &plan.out_cache_loc, &k)?;
    let v_cache = v_cache.write(g, &plan.out_cache_loc, &v)?;
    // The chunk attends to its own K/V in BF16 and to the prefix as stored, as paged_backend's extend does.
    let attended = prefill_attention(g, attention, &q, &k, &v, &k_cache, &v_cache, plan, (d as f32).powf(-0.5))?;
    let gate = g.reshape(&gate, &[tokens, heads * d])?;
    let gate = g.unary("sigmoid", &gate)?;
    let attended = g.mul(&attended, &gate)?;
    let (o_w, o_s) = fp8_weights(g, &format!("{prefix}.o_proj"), shape.hidden, q_size)?;
    let attn_out = fp8_linear(g, &attended, &o_w, &o_s)?;
    let post_norm = norm_plus_one(g, &format!("{prefix}.post_attention_layernorm"), shape.hidden)?;
    let (rows, scale, residual) = add_norm_quant(g, &attn_out, &residual, &post_norm, shape.eps)?;
    let out = mlp_quantized(g, &rows, &scale, &format!("{prefix}.mlp"), shape.hidden, shape.intermediate)?;
    Ok((out, residual))
}

/// Any GDN layer over one sequence's chunk of `tokens` rows; its pool layer is `pool_offset` [1] I32, bound per launch.
pub fn prefill_gdn_graph(g: &mut Graph, config: &QwenConfig, layout: &DecodeLayout, tokens: u64) -> Result<()> {
    assert!(tokens % CHUNK == 0, "prefill token buckets are multiples of {CHUNK}");
    let shape = config.shape;
    let io = LayerIo::inputs(g, tokens, shape.hidden)?;
    let plan = PrefillPlan::inputs(g, config, tokens, 0)?;
    let pool_offset = g.input("pool_offset", Dtype::I32, &[1])?;
    let mut pools = GdnPools::inputs(g, shape.gdn, config.gdn_layers(), layout.slots)?;
    let pool_index = g.add(&plan.cache_index, &pool_offset)?;
    let (hidden, residual) =
        gdn_prefill_layer(g, shape, LAYER, &io.hidden_in, &io.residual_in, &mut pools, &pool_index, &plan)?;
    LayerIo::outputs(g, &hidden, &residual)
}

/// Any full-attention layer over one sequence's chunk of `tokens` rows after a cached prefix of up to `prefix`
/// tokens; its KV buffers (`k_cache`/`v_cache`) are bound per launch.
pub fn prefill_attention_graph(
    g: &mut Graph,
    config: &QwenConfig,
    layout: &DecodeLayout,
    tokens: u64,
    prefix: u64,
) -> Result<()> {
    assert!(tokens % CHUNK == 0, "prefill token buckets are multiples of {CHUNK}");
    let shape = config.shape;
    let attention = config.attention;
    let io = LayerIo::inputs(g, tokens, shape.hidden)?;
    let plan = PrefillPlan::inputs(g, config, tokens, prefix)?;
    let k_cache = KvBuffer::input(g, "k_cache", layout, attention)?;
    let v_cache = KvBuffer::input(g, "v_cache", layout, attention)?;
    let (hidden, residual) = attention_prefill_layer(
        g, shape, attention, LAYER, &k_cache, &v_cache, &io.hidden_in, &io.residual_in, &plan,
    )?;
    LayerIo::outputs(g, &hidden, &residual)
}
