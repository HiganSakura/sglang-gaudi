//! Qwen4-35B-A3B decode on Gaudi2, compiled ahead of time with no card: one token a request for a batch of `B`
//! requests, op for op what the replayed decode step computes (`Qwen4ExpModel._replay_decode`: the layers'
//! `hpu_decode_step`, the `hc_*`, GDN, route and in-place expert TPC kernels of csrc/hpu/flashinfer_gaudi, the QSA
//! selection kernels). A step is two programs: the head (embedding, the step's QSA plan, layer 0), launched while
//! the host gathers the n-gram rows, and the rest (layers 1.., the final mix).
//!
//! The GDN conv and state pools are written in place by their kernels with no output aliasing them (the kernels'
//! contract): they are persistent inputs, and within a launch only the kernel of that layer touches its rows.

use super::ops::{Dtype, Graph, Tensor};
use super::qwen::{DecodeLayout, KvBuffer, gemma_norm, mrope_cos_sin, rotate};
use super::qwen4::{IOTA, LAYER, Qwen4Config, Qwen4Layout, hc_combine, linear, linear_weight, quantize_rows, HcResidual};
use crate::synapse::Result;

#[repr(C)]
#[derive(Clone, Copy)]
struct HcNormParams {
    epsilon: f32,
    inverse_hidden: f32,
    inverse_streams: f32,
    hidden: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcMixParams {
    inverse_streams: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatedNormParams {
    epsilon: f32,
    z_offset: i32,
    silu_gate: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RouteParams {
    top_k: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SelectParams {
    block_topk: i32,
}

/// The in-place expert GEMVs' K splits (`moe_fp8_inplace.INPLACE_SPLITS`).
const SPLITS: u64 = 3;

fn norm_params(config: &Qwen4Config) -> HcNormParams {
    HcNormParams {
        epsilon: config.eps,
        inverse_hidden: 1.0 / config.hidden as f32,
        inverse_streams: 1.0 / config.hc_count as f32,
        hidden: config.hidden as i32,
    }
}

/// What a decode mix hands its combine: the streams, their norm, the inject logits and the whole projection
/// (`GatedResidual._mix_normed`).
#[derive(Clone)]
pub struct DecodeResidual {
    pub streams: Tensor,
    pub projected: Tensor,
    pub inject: Tensor,
}

/// `GatedResidual._mix_normed`: the down/inject GEMM, SiLU(down / hc), the up GEMM, `hc_mix`.
fn mix_normed(g: &mut Graph, config: &Qwen4Config, prefix: &str, streams: &Tensor, normed: &Tensor) -> Result<(Tensor, DecodeResidual)> {
    let (hc, h, lowrank) = (config.hc_count, config.hidden, config.hc_lowrank);
    let rows = streams.shape[0];
    let weight = g.input(&format!("{prefix}._down_inject_weight"), Dtype::Bf16, &[lowrank + hc, hc * h])?;
    let projected = linear(g, normed, &weight)?;
    let down = g.slice(&projected, -1, 0, lowrank)?;
    let inject = g.slice(&projected, -1, lowrank, lowrank + hc)?;
    let down = g.scale(&down, 1.0 / hc as f32)?;
    let act = g.unary("silu", &down)?;
    let up_w = linear_weight(g, &format!("{prefix}.input_mix_weight_up"), hc * h, lowrank)?;
    let up = linear(g, &act, &up_w)?;
    let params = HcMixParams { inverse_streams: 1.0 / hc as f32 };
    let mixed = g.node("flashinfer_gaudi_hc_mix_bf16_gaudi2", &[Some(&up), Some(normed)], &[(Dtype::Bf16, &[rows, h])], Some(&params))?.remove(0);
    Ok((mixed, DecodeResidual { streams: streams.clone(), projected, inject }))
}

/// `GatedResidual.mix` on the decode kernels: `hc_norm`, then `mix_normed`.
pub fn decode_mix(g: &mut Graph, config: &Qwen4Config, prefix: &str, streams: &Tensor) -> Result<(Tensor, DecodeResidual)> {
    let weight = g.input(&format!("{prefix}.hc_norm.weight"), Dtype::Bf16, &[config.wide()])?;
    let params = norm_params(config);
    let normed = g.node("flashinfer_gaudi_hc_norm_bf16_gaudi2", &[Some(streams), Some(&weight)], &[(Dtype::Bf16, &streams.shape)], Some(&params))?.remove(0);
    mix_normed(g, config, prefix, streams, &normed)
}

/// The decode MoE block: the router's top-k (`moe_route_topk`), the routed experts read in place by id (the gate/up
/// and down GEMVs around `moe_fp8_act`, `moe_fp8_inplace._inplace_decode`) and the gated shared expert.
pub fn decode_moe(g: &mut Graph, config: &Qwen4Config, prefix: &str, x: &Tensor) -> Result<Tensor> {
    let (h, e, i, si, k) = (config.hidden, config.experts, config.moe_intermediate, config.shared_intermediate, config.top_k);
    let rows = x.shape[0];
    let shared = format!("{prefix}.shared_expert");
    let gate_up_w = linear_weight(g, &format!("{shared}.gate_up_proj"), 2 * si, h)?;
    let gate_up = linear(g, x, &gate_up_w)?;
    let gate = g.slice(&gate_up, -1, 0, si)?;
    let up = g.slice(&gate_up, -1, si, 2 * si)?;
    let gate = g.unary("silu", &gate)?;
    let act = g.mul(&gate, &up)?;
    let down_w = linear_weight(g, &format!("{shared}.down_proj"), h, si)?;
    let shared_out = linear(g, &act, &down_w)?;
    let shared_gate_w = linear_weight(g, &format!("{prefix}.shared_expert_gate"), 1, h)?;
    let shared_gate = linear(g, x, &shared_gate_w)?;
    let shared_gate = g.unary("sigmoid", &shared_gate)?;
    let shared_out = g.mul(&shared_out, &shared_gate)?;

    let router_w = linear_weight(g, &format!("{prefix}.gate"), e, h)?;
    let logits = linear(g, x, &router_w)?;
    let params = RouteParams { top_k: k as i32 };
    let mut routed = g.node("flashinfer_gaudi_moe_route_topk_bf16_gaudi2", &[Some(&logits)], &[(Dtype::F32, &[rows, k]), (Dtype::I32, &[rows, k])], Some(&params))?;
    let ids = routed.pop().unwrap();
    let weights = routed.pop().unwrap();
    let routes = rows * k;
    let ids = g.reshape(&ids, &[routes])?;
    let weights = g.reshape(&weights, &[routes])?;
    let experts = format!("{prefix}.experts");
    let lanes = h / 1024;
    let w13e = g.input(&format!("{experts}.w13_weight"), Dtype::Fp8, &[e, h, 2 * i])?;
    let s13k = g.input(&format!("{experts}.w13_weight_scale_k"), Dtype::F32, &[e, 2 * i])?;
    let w2b = g.input(&format!("{experts}.w2_weight"), Dtype::Fp8, &[e * lanes, i, 1024])?;
    let s2 = g.input(&format!("{experts}.w2_weight_scale"), Dtype::F32, &[e, h])?;
    let (xq, xs) = quantize_rows(g, x)?;
    let xs = g.reshape(&xs, &[rows])?;
    let hgate = g.node::<u8>("flashinfer_gaudi_moe_fp8_gemv_emajor_gaudi2", &[Some(&xq), Some(&xs), Some(&w13e), Some(&s13k), Some(&ids)], &[(Dtype::F32, &[SPLITS, routes, 2 * i])], None)?.remove(0);
    let mut act = g.node::<u8>("flashinfer_gaudi_moe_fp8_act_gaudi2", &[Some(&hgate), Some(&weights)], &[(Dtype::Fp8, &[routes, i]), (Dtype::F32, &[routes])], None)?;
    let a_scale = act.pop().unwrap();
    let aq = act.pop().unwrap();
    let out = g.node::<u8>("flashinfer_gaudi_moe_fp8_gemv_emajor_gaudi2", &[Some(&aq), Some(&a_scale), Some(&w2b), Some(&s2), Some(&ids)], &[(Dtype::F32, &[SPLITS, routes, h])], None)?.remove(0);
    let out = g.reshape(&out, &[SPLITS, rows, k, h])?;
    let out = g.sum(&out, &[0, 2], false)?;
    let out = g.cast(&out, Dtype::Bf16)?;
    g.add(&out, &shared_out)
}

/// From a block's output to the layer's streams: `hc_combine_norm` (the attention combine fused with the MLP mix's
/// norm), the MLP mix, the MoE block, the MLP combine.
pub fn decode_mlp_half(g: &mut Graph, config: &Qwen4Config, block: &Tensor, attn: &DecodeResidual) -> Result<Tensor> {
    let mlp = format!("{LAYER}.mlp_hyper_connection");
    let weight = g.input(&format!("{mlp}.hc_norm.weight"), Dtype::Bf16, &[config.wide()])?;
    let params = norm_params(config);
    let shape = attn.streams.shape.clone();
    let mut out = g.node(
        "flashinfer_gaudi_hc_combine_norm_bf16_gaudi2",
        &[Some(&attn.streams), Some(block), Some(&attn.projected), Some(&weight)],
        &[(Dtype::Bf16, &shape), (Dtype::Bf16, &shape)],
        Some(&params),
    )?;
    let normed = out.pop().unwrap();
    let hyper = out.pop().unwrap();
    let (mixed, residual) = mix_normed(g, config, &mlp, &hyper, &normed)?;
    let moe = decode_moe(g, config, &format!("{LAYER}.mlp"), &mixed)?;
    hc_combine(g, config, &moe, &HcResidual { streams: residual.streams, inject: Some(residual.inject) })
}

/// The step's inputs every GDN layer reads.
pub struct DecodePlan {
    /// [B] I32 each request's GDN slot.
    pub cache_indices: Tensor,
}

/// The decode GDN pools: [layers, slots, 3, W] BF16 conv windows and [layers, slots, HV, V, K] states.
pub struct DecodePools {
    pub conv: Tensor,
    pub ssm: Tensor,
}

impl DecodePools {
    pub fn inputs(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout) -> Result<Self> {
        let shape = config.gdn;
        let (layers, d) = (config.gdn_layers(), shape.head_dim);
        Ok(Self {
            conv: g.input("conv_pool", Dtype::Bf16, &[layers, layout.slots, shape.conv_taps - 1, shape.conv_width()])?,
            ssm: g.input("ssm_pool", layout.ssm_dtype, &[layers, layout.slots, shape.value_heads, d, d])?,
        })
    }
}

/// A GDN layer's decode (`Qwen4ExpLinearDecoderLayer.hpu_decode_step`) on streams [B, hc * H].
pub fn gdn_decode_layer(g: &mut Graph, config: &Qwen4Config, streams: &Tensor, pools: &DecodePools, pool_offset: &Tensor, plan: &DecodePlan) -> Result<Tensor> {
    let shape = config.gdn;
    let (h, hv, d, taps) = (shape.key_heads, shape.value_heads, shape.head_dim, shape.conv_taps);
    let w = shape.conv_width();
    let rows = streams.shape[0];
    let (hidden, attn_residual) = decode_mix(g, config, &format!("{LAYER}.attn_hyper_connection"), streams)?;
    let attn = format!("{LAYER}.linear_attn");
    let (key_dim, value_dim) = (h * d, hv * d);
    let qkvz_w = linear_weight(g, &format!("{attn}.in_proj_qkvz"), 2 * key_dim + 2 * value_dim, config.hidden)?;
    let ba_w = linear_weight(g, &format!("{attn}.in_proj_ba"), 2 * hv, config.hidden)?;
    let qkvz = linear(g, &hidden, &qkvz_w)?;
    let ba = linear(g, &hidden, &ba_w)?;
    let taps_w = g.input(&format!("{LAYER}._hpu_conv_taps"), Dtype::Bf16, &[taps, w])?;
    let neg_exp_a = g.input(&format!("{LAYER}._hpu_neg_exp_a"), Dtype::F32, &[hv])?;
    let dt_bias = g.input(&format!("{LAYER}._hpu_dt_bias"), Dtype::F32, &[hv])?;
    let indices = g.add(&plan.cache_indices, pool_offset)?;
    let mut front = g.node::<u8>(
        "flashinfer_gaudi_gdn_conv_gate_bf16_gaudi2",
        &[Some(&qkvz), Some(&pools.conv), Some(&taps_w), Some(&indices), Some(&ba), Some(&neg_exp_a), Some(&dt_bias)],
        &[(Dtype::Bf16, &[rows, w]), (Dtype::F32, &[rows, hv]), (Dtype::Bf16, &[rows, hv])],
        None,
    )?;
    let beta = front.pop().unwrap();
    let decay = front.pop().unwrap();
    let mixed = front.pop().unwrap();
    let core = g.node::<u8>(
        "flashinfer_gaudi_gdn_decode_packed_bf16_f32state_gaudi2",
        &[Some(&pools.ssm), Some(&mixed), Some(&decay), Some(&beta), Some(&indices)],
        &[(Dtype::Bf16, &[rows, hv, d])],
        None,
    )?
    .remove(0);
    let core = g.reshape(&core, &[rows, value_dim])?;
    let norm_w = g.input(&format!("{attn}.norm.weight"), Dtype::Bf16, &[d])?;
    let params = GatedNormParams { epsilon: config.eps, z_offset: w as i32, silu_gate: 0 };
    let normed = g.node("flashinfer_gaudi_gdn_gated_norm_bf16_gaudi2", &[Some(&core), Some(&qkvz), Some(&norm_w)], &[(Dtype::Bf16, &[rows, value_dim])], Some(&params))?.remove(0);
    let out_w = linear_weight(g, &format!("{attn}.out_proj"), config.hidden, value_dim)?;
    let block = linear(g, &normed, &out_w)?;
    decode_mlp_half(g, config, &block, &attn_residual)
}

/// The n-gram block's decode (`Qwen4ExpPLELayer.decode_step`): one token a row, each row its own short-conv state
/// slot `state_slots` [B] I32 in `pool` [slots, C, state_len]; `rows` [B, ple_dim] the host-gathered n-gram rows.
pub fn ple_decode(g: &mut Graph, config: &Qwen4Config, streams: &Tensor, rows_in: &Tensor, state_slots: &Tensor, pool: &Tensor) -> Result<Tensor> {
    let (rows, h, hc) = (streams.shape[0], config.hidden, config.hc_count);
    let channels = hc * h;
    let (taps, dilation) = (config.ple_taps, config.ngram);
    let state_len = (taps - 1) * dilation;
    let prefix = format!("{LAYER}.ple");
    let key_w = linear_weight(g, &format!("{prefix}.key_proj"), channels, config.ple_dim)?;
    let value_w = linear_weight(g, &format!("{prefix}.value_proj"), h, config.ple_dim)?;
    let key = linear(g, rows_in, &key_w)?;
    let value = linear(g, rows_in, &value_w)?;
    let norm = |g: &mut Graph, name: &str, x: &Tensor| -> Result<Tensor> {
        let w = g.input(&format!("{prefix}.{name}.weight"), Dtype::Bf16, &[channels])?;
        super::qwen4::grouped_norm(g, x, &w, h, config.eps)
    };
    let key_n = norm(g, "norm_key", &key)?;
    let query_n = norm(g, "norm_query", streams)?;
    let key_n = g.reshape(&key_n, &[rows, hc, h])?;
    let query_n = g.reshape(&query_n, &[rows, hc, h])?;
    let gate = g.mul(&key_n, &query_n)?;
    let gate = g.cast(&gate, Dtype::F32)?;
    let gate = g.sum(&gate, &[-1], true)?;
    let gate = g.scale(&gate, 1.0 / (h as f32).sqrt())?;
    let gate = g.cast(&gate, Dtype::Bf16)?;
    let magnitude = g.unary("abs", &gate)?;
    let floor = g.constant(Dtype::Bf16, &[1, 1, 1], 1e-6)?;
    let magnitude = g.maximum(&magnitude, &floor)?;
    let magnitude = g.unary("sqrt", &magnitude)?;
    let sign = g.unary("sign", &gate)?;
    let gate = g.mul(&magnitude, &sign)?;
    let gate = g.unary("sigmoid", &gate)?;
    let value = g.reshape(&value, &[rows, 1, h])?;
    let gated = g.mul(&gate, &value)?;
    let gated = g.reshape(&gated, &[rows, channels])?;
    let gated_n = norm(g, "norm_conv", &gated)?;
    // Window [B, C, state_len + 1]: the stored state, then this token; the next state drops the oldest column.
    let slots = g.cast(state_slots, Dtype::I64)?;
    let state = g.index_select(pool, 0, &slots)?;
    let state = g.cast(&state, Dtype::Bf16)?;
    let token = g.reshape(&gated_n, &[rows, channels, 1])?;
    let window = g.concat(&[&state, &token], -1)?;
    let weight = g.input(&format!("{prefix}.conv1d.weight"), Dtype::Bf16, &[channels, taps])?;
    let mut conv: Option<Tensor> = None;
    for tap in 0..taps {
        let column = g.slice(&window, -1, tap * dilation, tap * dilation + 1)?;
        let column = g.reshape(&column, &[rows, channels])?;
        let w = g.slice(&weight, 1, tap, tap + 1)?;
        let w = g.permute(&w, &[1, 0])?;
        let term = g.mul(&column, &w)?;
        let term = g.cast(&term, Dtype::F32)?;
        conv = Some(match conv {
            None => term,
            Some(sum) => g.add(&sum, &term)?,
        });
    }
    let conv = g.cast(&conv.unwrap(), Dtype::Bf16)?;
    let conv = g.unary("silu", &conv)?;
    let next = g.slice(&window, -1, 1, state_len + 1)?;
    let next = g.cast(&next, pool.dtype)?;
    g.index_copy_(pool, 0, &slots, &next)?;
    let out = g.add(&gated, &conv)?;
    g.add(streams, &out)
}

/// The step's QSA plan (`HPUQwenSparseAttnBackend._plan_decode`, one row a request): written by the head launch,
/// read by every QSA layer of the step.
pub struct QsaPlan {
    /// [B, W] I32 each request's position -> cache row, at the table width W.
    pub slot_table: Tensor,
    /// [B, W / page] I32 full-KV page ids (the scoring's page table).
    pub page_table: Tensor,
    /// [B] I32 complete groups, last positions, lengths.
    pub groups: Tensor,
    pub last: Tensor,
    pub lengths: Tensor,
    /// [B] I64 the token's pending-ring slot; the compressed slot of the group it completes (0: none) and that
    /// group's ring slots [B, ratio] (request 0's ring: none).
    pub ring_slots: Tensor,
    pub write_locs: Tensor,
    pub group_ring: Tensor,
    /// [B, 1, rotary_dim / 2] BF16 cos and sin of the step's positions, and [3, B] I64 the positions.
    pub rope_cos: Tensor,
    pub rope_sin: Tensor,
    pub positions: Tensor,
}

/// The plan's buffers as launch inputs (named; the head writes them).
pub fn qsa_plan_inputs(g: &mut Graph, config: &Qwen4Config, batch: u64, width: u64) -> Result<QsaPlan> {
    let half = config.attention.rotary_dim / 2;
    let ratio = config.compress_ratio;
    Ok(QsaPlan {
        slot_table: g.input("slot_table", Dtype::I32, &[batch, width])?,
        page_table: g.input("page_table", Dtype::I32, &[batch, width / PAGE])?,
        groups: g.input("compressed_lengths", Dtype::I32, &[batch])?,
        last: g.input("last_positions", Dtype::I32, &[batch])?,
        lengths: g.input("sequence_lengths", Dtype::I32, &[batch])?,
        ring_slots: g.input("ring_slots", Dtype::I64, &[batch])?,
        write_locs: g.input("write_locs", Dtype::I64, &[batch])?,
        group_ring: g.input("group_ring", Dtype::I64, &[batch, ratio])?,
        rope_cos: g.input("rope_cos", Dtype::Bf16, &[batch, 1, half])?,
        rope_sin: g.input("rope_sin", Dtype::Bf16, &[batch, 1, half])?,
        positions: g.input("positions", Dtype::I64, &[3, batch])?,
    })
}

/// KV page (and the compressed cache's page: `PAGE / ratio` groups).
const PAGE: u64 = 64;

/// A QSA layer's decode (`Qwen4ExpAttentionDecoderLayer.hpu_decode_step`): the mix, q/k/v, the indexer's ring and
/// compressed-key writes, its scores over the request's pages and the selection kernels, the K/V write, attention
/// over the selected cache rows, the output, the MLP half.
#[allow(clippy::too_many_arguments)]
pub fn qsa_decode_layer(
    g: &mut Graph,
    config: &Qwen4Config,
    streams: &Tensor,
    k_cache: &KvBuffer,
    v_cache: &KvBuffer,
    index: &mut super::qwen4::IndexBuffers,
    plan: &QsaPlan,
    out_cache_loc: &Tensor,
    cos_sin_cache: &Tensor,
    mrope_select: &Tensor,
) -> Result<Tensor> {
    let shape = config.attention;
    let (heads, kv_heads, d) = (shape.heads, shape.kv_heads, shape.head_dim);
    let (ih, id, ratio) = (config.index_heads, config.index_dim, config.compress_ratio);
    let rows = streams.shape[0];
    let width = plan.slot_table.shape[1];
    let (hidden, attn_residual) = decode_mix(g, config, &format!("{LAYER}.attn_hyper_connection"), streams)?;
    let (q_size, kv_size) = (heads * d, kv_heads * d);
    let qkv_w = linear_weight(g, &format!("{LAYER}.qkv_proj"), 2 * q_size + 2 * kv_size, config.hidden)?;
    let qkv = linear(g, &hidden, &qkv_w)?;
    let q_gate = g.slice(&qkv, -1, 0, 2 * q_size)?;
    let q_gate = g.reshape(&q_gate, &[rows, heads, 2 * d])?;
    let q = g.slice(&q_gate, -1, 0, d)?;
    let gate = g.slice(&q_gate, -1, d, 2 * d)?;
    let k = g.slice(&qkv, -1, 2 * q_size, 2 * q_size + kv_size)?;
    let k = g.reshape(&k, &[rows, kv_heads, d])?;
    let v = g.slice(&qkv, -1, 2 * q_size + kv_size, 2 * q_size + 2 * kv_size)?;
    let v = g.reshape(&v, &[rows, kv_heads, d])?;
    let q_norm = g.input(&format!("{LAYER}.q_norm.weight"), Dtype::Bf16, &[d])?;
    let k_norm = g.input(&format!("{LAYER}.k_norm.weight"), Dtype::Bf16, &[d])?;
    let q = gemma_norm(g, &q, &q_norm, config.eps)?;
    let k = gemma_norm(g, &k, &k_norm, config.eps)?;
    let q = rotate(g, &q, &plan.rope_cos, &plan.rope_sin, shape.rotary_dim)?;
    let k = rotate(g, &k, &plan.rope_cos, &plan.rope_sin, shape.rotary_dim)?;

    // The indexer (`QSAIndexer.decode_step`).
    let indexer = format!("{LAYER}.indexer");
    let iqk_w = linear_weight(g, &format!("{indexer}.index_qk_proj"), (ih + 1) * id, config.hidden)?;
    let iqk = linear(g, &hidden, &iqk_w)?;
    let index_q = g.slice(&iqk, -1, 0, ih * id)?;
    let index_q = g.reshape(&index_q, &[rows, ih, id])?;
    let iq_norm = g.input(&format!("{indexer}.q_layernorm.weight"), Dtype::Bf16, &[id])?;
    let index_q = gemma_norm(g, &index_q, &iq_norm, config.eps)?;
    let index_q = rotate(g, &index_q, &plan.rope_cos, &plan.rope_sin, shape.rotary_dim)?;
    let token_k = g.slice(&iqk, -1, ih * id, (ih + 1) * id)?;
    let token_k = g.reshape(&token_k, &[rows, 1, id])?;
    let ring_k = g.cast(&token_k, index.key_state.dtype)?;
    index.key_state = g.index_copy_(&index.key_state, 0, &plan.ring_slots, &ring_k)?;
    let ring_pos = g.permute(&plan.positions, &[1, 0])?;
    let ring_pos = g.reinterpret(&ring_pos, Dtype::I32, &[rows, 6])?;
    index.rope_ring = g.index_copy_(&index.rope_ring, 0, &plan.ring_slots, &ring_pos)?;
    // A row completing a group pools its ring (read after the write) into the compressed cache; others pool request
    // 0's ring into the inert slot 0.
    let members = g.reshape(&plan.group_ring, &[rows * ratio])?;
    let grouped = g.index_select(&index.key_state, 0, &members)?;
    let grouped = g.reshape(&grouped, &[rows, ratio, 1, id])?;
    let grouped = g.cast(&grouped, Dtype::F32)?;
    let pooled = g.sum(&grouped, &[1], false)?;
    let pooled = g.scale(&pooled, 1.0 / ratio as f32)?;
    let pooled = g.cast(&pooled, Dtype::Bf16)?;
    let ik_norm = g.input(&format!("{indexer}.k_layernorm.weight"), Dtype::Bf16, &[id])?;
    let pooled = gemma_norm(g, &pooled, &ik_norm, config.eps)?;
    let first = g.slice(&plan.group_ring, 1, 0, 1)?;
    let first = g.reshape(&first, &[rows])?;
    let group_pos = g.index_select(&index.rope_ring, 0, &first)?; // [B, 6] I32: the I64 positions' words
    let group_pos = g.reinterpret(&group_pos, Dtype::I64, &[rows, 3])?;
    let group_pos = g.permute(&group_pos, &[1, 0])?;
    let group_pos = g.reshape(&group_pos, &[3 * rows])?;
    let (gcos, gsin) = mrope_cos_sin(g, shape, cos_sin_cache, mrope_select, &group_pos, rows)?;
    let pooled = rotate(g, &pooled, &gcos, &gsin, shape.rotary_dim)?;
    let pooled = g.cast(&pooled, index.compressed.dtype)?;
    index.compressed = g.index_copy_(&index.compressed, 0, &plan.write_locs, &pooled)?;
    // Scores over every compressed key of the request's pages, then the selection kernels.
    let pages = plan.page_table.shape[1];
    let page_groups = PAGE / ratio;
    let compressed = g.reshape(&index.compressed, &[index.compressed.shape[0] / page_groups, page_groups * id])?;
    let page_ids = g.reshape(&plan.page_table, &[rows * pages])?;
    let keys = g.index_select(&compressed, 0, &page_ids)?;
    let keys = g.reshape(&keys, &[rows, pages * page_groups, id])?;
    let keys = g.cast(&keys, Dtype::F32)?;
    let iq = g.cast(&index_q, Dtype::F32)?;
    let scores = g.bmm(&iq, &keys, true)?; // [B, heads, W / ratio]
    let scores = g.unary("relu", &scores)?;
    let scores = g.sum(&scores, &[1], false)?;
    let block_topk = config.index_budget / ratio;
    let params = SelectParams { block_topk: block_topk as i32 };
    let meta_width = 8 * ((width / ratio).div_ceil(64) + 1);
    let meta = g.node("flashinfer_gaudi_qsa_select_threshold_gaudi2", &[Some(&scores), Some(&plan.groups)], &[(Dtype::I32, &[rows, meta_width])], Some(&params))?.remove(0);
    let slots = g.node(
        "flashinfer_gaudi_qsa_select_emit_gaudi2",
        &[Some(&scores), Some(&plan.groups), Some(&plan.last), Some(&plan.lengths), Some(&meta), Some(&plan.slot_table)],
        &[(Dtype::I32, &[rows, 4 * block_topk + 3])],
        Some(&params),
    )?
    .remove(0);
    let k_cache = k_cache.write(g, out_cache_loc, &k)?;
    let v_cache = v_cache.write(g, out_cache_loc, &v)?;
    let attended = super::qwen4::sparse_attend(g, shape, &q, &k_cache, &v_cache, &slots, (d as f32).powf(-0.5), false)?;
    let gate = g.reshape(&gate, &[rows, heads * d])?;
    let gate = g.unary("sigmoid", &gate)?;
    let attended = g.mul(&attended, &gate)?;
    let o_w = linear_weight(g, &format!("{LAYER}.o_proj"), config.hidden, q_size)?;
    let block = linear(g, &attended, &o_w)?;
    decode_mlp_half(g, config, &block, &attn_residual)
}

fn decode_layout(layout: &Qwen4Layout) -> DecodeLayout {
    DecodeLayout {
        layers_prefix: String::new(),
        embed: String::new(),
        final_norm: String::new(),
        kv_rows: layout.kv_rows,
        kv_dtype: layout.kv_dtype,
        slots: layout.slots,
        spec_slots: 0,
        max_positions: layout.max_positions,
    }
}

/// The head of a step: the embedding widened to the streams, the step's QSA plan (`plan_decode` at width W) and its
/// RoPE, then layer 0 (a GDN layer). Inputs: `input_ids` [B] I64, `positions` [3, B] I64, `seq_lens` [B] I32 (this
/// token included), `req_pool_indices` [B] I64, the request table `req_to_token` [requests, context] I32.
pub fn decode_head_graph(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout, batch: u64, width: u64) -> Result<()> {
    let ratio = config.compress_ratio;
    let iota = g.input("iota", Dtype::I32, &[IOTA])?;
    let ids = g.input("input_ids", Dtype::I64, &[batch])?;
    let table = g.input("embed_tokens.weight", Dtype::Bf16, &[config.vocab, config.hidden])?;
    let embedded = g.index_select(&table, 0, &ids)?;
    let copies: Vec<&Tensor> = std::iter::repeat_n(&embedded, config.hc_count as usize).collect();
    let streams = g.concat(&copies, -1)?;
    let plan = qsa_plan_inputs(g, config, batch, width)?;
    let flat = g.reshape(&plan.positions, &[3 * batch])?;
    let half = config.attention.rotary_dim / 2;
    let select = g.input("mrope_select", Dtype::I64, &[half])?;
    let cache = g.input("cos_sin_cache", Dtype::Bf16, &[layout.max_positions, config.attention.rotary_dim])?;
    let (cos, sin) = mrope_cos_sin(g, config.attention, &cache, &select, &flat, batch)?;
    g.cast_into(&cos, &plan.rope_cos)?;
    g.cast_into(&sin, &plan.rope_sin)?;
    // The plan.
    let seq_lens = g.input("seq_lens", Dtype::I32, &[batch])?;
    let requests = g.input("req_pool_indices", Dtype::I64, &[batch])?;
    let req_to_token = g.input("req_to_token", Dtype::I32, &[layout.request_rows, layout.request_width])?;
    let rows = g.index_select(&req_to_token, 0, &requests)?; // [B, context]
    let slot_table = g.slice(&rows, 1, 0, width)?;
    g.cast_into(&slot_table, &plan.slot_table)?;
    let pages = g.reshape(&slot_table, &[batch, width / PAGE, PAGE])?;
    let pages = g.slice(&pages, 2, 0, 1)?;
    let pages = g.reshape(&pages, &[batch, width / PAGE])?;
    let pages = g.cast(&pages, Dtype::F32)?;
    let pages = g.scale(&pages, 1.0 / PAGE as f32)?;
    let pages = g.unary("floor", &pages)?;
    let zero = g.constant(Dtype::F32, &[1, 1], 0.0)?;
    let pages = g.maximum(&pages, &zero)?;
    let pages = g.cast(&pages, Dtype::I32)?;
    g.cast_into(&pages, &plan.page_table)?;
    let lengths = g.cast(&seq_lens, Dtype::F32)?;
    let groups = g.scale(&lengths, 1.0 / ratio as f32)?;
    let groups = g.unary("floor", &groups)?;
    let groups_i = g.cast(&groups, Dtype::I32)?;
    g.cast_into(&groups_i, &plan.groups)?;
    let one = g.constant(Dtype::I32, &[1], 1.0)?;
    let last = g.sub(&seq_lens, &one)?;
    g.cast_into(&last, &plan.last)?;
    g.cast_into(&seq_lens, &plan.lengths)?;
    // Ring slot req * ratio + (L - 1) % ratio; a row with L % ratio == 0 completes the group ending at L - 1.
    let last_f = g.cast(&last, Dtype::F32)?;
    let pos_mod = g.scale(&last_f, 1.0 / ratio as f32)?;
    let pos_mod = g.unary("floor", &pos_mod)?;
    let pos_mod = g.scale(&pos_mod, ratio as f32)?;
    let pos_mod = g.sub(&last_f, &pos_mod)?;
    let base = g.cast(&requests, Dtype::F32)?;
    let base = g.scale(&base, ratio as f32)?;
    let ring = g.add(&base, &pos_mod)?;
    let ring = g.cast(&ring, Dtype::I64)?;
    g.cast_into(&ring, &plan.ring_slots)?;
    let three = g.constant(Dtype::F32, &[1], (ratio - 1) as f32)?;
    let completes = g.compare("equal", &pos_mod, &three)?; // [B]
    let zero1 = g.constant(Dtype::F32, &[1], 0.0)?;
    let first_member = g.sub(&last_f, &three)?;
    let first_member = g.maximum(&first_member, &zero1)?;
    // slot_table[b, first_member[b]] through the flat table.
    let row_ids = g.slice(&iota, 0, 0, batch)?;
    let row_ids = g.cast(&row_ids, Dtype::F32)?;
    let row_ids = g.scale(&row_ids, width as f32)?;
    let flat_index = g.add(&row_ids, &first_member)?;
    let flat_index = g.cast(&flat_index, Dtype::I32)?;
    let flat_table = g.reshape(&slot_table, &[batch * width])?;
    let slot = g.index_select(&flat_table, 0, &flat_index)?;
    let slot = g.cast(&slot, Dtype::F32)?;
    let slot = g.scale(&slot, 1.0 / ratio as f32)?;
    let slot = g.unary("floor", &slot)?;
    let write = g.where_(&completes, &slot, &zero1)?;
    let write = g.cast(&write, Dtype::I64)?;
    g.cast_into(&write, &plan.write_locs)?;
    let offsets = g.slice(&iota, 0, 0, ratio)?;
    let offsets = g.cast(&offsets, Dtype::F32)?;
    let offsets = g.reshape(&offsets, &[1, ratio])?;
    let base2 = g.reshape(&base, &[batch, 1])?;
    let members = g.add(&base2, &offsets)?;
    let completes2 = g.reshape(&completes, &[batch, 1])?;
    let inert = g.add(&zero, &offsets)?;
    let members = g.where_(&completes2, &members, &inert)?;
    let members = g.cast(&members, Dtype::I64)?;
    g.cast_into(&members, &plan.group_ring)?;
    // Layer 0.
    let cache_indices = g.input("cache_indices", Dtype::I32, &[batch])?;
    let decode_plan = DecodePlan { cache_indices };
    let pools = DecodePools::inputs(g, config, layout)?;
    let pool_offset = g.input("pool_offset", Dtype::I32, &[1])?;
    let out = gdn_decode_layer(g, config, &streams, &pools, &pool_offset, &decode_plan)?;
    let streams_out = g.input("streams_out", Dtype::Bf16, &[batch, config.wide()])?;
    g.cast_into(&out, &streams_out)
}

/// Any later GDN layer of a step (the n-gram block first when `ple`: `ple_rows` [B, ple_dim], `ple_state_slots`
/// [B] I32, `ple_conv_pool`).
pub fn decode_gdn_graph(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout, batch: u64, ple: bool) -> Result<()> {
    let streams_in = g.input("streams_in", Dtype::Bf16, &[batch, config.wide()])?;
    let streams_out = g.input("streams_out", Dtype::Bf16, &[batch, config.wide()])?;
    let cache_indices = g.input("cache_indices", Dtype::I32, &[batch])?;
    let pools = DecodePools::inputs(g, config, layout)?;
    let pool_offset = g.input("pool_offset", Dtype::I32, &[1])?;
    let mut streams = streams_in;
    if ple {
        let rows = g.input("ple_rows", Dtype::Bf16, &[batch, config.ple_dim])?;
        let slots = g.input("ple_state_slots", Dtype::I32, &[batch])?;
        let state_len = (config.ple_taps - 1) * config.ngram;
        let pool = g.input("ple_conv_pool", Dtype::Bf16, &[layout.slots, config.wide(), state_len])?;
        streams = ple_decode(g, config, &streams, &rows, &slots, &pool)?;
    }
    let out = gdn_decode_layer(g, config, &streams, &pools, &pool_offset, &DecodePlan { cache_indices })?;
    g.cast_into(&out, &streams_out)
}

/// Any QSA layer of a step whose table is `width` wide.
pub fn decode_qsa_graph(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout, batch: u64, width: u64) -> Result<()> {
    let streams_in = g.input("streams_in", Dtype::Bf16, &[batch, config.wide()])?;
    let streams_out = g.input("streams_out", Dtype::Bf16, &[batch, config.wide()])?;
    let plan = qsa_plan_inputs(g, config, batch, width)?;
    let out_cache_loc = g.input("out_cache_loc", Dtype::I64, &[batch])?;
    let half = config.attention.rotary_dim / 2;
    let select = g.input("mrope_select", Dtype::I64, &[half])?;
    let cache = g.input("cos_sin_cache", Dtype::Bf16, &[layout.max_positions, config.attention.rotary_dim])?;
    let dl = decode_layout(layout);
    let k_cache = KvBuffer::input(g, "k_cache", &dl, config.attention)?;
    let v_cache = KvBuffer::input(g, "v_cache", &dl, config.attention)?;
    let mut index = super::qwen4::IndexBuffers {
        key_state: g.input("key_state", Dtype::Bf16, &[layout.ring_rows, 1, config.index_dim])?,
        compressed: g.input("compressed_keys", Dtype::Bf16, &[layout.compressed_rows, 1, config.index_dim])?,
        rope_ring: g.input("rope_ring", Dtype::I32, &[layout.ring_rows, 6])?,
    };
    let out = qsa_decode_layer(g, config, &streams_in, &k_cache, &v_cache, &mut index, &plan, &out_cache_loc, &cache, &select)?;
    g.cast_into(&out, &streams_out)
}
