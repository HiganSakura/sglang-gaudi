//! Qwen4-35B-A3B (`qwen4_moe_text`) prefill on Gaudi2, compiled ahead of time with no card: one sequence's chunk of
//! `T` rows a launch (its `n` real tokens, then zero rows), op for op what the PyTorch prefill computes
//! (`models/qwen4_exp.py` `_forward_hpu_prefill`, `hardware_backend/hpu/gdn.py`, `moe_fp8_inplace.py`,
//! `attention/qsa_backend.py`). Every shape is a function of the bucket alone, so a serving process launches these
//! recipes and never traces or compiles.
//!
//! The streams between layers are the hyper-connections' `hc_count` copies of the hidden state, [T, hc * H] BF16.
//! Weights are bound by their module path under `layer.` (the launch binds the layer's own), the GDN pools and KV
//! buffers by name; see `hardware_backend/hpu/aot_qwen4.py`.

use super::ops::{Dtype, Graph, SdpaOptions, Tensor};
use super::qwen::{AttentionShape, GdnShape, KvBuffer, gemma_norm, rotate};
use crate::synapse::Result;

/// The layers' weights and buffers bind under this prefix (`aot_qwen4.py` maps it to `layers.<i>.`).
pub const LAYER: &str = "layer";
/// GDN prefill chunk buckets are multiples of this (`gdn.CHUNK`).
pub const CHUNK: u64 = 64;

#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub hidden: u64,
    pub vocab: u64,
    pub hc_count: u64,
    pub hc_lowrank: u64,
    pub eps: f32,
    pub layers: u64,
    pub full_attention_interval: u64,
    /// 0-based layers carrying the n-gram (PLE) block (`ple_layer_ids` are 1-based).
    pub ple_layers: Vec<u64>,
    pub ple_dim: u64,
    pub ple_taps: u64,
    pub ngram: u64,
    pub gdn: GdnShape,
    pub attention: AttentionShape,
    pub experts: u64,
    pub top_k: u64,
    pub moe_intermediate: u64,
    pub shared_intermediate: u64,
    pub index_heads: u64,
    pub index_dim: u64,
    pub compress_ratio: u64,
    pub index_budget: u64,
    pub mrope_section: Vec<u64>,
}

impl Qwen4Config {
    pub fn from_json(text: &str) -> std::result::Result<Self, String> {
        let root: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let c = root.get("text_config").unwrap_or(&root);
        let int = |key: &str| c.get(key).and_then(|v| v.as_u64()).ok_or_else(|| format!("config has no integer {key}"));
        let head_dim = int("head_dim")?;
        let rope = c.get("rope_parameters").ok_or("config has no rope_parameters")?;
        let factor = rope.get("partial_rotary_factor").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let mrope_section = rope
            .get("mrope_section")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default();
        if !rope.get("mrope_interleaved").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err("the Qwen4 AOT prefill takes interleaved M-RoPE".into());
        }
        let ple_layers = c
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|id| id - 1).collect())
            .unwrap_or_default();
        let key_dim = int("linear_key_head_dim")?;
        if key_dim != int("linear_value_head_dim")? {
            return Err("the GDN prefill takes equal key and value head dims".into());
        }
        Ok(Self {
            hidden: int("hidden_size")?,
            vocab: int("vocab_size")?,
            hc_count: int("hc_count")?,
            hc_lowrank: int("hc_lowrank")?,
            eps: c.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
            layers: int("num_hidden_layers")?,
            full_attention_interval: int("full_attention_interval")?,
            ple_layers,
            ple_dim: int("ple_embed_dim")?,
            ple_taps: int("ple_conv_kernel_size")?,
            ngram: int("ngram_size")?,
            gdn: GdnShape {
                key_heads: int("linear_num_key_heads")?,
                value_heads: int("linear_num_value_heads")?,
                head_dim: key_dim,
                conv_taps: int("linear_conv_kernel_dim")?,
            },
            attention: AttentionShape {
                heads: int("num_attention_heads")?,
                kv_heads: int("num_key_value_heads")?,
                head_dim,
                rotary_dim: (head_dim as f64 * factor) as u64,
            },
            experts: int("num_experts")?,
            top_k: int("num_experts_per_tok")?,
            moe_intermediate: int("moe_intermediate_size")?,
            shared_intermediate: int("shared_expert_intermediate_size")?,
            index_heads: int("indexer_n_heads")?,
            index_dim: int("indexer_head_dim")?,
            compress_ratio: int("indexer_compress_ratio")?,
            index_budget: int("indexer_budget")?,
            mrope_section,
        })
    }

    pub fn is_attention(&self, layer: u64) -> bool {
        (layer + 1) % self.full_attention_interval == 0
    }

    pub fn gdn_layers(&self) -> u64 {
        (0..self.layers).filter(|&l| !self.is_attention(l)).count() as u64
    }

    pub fn wide(&self) -> u64 {
        self.hc_count * self.hidden
    }
}

/// What the serving process sizes the bound buffers by (its profile): pools, KV rows, the RoPE table.
#[derive(Clone, Debug)]
pub struct Qwen4Layout {
    /// GDN state slots a layer holds (`max_mamba_cache_size` + 1).
    pub slots: u64,
    /// Rows of each full-attention layer's KV buffers (the pool's tokens + the reserved row 0).
    pub kv_rows: u64,
    /// The KV buffers' element type (BF16, or FP8 E4M3 for `--kv-cache-dtype fp8_e4m3`).
    pub kv_dtype: Dtype,
    /// The GDN state pool's type (`mamba_ssm_dtype`).
    pub ssm_dtype: Dtype,
    /// Rows of the rotary cos/sin cache.
    pub max_positions: u64,
    /// Rows of the indexer's pending-ring buffers (`key_state`, `rope_ring`) and of its compressed-key buffer.
    pub ring_rows: u64,
    pub compressed_rows: u64,
    /// Rows of the request table (`req_to_token`): the request slots; and its width (the context and a few columns
    /// past it).
    pub request_rows: u64,
    pub request_width: u64,
}

// ---------------- building blocks ----------------

/// `F.linear(x, weight)` for a BF16 weight [N, K]: [M, N] BF16 (F32 accumulation on the MME).
pub fn linear(g: &mut Graph, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    g.bmm(x, weight, true)
}

/// A BF16 linear layer's weight by its module path.
pub fn linear_weight(g: &mut Graph, module: &str, out_features: u64, in_features: u64) -> Result<Tensor> {
    g.input(&format!("{module}.weight"), Dtype::Bf16, &[out_features, in_features])
}

/// `GroupedGemmaRMSNorm` / `Qwen4ExpPLEGroupedNorm`: each `group`-wide slice of the rows of `x` [T, W] normalized in
/// F32 (`x * rsqrt(mean(x^2) + eps)`), times `1 + w`, back to `x`'s type.
pub fn grouped_norm(g: &mut Graph, x: &Tensor, weight: &Tensor, group: u64, eps: f32) -> Result<Tensor> {
    let (rows, width) = (x.shape[0], x.shape[1]);
    let groups = width / group;
    let xf = g.cast(x, Dtype::F32)?;
    let xg = g.reshape(&xf, &[rows, groups, group])?;
    let square = g.mul(&xg, &xg)?;
    let total = g.sum(&square, &[-1], true)?;
    let variance = g.scale(&total, 1.0 / group as f32)?;
    let eps = g.constant(Dtype::F32, &[1, 1, 1], eps)?;
    let variance = g.add(&variance, &eps)?;
    let inverse = g.unary("rsqrt", &variance)?;
    let normed = g.mul(&xg, &inverse)?;
    let normed = g.reshape(&normed, &[rows, width])?;
    let w = g.cast(weight, Dtype::F32)?;
    let w = g.reshape(&w, &[1, width])?;
    let one = g.constant(Dtype::F32, &[1, 1], 1.0)?;
    let w = g.add(&w, &one)?;
    let out = g.mul(&normed, &w)?;
    g.cast(&out, x.dtype)
}

/// What a hyper-connection mix hands its combine: the streams it mixed and its inject gate's logits [T, hc] BF16.
#[derive(Clone)]
pub struct HcResidual {
    pub streams: Tensor,
    pub inject: Option<Tensor>,
}

/// `GatedResidual.mix` on the tensor path (more than `hc_fused.MAX_TOKENS` rows): the per-stream Gemma norm, the
/// down projection (with the combine's inject gate after `fuse_inject_into_down`: `{p}._down_inject_weight`
/// [lowrank + hc, hc * H]; else `{p}.input_mix_weight_down`), SiLU(down / hc), the up projection, and the
/// sigmoid-weighted stream mean. Returns ([T, H] BF16, the residual).
pub fn hc_mix(g: &mut Graph, config: &Qwen4Config, prefix: &str, streams: &Tensor, fused_inject: bool) -> Result<(Tensor, HcResidual)> {
    let (rows, hc, h, lowrank) = (streams.shape[0], config.hc_count, config.hidden, config.hc_lowrank);
    let norm_w = g.input(&format!("{prefix}.hc_norm.weight"), Dtype::Bf16, &[hc * h])?;
    let normed = grouped_norm(g, streams, &norm_w, h, config.eps)?;
    let (down, inject) = if fused_inject {
        let weight = g.input(&format!("{prefix}._down_inject_weight"), Dtype::Bf16, &[lowrank + hc, hc * h])?;
        let projected = linear(g, &normed, &weight)?;
        (g.slice(&projected, -1, 0, lowrank)?, Some(g.slice(&projected, -1, lowrank, lowrank + hc)?))
    } else {
        let weight = linear_weight(g, &format!("{prefix}.input_mix_weight_down"), lowrank, hc * h)?;
        (linear(g, &normed, &weight)?, None)
    };
    let down = g.scale(&down, 1.0 / hc as f32)?;
    let act = g.unary("silu", &down)?;
    let up_w = linear_weight(g, &format!("{prefix}.input_mix_weight_up"), hc * h, lowrank)?;
    let up = linear(g, &act, &up_w)?;
    let gate = g.unary("sigmoid", &up)?;
    let gate = g.reshape(&gate, &[rows, hc, h])?;
    let n3 = g.reshape(&normed, &[rows, hc, h])?;
    let weighted = g.mul(&gate, &n3)?;
    let weighted = g.cast(&weighted, Dtype::F32)?;
    let total = g.sum(&weighted, &[1], false)?;
    let mean = g.scale(&total, 1.0 / hc as f32)?;
    Ok((g.cast(&mean, Dtype::Bf16)?, HcResidual { streams: streams.clone(), inject }))
}

/// `GatedResidual.combine` after `fuse_inject_into_down`: streams + block_output * 2 sigmoid(inject / hc), each
/// stream its own gate; [T, hc * H] BF16.
pub fn hc_combine(g: &mut Graph, config: &Qwen4Config, block: &Tensor, residual: &HcResidual) -> Result<Tensor> {
    let (rows, hc, h) = (block.shape[0], config.hc_count, config.hidden);
    let inject = residual.inject.as_ref().expect("a combine needs its mix's inject gate (fuse_inject_into_down)");
    let gate = g.scale(inject, 1.0 / hc as f32)?;
    let gate = g.unary("sigmoid", &gate)?;
    let gate = g.scale(&gate, 2.0)?;
    let gate = g.reshape(&gate, &[rows, hc, 1])?;
    let block = g.reshape(block, &[rows, 1, h])?;
    let injection = g.mul(&block, &gate)?;
    let streams = g.reshape(&residual.streams, &[rows, hc, h])?;
    let out = g.add(&streams, &injection)?;
    g.reshape(&out, &[rows, hc * h])
}

// ---------------- MoE ----------------

/// E4M3's largest finite value on Gaudi2.
const FP8_MAX: f32 = 240.0;
/// Blocks a grouped GEMM takes at once: Gaudi2's batched FP8 GEMM returns wrong products once an operand passes
/// 2 GiB (`moe_fp8_inplace.GROUPED_MAX_BLOCKS`).
const GROUPED_MAX_BLOCKS: u64 = 512;
/// The in-place layout's down-projection block of outputs (`moe_fp8_inplace.INPLACE_BLOCK`).
const INPLACE_BLOCK: u64 = 1024;

/// `moe_fp8_inplace.grouped_block`: rows of a grouped block for `routes` routes.
pub fn grouped_block(routes: u64) -> u64 {
    match routes {
        0..=4096 => 32,
        4097..=16384 => 64,
        16385..=32768 => 128,
        _ => 256,
    }
}

/// `linear_fp8_online._quantize_rows` over the last dim of `x` (any rank): FP8 rows and their scales [..., 1] F32.
pub fn quantize_rows(g: &mut Graph, x: &Tensor) -> Result<(Tensor, Tensor)> {
    let magnitude = g.unary("abs", x)?;
    let peak = g.amax(&magnitude, &[-1], true)?;
    let peak = g.cast(&peak, Dtype::F32)?;
    let floor = g.constant(Dtype::F32, &vec![1; x.rank()], 1e-8)?;
    let peak = g.add(&peak, &floor)?;
    let scale = g.scale(&peak, 1.0 / FP8_MAX)?;
    let inverse = g.unary("reciprocal", &scale)?;
    let rows = g.convert_to_fp8(x, &inverse)?;
    Ok((rows, scale))
}

/// `x.index_select(0, index)` of an FP8 tensor: its bytes moved as BF16 pairs (Synapse refuses an FP8 gather) and
/// read back as FP8.
fn gather_fp8(g: &mut Graph, x: &Tensor, index: &Tensor) -> Result<Tensor> {
    let mut packed = x.shape.clone();
    *packed.last_mut().unwrap() /= 2;
    let bytes = g.reinterpret(x, Dtype::Bf16, &packed)?;
    let rows = g.index_select(&bytes, 0, index)?;
    let mut shape = x.shape.clone();
    shape[0] = index.shape[0];
    g.reinterpret(&rows, Dtype::Fp8, &shape)
}

/// The router's top-k: softmax over the expert logits [T, E] in F32, the `k` largest, renormalized
/// (`fused_topk_torch_native`): (weights [T, k] F32, ids [T, k] I32).
pub fn route(g: &mut Graph, logits: &Tensor, k: u64) -> Result<(Tensor, Tensor)> {
    let logits = g.cast(logits, Dtype::F32)?;
    let peak = g.amax(&logits, &[-1], true)?;
    let shifted = g.sub(&logits, &peak)?;
    let exp = g.unary("exp", &shifted)?;
    let total = g.sum(&exp, &[-1], true)?;
    let probs = g.div(&exp, &total)?;
    let (weights, ids) = g.topk(&probs, k)?;
    let total = g.sum(&weights, &[-1], true)?;
    Ok((g.div(&weights, &total)?, ids))
}

/// `moe_fp8_inplace.grouped_experts_fp8`: the routed (token, expert) pairs only, each expert's routes padded to blocks
/// of `grouped_block` rows, one FP8 batched GEMM a projection over the blocks with each block's expert gathered. A
/// route's padded row is its expert's first padded row plus its rank among that expert's routes (a cumulative sum of
/// one-hot rows: no sort). `x` [T, H] BF16; `w13e` [E, H, 2I] and `w2b` [E * H / 1024, I, 1024] FP8 with their
/// scales `s13` [E, 2I] (natural order) and `s2b` [E * H / 1024, 1024] (stored order); `iota` [>= max(R, E, blocks)]
/// I32 0, 1, 2, ...
#[allow(clippy::too_many_arguments)]
pub fn grouped_experts(
    g: &mut Graph,
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    w13e: &Tensor,
    s13: &Tensor,
    w2b: &Tensor,
    s2b: &Tensor,
    iota: &Tensor,
) -> Result<Tensor> {
    let (tokens, hidden) = (x.shape[0], x.shape[1]);
    let (experts, gate_up) = (w13e.shape[0], w13e.shape[2]);
    let inter = gate_up / 2;
    let top_k = ids.shape[1];
    let lanes = w2b.shape[0] / experts;
    let routes = tokens * top_k;
    let block = grouped_block(routes);
    let blocks = routes / block + experts;
    let rows = blocks * block;

    let flat = g.reshape(ids, &[routes, 1])?;
    let expert_ids = g.slice(iota, 0, 0, experts)?;
    let expert_ids = g.reshape(&expert_ids, &[1, experts])?;
    let onehot = g.compare("equal", &flat, &expert_ids)?;
    let onehot = g.cast(&onehot, Dtype::F32)?; // [R, E]: counts stay exact in F32 (R < 2^24)
    let running = g.cumsum(&onehot, 0)?;
    let rank = g.mul(&running, &onehot)?;
    let rank = g.sum(&rank, &[-1], false)?; // [R], 1-based
    let counts = g.sum(&onehot, &[0], false)?; // [E]
    let padded_counts = g.scale(&counts, 1.0 / block as f32)?;
    let block_counts = g.unary("ceil", &padded_counts)?;
    let block_ends = g.cumsum(&block_counts, 0)?;
    let first_block = g.sub(&block_ends, &block_counts)?;
    let padded_start = g.scale(&first_block, block as f32)?; // [E]
    let flat_ids = g.reshape(ids, &[routes])?;
    let start_of_route = g.index_select(&padded_start, 0, &flat_ids)?;
    let one = g.constant(Dtype::F32, &[1], 1.0)?;
    let rank0 = g.sub(&rank, &one)?;
    let padded_row = g.add(&start_of_route, &rank0)?;
    let padded_row = g.cast(&padded_row, Dtype::I32)?; // [R] in token order (token * k + j)
    // Each padded row's source token (`tokens`: the zero row appended below); blocks past the last real one take
    // expert E - 1 and read zero rows.
    let route_ids = g.slice(iota, 0, 0, routes)?;
    let route_ids = g.cast(&route_ids, Dtype::F32)?;
    let token_of_route = g.scale(&route_ids, 1.0 / top_k as f32)?;
    let token_of_route = g.unary("floor", &token_of_route)?;
    let token_of_route = g.cast(&token_of_route, Dtype::I32)?;
    let unused = g.constant(Dtype::I32, &[rows], tokens as f32)?;
    let source = g.scatter(&unused, 0, &padded_row, &token_of_route)?;
    let block_ids = g.slice(iota, 0, 0, blocks)?;
    let block_ids = g.cast(&block_ids, Dtype::F32)?;
    let block_ids = g.reshape(&block_ids, &[blocks, 1])?;
    let ends = g.reshape(&block_ends, &[1, experts])?;
    let done = g.compare("less_equal", &ends, &block_ids)?;
    let done = g.cast(&done, Dtype::F32)?;
    let block_expert = g.sum(&done, &[-1], false)?;
    let last = g.constant(Dtype::F32, &[1], (experts - 1) as f32)?;
    let block_expert = g.minimum(&block_expert, &last)?;
    let block_expert = g.cast(&block_expert, Dtype::I32)?; // [blocks]

    let (xq, xs) = quantize_rows(g, x)?;
    // The zero row appended as BF16 pairs of zero bytes.
    let xq_bytes = g.reinterpret(&xq, Dtype::Bf16, &[tokens, hidden / 2])?;
    let zero_q = g.constant(Dtype::Bf16, &[1, hidden / 2], 0.0)?;
    let xq_bytes = g.concat(&[&xq_bytes, &zero_q], 0)?;
    let xq = g.reinterpret(&xq_bytes, Dtype::Fp8, &[tokens + 1, hidden])?;
    let zero_s = g.constant(Dtype::F32, &[1, 1], 0.0)?;
    let xs = g.concat(&[&xs, &zero_s], 0)?;
    let xq = gather_fp8(g, &xq, &source)?;
    let xq = g.reshape(&xq, &[blocks, block, hidden])?;
    let xs = g.index_select(&xs, 0, &source)?;
    let xs = g.reshape(&xs, &[blocks, block, 1])?;
    let lane_offsets = g.slice(iota, 0, 0, lanes)?;
    let lane_offsets = g.reshape(&lane_offsets, &[1, lanes])?;
    let mut outs = Vec::new();
    let mut first = 0;
    while first < blocks {
        let count = GROUPED_MAX_BLOCKS.min(blocks - first);
        let ids = g.slice(&block_expert, 0, first, first + count)?;
        let w = gather_fp8(g, w13e, &ids)?; // [count, H, 2I]
        let a = g.slice(&xq, 0, first, first + count)?;
        let h = g.fp8_bmm(&a, &w)?; // [count, block, 2I] BF16
        let h = g.cast(&h, Dtype::F32)?;
        let scale = g.slice(&xs, 0, first, first + count)?;
        let h = g.mul(&h, &scale)?;
        let s = g.index_select(s13, 0, &ids)?;
        let s = g.reshape(&s, &[count, 1, gate_up])?;
        let h = g.mul(&h, &s)?;
        let gate = g.slice(&h, -1, 0, inter)?;
        let up = g.slice(&h, -1, inter, gate_up)?;
        let gate = g.unary("silu", &gate)?;
        let act = g.mul(&gate, &up)?;
        let act = g.cast(&act, Dtype::Bf16)?;
        let (aq, a_scale) = quantize_rows(g, &act)?; // [count, block, I], [count, block, 1]
        let ids2 = g.reshape(&ids, &[count, 1])?;
        let base = g.scale_i32(&ids2, lanes as i32)?;
        let lane_rows = g.add(&base, &lane_offsets)?;
        let lane_rows = g.reshape(&lane_rows, &[count * lanes])?;
        let w2 = gather_fp8(g, w2b, &lane_rows)?;
        let w2 = g.reshape(&w2, &[count, lanes, inter, INPLACE_BLOCK])?;
        let aq = g.reshape(&aq, &[count, 1, block, inter])?;
        let aq = g.expand(&aq, &[count, lanes, block, inter])?;
        let out = g.fp8_bmm(&aq, &w2)?; // [count, lanes, block, 1024]
        let out = g.cast(&out, Dtype::F32)?;
        let a_scale = g.reshape(&a_scale, &[count, 1, block, 1])?;
        let out = g.mul(&out, &a_scale)?;
        let s2 = g.index_select(s2b, 0, &lane_rows)?;
        let s2 = g.reshape(&s2, &[count, lanes, 1, INPLACE_BLOCK])?;
        let out = g.mul(&out, &s2)?;
        let out = g.permute(&out, &[0, 2, 1, 3])?;
        outs.push(g.reshape(&out, &[count * block, hidden])?);
        first += count;
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    let out = if refs.len() == 1 { outs[0].clone() } else { g.concat(&refs, 0)? }; // [rows, H] F32, stored lanes
    let out = g.index_select(&out, 0, &padded_row)?; // [R, H]
    let out = g.reshape(&out, &[tokens, top_k, hidden])?;
    let w = g.reshape(weights, &[tokens, top_k, 1])?;
    let out = g.mul(&out, &w)?;
    let out = g.sum(&out, &[1], false)?;
    // Stored lane 4 l + q of each 256 holds column 64 q + l.
    let out = g.reshape(&out, &[tokens, hidden / 256, 64, 4])?;
    let out = g.permute(&out, &[0, 1, 3, 2])?;
    let out = g.reshape(&out, &[tokens, hidden])?;
    g.cast(&out, Dtype::Bf16)
}

/// `Qwen2MoeSparseMoeBlock` on Gaudi: the shared expert (SwiGLU, BF16) gated by sigmoid(`shared_expert_gate`), plus
/// the routed experts (`grouped_experts`); [T, H] BF16.
pub fn moe_block(g: &mut Graph, config: &Qwen4Config, prefix: &str, x: &Tensor, iota: &Tensor) -> Result<Tensor> {
    let (h, e, i, si) = (config.hidden, config.experts, config.moe_intermediate, config.shared_intermediate);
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
    let (weights, ids) = route(g, &logits, config.top_k)?;
    let experts = format!("{prefix}.experts");
    let lanes = h / INPLACE_BLOCK;
    let w13e = g.input(&format!("{experts}.w13_weight"), Dtype::Fp8, &[e, h, 2 * i])?;
    let s13 = g.input(&format!("{experts}.w13_weight_scale"), Dtype::F32, &[e, 2 * i])?;
    let w2b = g.input(&format!("{experts}.w2_weight"), Dtype::Fp8, &[e * lanes, i, INPLACE_BLOCK])?;
    let s2b = g.input(&format!("{experts}.w2_weight_scale_b"), Dtype::F32, &[e * lanes, INPLACE_BLOCK])?;
    let routed = grouped_experts(g, x, &ids, &weights, &w13e, &s13, &w2b, &s2b, iota)?;
    g.add(&routed, &shared_out)
}

/// `_hpu_mlp_block`: the attention combine and the MLP mix, the MoE block, the MLP combine; the layer's output
/// streams [T, hc * H] BF16.
pub fn mlp_half(g: &mut Graph, config: &Qwen4Config, block: &Tensor, attn: &HcResidual, iota: &Tensor) -> Result<Tensor> {
    let streams = hc_combine(g, config, block, attn)?;
    let (hidden, residual) = hc_mix(g, config, &format!("{LAYER}.mlp_hyper_connection"), &streams, true)?;
    let out = moe_block(g, config, &format!("{LAYER}.mlp"), &hidden, iota)?;
    hc_combine(g, config, &out, &residual)
}

// ---------------- prefill plan ----------------

/// Length of the shared 0, 1, 2, ... table (`iota`): at least a chunk's routes (top_k * T) and its grouped blocks.
pub const IOTA: u64 = 1 << 20;

/// A chunk launch's inputs besides the model's tensors; every layer of the launch binds the same ones.
pub struct Plan {
    /// [IOTA] I32 0, 1, 2, ...
    pub iota: Tensor,
    /// [1] I32 real tokens in the chunk.
    pub seq_len: Tensor,
    /// [1, 1] BF16: 1 when the sequence carries GDN state from an earlier chunk (`has_initial_state`), else 0.
    pub has_state: Tensor,
    /// [1] I32 the sequence's GDN state slot.
    pub cache_index: Tensor,
    /// [taps - 1] I64 rows n.. of [conv history; tokens]: the conv window after the chunk's last real token.
    pub conv_tail: Tensor,
    /// [1] I32 the 64-token chunk at whose start the prefix cache snapshots the state (`track_chunk_idx`), -1: none.
    pub track_chunk: Tensor,
    /// [1] I32 the slot that snapshot goes to (the reserved slot 0 when there is none).
    pub track_slot: Tensor,
    /// [1] I32 the slot the tracked conv window goes to (slot 0 when none), and [taps - 1] I64 its rows of
    /// [conv history; tokens].
    pub track_conv_slot: Tensor,
    pub track_conv_rows: Tensor,
}

impl Plan {
    pub fn inputs(g: &mut Graph, config: &Qwen4Config) -> Result<Self> {
        let taps = config.gdn.conv_taps;
        Ok(Self {
            iota: g.input("iota", Dtype::I32, &[IOTA])?,
            seq_len: g.input("seq_len", Dtype::I32, &[1])?,
            has_state: g.input("has_state", Dtype::Bf16, &[1, 1])?,
            cache_index: g.input("cache_indices", Dtype::I32, &[1])?,
            conv_tail: g.input("conv_tail", Dtype::I64, &[taps - 1])?,
            track_chunk: g.input("track_chunk", Dtype::I32, &[1])?,
            track_slot: g.input("track_slot", Dtype::I32, &[1])?,
            track_conv_slot: g.input("track_conv_slot", Dtype::I32, &[1])?,
            track_conv_rows: g.input("track_conv_rows", Dtype::I64, &[taps - 1])?,
        })
    }

    fn arange(&self, g: &mut Graph, len: u64) -> Result<Tensor> {
        g.slice(&self.iota, 0, 0, len)
    }

    /// [T] F32: 1 for the chunk's real tokens, 0 for padding.
    fn valid(&self, g: &mut Graph, tokens: u64) -> Result<Tensor> {
        let rows = self.arange(g, tokens)?;
        let inside = g.compare("less", &rows, &self.seq_len)?;
        g.cast(&inside, Dtype::F32)
    }
}

/// The GDN pools of every layer, one flat leading axis (`layer * slots + slot`): conv windows [.., taps - 1, W] BF16
/// (taps-major) and states [.., HV, V, K] in the pool's type.
#[derive(Clone)]
pub struct Pools {
    pub conv: Tensor,
    pub ssm: Tensor,
}

impl Pools {
    pub fn inputs(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout) -> Result<Self> {
        let shape = config.gdn;
        let rows = config.gdn_layers() * layout.slots;
        let d = shape.head_dim;
        Ok(Self {
            conv: g.input("conv_pool", Dtype::Bf16, &[rows, shape.conv_taps - 1, shape.conv_width()])?,
            ssm: g.input("ssm_pool", layout.ssm_dtype, &[rows, shape.value_heads, d, d])?,
        })
    }
}

/// (j <= i, j < i, j == i) over an n x n grid, I8.
fn triangle(g: &mut Graph, plan: &Plan, n: u64) -> Result<(Tensor, Tensor, Tensor)> {
    let index = plan.arange(g, n)?;
    let rows = g.reshape(&index, &[n, 1])?;
    let cols = g.reshape(&index, &[1, n])?;
    Ok((g.compare("less_equal", &cols, &rows)?, g.compare("less", &cols, &rows)?, g.compare("equal", &cols, &rows)?))
}

/// `gdn.unit_lower_inverse`: `(I + L)^-1` of `lower` [N, n, n] F32, Newton steps at or below 16, blocks above.
fn unit_lower_inverse(g: &mut Graph, plan: &Plan, lower: &Tensor) -> Result<Tensor> {
    let (batch, n) = (lower.shape[0], lower.shape[1]);
    if n <= 16 {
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

/// [T, heads, ...] -> [heads, chunks, CHUNK, ...], padding rows zeroed (`blocks` of `_chunk_core_eager`).
fn blocks(g: &mut Graph, x: &Tensor, valid: &Tensor) -> Result<Tensor> {
    let tokens = x.shape[0];
    let mut valid_shape = vec![1u64; x.rank()];
    valid_shape[0] = tokens;
    let valid = g.reshape(valid, &valid_shape)?;
    let x = g.mul(x, &valid)?;
    let mut shape = vec![tokens / CHUNK, CHUNK];
    shape.extend_from_slice(&x.shape[1..]);
    let x = g.reshape(&x, &shape)?;
    let mut perm = vec![2, 0, 1];
    perm.extend(3..x.rank());
    g.permute(&x, &perm)
}

/// The GDN core of one sequence's chunk (`hpu.gdn.prefill`: `_conv_core_eager`, `gdn_gating`, `_chunk_core_eager`),
/// the conv window and final state written back at `pool_index`, the prefix cache's state snapshot (at the start of
/// 64-token chunk `track_chunk`) and conv window at their slots; returns the core output [T, HV, V] BF16.
#[allow(clippy::too_many_arguments)]
fn gdn_core(
    g: &mut Graph,
    shape: GdnShape,
    mixed_qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    conv_weights: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    pools: &mut Pools,
    pool_offset: &Tensor,
    plan: &Plan,
) -> Result<Tensor> {
    let (h, hv, d, taps) = (shape.key_heads, shape.value_heads, shape.head_dim, shape.conv_taps);
    let w = shape.conv_width();
    let tokens = mixed_qkv.shape[0];
    let chunks = tokens / CHUNK;
    let pool_index = g.add(&plan.cache_index, pool_offset)?;
    let index = g.cast(&pool_index, Dtype::I64)?;

    // Conv over [history (zero without state); tokens], SiLU, to BF16.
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
        let weight = g.permute(&weight, &[1, 0])?;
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
    // The prefix cache's conv window: the inputs before its boundary (`track_conv_indices`).
    let tracked = g.index_select(&rows, 0, &plan.track_conv_rows)?;
    let tracked = g.reshape(&tracked, &[1, taps - 1, w])?;
    let track_conv_row = g.add(&plan.track_conv_slot, pool_offset)?;
    let track_conv_row = g.cast(&track_conv_row, Dtype::I64)?;
    pools.conv = g.index_copy_(&pools.conv, 0, &track_conv_row, &tracked)?;

    // Gating: g = -exp(A_log) * softplus(a + dt_bias) (threshold 20); beta = sigmoid(b) rounded to BF16.
    let af = g.cast(a, Dtype::F32)?;
    let dt = g.cast(dt_bias, Dtype::F32)?;
    let dt = g.reshape(&dt, &[1, hv])?;
    let x = g.add(&af, &dt)?;
    let exp_x = g.unary("exp", &x)?;
    let soft = g.unary("log1p", &exp_x)?;
    let threshold = g.constant(Dtype::F32, &[1, 1], 20.0)?;
    let above = g.compare("greater", &x, &threshold)?;
    let softplus = g.where_(&above, &x, &soft)?;
    let a_log = g.cast(a_log, Dtype::F32)?;
    let a_log = g.reshape(&a_log, &[1, hv])?;
    let rate = g.unary("exp", &a_log)?;
    let rate = g.unary("neg", &rate)?;
    let gate = g.mul(&rate, &softplus)?;
    let bf = g.cast(b, Dtype::F32)?;
    let beta = g.unary("sigmoid", &bf)?;
    let beta = g.cast(&beta, Dtype::Bf16)?;
    let beta = g.cast(&beta, Dtype::F32)?;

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
        let x = g.reshape(x, &[h, 1, chunks, CHUNK, d])?;
        let x = g.expand(&x, &[h, hv / h, chunks, CHUNK, d])?;
        g.reshape(&x, &[hv, chunks, CHUNK, d])
    };
    let q = g.slice(&mixed, -1, 0, h * d)?;
    let q = g.reshape(&q, &[tokens, h, d])?;
    let q = l2(g, &q)?;
    let q = blocks(g, &q, &valid)?;
    let q = repeat_heads(g, &q)?;
    let qc = g.scale(&q, (d as f32).powf(-0.5))?;
    let k = g.slice(&mixed, -1, h * d, 2 * h * d)?;
    let k = g.reshape(&k, &[tokens, h, d])?;
    let k = l2(g, &k)?;
    let k = blocks(g, &k, &valid)?;
    let kc = repeat_heads(g, &k)?;
    let v = g.slice(&mixed, -1, 2 * h * d, 2 * h * d + hv * d)?;
    let v = g.reshape(&v, &[tokens, hv, d])?;
    let vc = blocks(g, &v, &valid)?;
    let gc = blocks(g, &gate, &valid)?;
    let gc = g.cumsum(&gc, -1)?;
    let bc = blocks(g, &beta, &valid)?;

    let (incl, strict, eye) = triangle(g, plan, CHUNK)?;
    let gi = g.reshape(&gc, &[hv, chunks, CHUNK, 1])?;
    let gj = g.reshape(&gc, &[hv, chunks, 1, CHUNK])?;
    let gap = g.sub(&gi, &gj)?;
    let above = g.unary("not", &incl)?;
    let above = g.reshape(&above, &[1, 1, CHUNK, CHUNK])?;
    let gap = g.masked_fill(&gap, &above, f32::NEG_INFINITY)?;
    let decay = g.unary("exp", &gap)?;
    let strict = g.cast(&strict, Dtype::F32)?;
    let strict = g.reshape(&strict, &[1, 1, CHUNK, CHUNK])?;
    let strict_decay = g.mul(&decay, &strict)?;
    let b4 = g.reshape(&bc, &[hv, chunks, CHUNK, 1])?;
    let kb = g.mul(&kc, &b4)?;
    let kk = g.bmm(&kb, &kc, true)?;
    let kk = g.mul(&kk, &strict_decay)?;
    let eye = g.cast(&eye, Dtype::F32)?;
    let eye = g.reshape(&eye, &[1, 1, CHUNK, CHUNK])?;
    let lower = g.add(&kk, &eye)?;
    let lower = g.reshape(&lower, &[hv * chunks, CHUNK, CHUNK])?;
    let inverse = unit_lower_inverse(g, plan, &lower)?;
    let inverse = g.reshape(&inverse, &[hv, chunks, CHUNK, CHUNK])?;
    let vb = g.mul(&vc, &b4)?;
    let u = g.bmm(&inverse, &vb, false)?;
    let eg = g.unary("exp", &gc)?;
    let eg4 = g.reshape(&eg, &[hv, chunks, CHUNK, 1])?;
    let kbe = g.mul(&kb, &eg4)?;
    let wmat = g.bmm(&inverse, &kbe, false)?;
    let local = g.bmm(&qc, &kc, true)?;
    let local = g.mul(&local, &decay)?;
    let q_decayed = g.mul(&qc, &eg4)?;
    let last = g.slice(&gc, -1, CHUNK - 1, CHUNK)?;
    let tail = g.sub(&last, &gc)?;
    let tail = g.unary("exp", &tail)?;
    let tail = g.reshape(&tail, &[hv, chunks, CHUNK, 1])?;
    let k_decayed = g.mul(&kc, &tail)?;
    let k_decayed = g.permute(&k_decayed, &[0, 1, 3, 2])?;
    let chunk_decay = g.unary("exp", &last)?;
    let chunk_decay = g.reshape(&chunk_decay, &[hv, chunks, 1, 1])?;

    // The state [HV, K, V] F32 through the chunks; a new request's slot is not cleared on HPU: zero without state.
    let state = g.index_select(&pools.ssm, 0, &index)?;
    let state = g.cast(&state, Dtype::F32)?;
    let has_state = g.cast(&plan.has_state, Dtype::F32)?;
    let has_state = g.reshape(&has_state, &[1, 1, 1, 1])?;
    let state = g.mul(&state, &has_state)?;
    let state = g.reshape(&state, &[hv, d, d])?;
    let mut state = g.permute(&state, &[0, 2, 1])?;
    let mut snapshot = g.constant(Dtype::F32, &[hv, d, d], 0.0)?;
    let mut outputs = Vec::with_capacity(chunks as usize);
    let pick = |g: &mut Graph, x: &Tensor, c: u64| -> Result<Tensor> {
        let part = g.slice(x, 1, c, c + 1)?;
        let mut shape = x.shape.clone();
        shape.remove(1);
        g.reshape(&part, &shape)
    };
    for c in 0..chunks {
        let here = g.constant(Dtype::I32, &[1], c as f32)?;
        let here = g.compare("equal", &plan.track_chunk, &here)?;
        let here = g.reshape(&here, &[1, 1, 1])?;
        snapshot = g.where_(&here, &state, &snapshot)?;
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
    let out = g.permute(&out, &[1, 0, 2])?;
    let out = g.cast(&out, Dtype::Bf16)?;

    let ssm_dtype = pools.ssm.dtype;
    let state = g.permute(&state, &[0, 2, 1])?; // [HV, V, K]
    let state = g.cast(&state, ssm_dtype)?;
    let state = g.reshape(&state, &[1, hv, d, d])?;
    pools.ssm = g.index_copy_(&pools.ssm, 0, &index, &state)?;
    let snapshot = g.permute(&snapshot, &[0, 2, 1])?;
    let snapshot = g.cast(&snapshot, ssm_dtype)?;
    let snapshot = g.reshape(&snapshot, &[1, hv, d, d])?;
    let track_row = g.add(&plan.track_slot, pool_offset)?;
    let track_row = g.cast(&track_row, Dtype::I64)?;
    pools.ssm = g.index_copy_(&pools.ssm, 0, &track_row, &snapshot)?;
    Ok(out)
}

/// A GDN decoder layer over one sequence's chunk: streams in, streams out ([T, hc * H] BF16).
pub fn gdn_layer(
    g: &mut Graph,
    config: &Qwen4Config,
    streams: &Tensor,
    pools: &mut Pools,
    pool_offset: &Tensor,
    plan: &Plan,
) -> Result<Tensor> {
    let shape = config.gdn;
    let (h, hv, d, taps) = (shape.key_heads, shape.value_heads, shape.head_dim, shape.conv_taps);
    let tokens = streams.shape[0];
    let (hidden, attn_residual) = hc_mix(g, config, &format!("{LAYER}.attn_hyper_connection"), streams, true)?;
    let attn = format!("{LAYER}.linear_attn");
    let (key_dim, value_dim) = (h * d, hv * d);
    let qkvz_w = linear_weight(g, &format!("{attn}.in_proj_qkvz"), 2 * key_dim + 2 * value_dim, config.hidden)?;
    let ba_w = linear_weight(g, &format!("{attn}.in_proj_ba"), 2 * hv, config.hidden)?;
    // q|k|v and z from separate GEMMs over row slices of the weight: both outputs contiguous (a column slice of one
    // product, reshaped per head below, made the gate's layout ~3 ms slower at 8192 rows).
    let qkv_w = g.slice(&qkvz_w, 0, 0, 2 * key_dim + value_dim)?;
    let z_w = g.slice(&qkvz_w, 0, 2 * key_dim + value_dim, 2 * key_dim + 2 * value_dim)?;
    let mixed_qkv = linear(g, &hidden, &qkv_w)?;
    let z = linear(g, &hidden, &z_w)?;
    let ba = linear(g, &hidden, &ba_w)?;
    let b = g.slice(&ba, -1, 0, hv)?;
    let a = g.slice(&ba, -1, hv, 2 * hv)?;
    let conv_weights = g.input(&format!("{attn}.conv1d.weight"), Dtype::Bf16, &[shape.conv_width(), taps])?;
    let a_log = g.input(&format!("{attn}.A_log"), Dtype::F32, &[hv])?;
    let dt_bias = g.input(&format!("{attn}.dt_bias"), Dtype::Bf16, &[hv])?;
    let core = gdn_core(g, shape, &mixed_qkv, &a, &b, &conv_weights, &a_log, &dt_bias, pools, pool_offset, plan)?;
    // RMSNormGated (`rms_norm_ref`, norm before the gate): each V-wide head in F32 times the weight times
    // sigmoid(z) (`output_gate_type`), back to BF16.
    let x = g.reshape(&core, &[tokens * hv, d])?;
    let x = g.cast(&x, Dtype::F32)?;
    let square = g.mul(&x, &x)?;
    let total = g.sum(&square, &[-1], true)?;
    let variance = g.scale(&total, 1.0 / d as f32)?;
    let eps = g.constant(Dtype::F32, &[1, 1], config.eps)?;
    let variance = g.add(&variance, &eps)?;
    let inverse = g.unary("rsqrt", &variance)?;
    let normed = g.mul(&x, &inverse)?;
    let norm_w = g.input(&format!("{attn}.norm.weight"), Dtype::Bf16, &[d])?;
    let norm_w = g.cast(&norm_w, Dtype::F32)?;
    let norm_w = g.reshape(&norm_w, &[1, d])?;
    let normed = g.mul(&normed, &norm_w)?;
    // The gate in [T, value_dim] (per-head [T * HV, V] views of the gate measured ~3 ms slower at 8192 rows).
    let normed = g.reshape(&normed, &[tokens, value_dim])?;
    let zf = g.cast(&z, Dtype::F32)?;
    let zf = g.unary("sigmoid", &zf)?;
    let gated = g.mul(&normed, &zf)?;
    let gated = g.cast(&gated, Dtype::Bf16)?;
    let out_w = linear_weight(g, &format!("{attn}.out_proj"), config.hidden, value_dim)?;
    let block = linear(g, &gated, &out_w)?;
    mlp_half(g, config, &block, &attn_residual, &plan.iota)
}

/// Layer IO of a chunk launch: the streams in and out ([T, hc * H] BF16), ping-ponged between launches.
pub fn layer_io(g: &mut Graph, config: &Qwen4Config, tokens: u64) -> Result<(Tensor, Tensor)> {
    Ok((g.input("streams_in", Dtype::Bf16, &[tokens, config.wide()])?, g.input("streams_out", Dtype::Bf16, &[tokens, config.wide()])?))
}

/// Any GDN layer (without the n-gram block) over one sequence's chunk of `tokens` rows; its pool layer is
/// `pool_offset` [1] I32 (`gdn layer * slots`), bound per launch.
pub fn prefill_gdn_graph(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout, tokens: u64) -> Result<()> {
    assert!(tokens % CHUNK == 0, "prefill buckets are multiples of {CHUNK}");
    let (streams_in, streams_out) = layer_io(g, config, tokens)?;
    let plan = Plan::inputs(g, config)?;
    let pool_offset = g.input("pool_offset", Dtype::I32, &[1])?;
    let mut pools = Pools::inputs(g, config, layout)?;
    let out = gdn_layer(g, config, &streams_in, &mut pools, &pool_offset, &plan)?;
    g.cast_into(&out, &streams_out)
}

// ---------------- sparse attention (QSA) ----------------

/// Keys of a prefill whose every row selects every earlier token: the QSA layer attends causally, without selection.
pub const CAUSAL_KEYS: u64 = 2048;
/// Above this many keys the attention gathers each row's selected K/V instead of attending densely with the
/// selection as a mask (`qsa_backend.DENSE_MAX_CONTEXT`).
pub const DENSE_MAX_KEYS: u64 = 16384;
/// Query rows a sparse-gather block takes (`qsa_backend._ROW_BLOCK`).
const ROW_BLOCK: u64 = 256;
/// Bytes of a selection block's [rows, heads, keys] F32 scores (`qsa_backend._SCORE_BYTES`).
const SCORE_BYTES: u64 = 1 << 29;
const MASKED: f32 = -1e30;

/// `QsaSelectParams` (csrc/hpu/flashinfer_gaudi/qsa_select_params.h).
#[repr(C)]
#[derive(Clone, Copy)]
struct SelectParams {
    block_topk: i32,
}

/// Where a QSA layer's chunk attends and writes, shared by its launches.
pub struct AttnPlan {
    /// [T, 1, rotary_dim / 2] BF16 cos and sin of the chunk's tokens (the embed launch writes them).
    pub rope_cos: Tensor,
    pub rope_sin: Tensor,
    /// [3, T] I64 the chunk's M-RoPE positions (the indexer's pending ring keeps them).
    pub positions: Tensor,
    /// [T] I64 KV rows the chunk's tokens are written to (padding: the reserved row 0).
    pub out_cache_loc: Tensor,
    /// [1] I32 cached tokens before the chunk, and the request's length after it.
    pub prefix_len: Tensor,
    pub total_len: Tensor,
    /// [K] I32 the request's cache row of each position 0..K (0 past its length).
    pub key_table: Tensor,
    /// [T] I64 the indexer's pending-ring slot of each token (padding: request 0's ring).
    pub ring_slots: Tensor,
    /// [ratio] I64 the chunk's last `ratio` real rows (repeated when it has fewer): the ring has `ratio` slots a
    /// request, so only these rows' keys survive, and writing just them keeps its duplicates out of one index_copy.
    pub ring_rows: Tensor,
    /// [G] I64 first member row of each group the chunk completes, and its compressed slot (padding: 0, inert).
    pub member_rows: Tensor,
    pub write_locs: Tensor,
}

/// The indexer's pending-ring and compressed-key buffers, bound per launch (one layer's), and the shared RoPE ring.
pub struct IndexBuffers {
    pub key_state: Tensor,
    pub compressed: Tensor,
    pub rope_ring: Tensor,
}

/// Groups a chunk's compression pads to: rows / ratio, plus one a sequence's group its previous chunk left open
/// (`qsa_indexer._PREFILL_EXTRA_GROUPS`).
pub fn compress_groups(config: &Qwen4Config, tokens: u64) -> u64 {
    tokens / config.compress_ratio + 64
}

impl AttnPlan {
    pub fn inputs(g: &mut Graph, config: &Qwen4Config, tokens: u64, keys: u64) -> Result<Self> {
        let half = config.attention.rotary_dim / 2;
        let groups = compress_groups(config, tokens);
        Ok(Self {
            rope_cos: g.input("rope_cos", Dtype::Bf16, &[tokens, 1, half])?,
            rope_sin: g.input("rope_sin", Dtype::Bf16, &[tokens, 1, half])?,
            positions: g.input("positions", Dtype::I64, &[3, tokens])?,
            out_cache_loc: g.input("out_cache_loc", Dtype::I64, &[tokens])?,
            prefix_len: g.input("prefix_len", Dtype::I32, &[1])?,
            total_len: g.input("total_len", Dtype::I32, &[1])?,
            key_table: g.input("key_table", Dtype::I32, &[keys])?,
            ring_slots: g.input("ring_slots", Dtype::I64, &[tokens])?,
            ring_rows: g.input("ring_rows", Dtype::I64, &[config.compress_ratio])?,
            member_rows: g.input("member_rows", Dtype::I64, &[groups])?,
            write_locs: g.input("write_locs", Dtype::I64, &[groups])?,
        })
    }
}

/// The indexer scores from BF16 operands instead of F32 (compile-time env QSA_SCORE_BF16=1): 5-11 ms less a QSA layer
/// at 256K-500K but not bit-identical to the F32 scores (selection near ties moves), so off.
fn score_bf16() -> bool {
    std::env::var("QSA_SCORE_BF16").map(|v| v == "1").unwrap_or(false)
}

/// Timing probes (compile-time env QSA_CUT): 1 = the selection stops after the scores, 2 = after the threshold.
fn qsa_cut() -> u32 {
    std::env::var("QSA_CUT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// The two-level threshold (on unless compile-time env QWEN4_TWO_LEVEL=0, for A/B checks).
fn two_level() -> bool {
    std::env::var("QWEN4_TWO_LEVEL").map(|v| v != "0").unwrap_or(true)
}

/// Groups in a superblock of the two-level threshold.
const SUPERBLOCK: u64 = 16;
/// From this many groups a row (64K tokens) the threshold is found two-level (`two_level_threshold`).
const TWO_LEVEL_MIN_GROUPS: u64 = 16384;

/// The selection of long rows (`qsa_select_threshold` + `qsa_select_emit`'s output) without a full-row pass of
/// per-block work: each row's
/// superblock maxima (its visible groups only), the `block_topk` superblocks with the largest, their groups' scores as
/// a candidate row (`block_topk * SUPERBLOCK` wide) and the bisection over the candidates (the threshold and the
/// count above it), each block above / at it packed as bits, then `qsa_select_emit_sparse`, which reads only the
/// nonzero mask words. Exact: every group at or above the row's
/// block_topk-th largest score lies in a superblock whose maximum is at least that score, and the top `block_topk`
/// superblocks include every superblock above it and enough at it, so the candidates' block_topk-th largest score is
/// the row's, and every block at or above it is a candidate: the masks are packed over the candidates only (taken in
/// index order, so the kept blocks and their order and ties are as before).
#[allow(clippy::too_many_arguments)]
fn two_level_select(
    g: &mut Graph,
    iota: &Tensor,
    scores: &Tensor,
    len: &Tensor,
    pos: &Tensor,
    seq: &Tensor,
    slot_table: &Tensor,
    block_topk: u64,
    params: &SelectParams,
) -> Result<Tensor> {
    let (rows, keys) = (scores.shape[0], scores.shape[1]);
    let superblocks = keys / SUPERBLOCK;
    // Invisible blocks (past the row's complete groups) at -1: below every score (scores are sums of relu, >= 0).
    let columns = g.slice(iota, 0, 0, keys)?;
    let columns = g.reshape(&columns, &[1, keys])?;
    let limit = g.reshape(len, &[rows, 1])?;
    let visible = g.compare("less", &columns, &limit)?; // [rows, keys]
    let hidden = g.constant(Dtype::F32, &[1, 1], -1.0)?;
    let masked = g.where_(&visible, scores, &hidden)?;
    let blocks = g.reshape(&masked, &[rows, superblocks, SUPERBLOCK])?;
    let maxima = g.amax(&blocks, &[-1], false)?; // [rows, superblocks]
    let (_, top) = g.topk(&maxima, block_topk)?; // [rows, block_topk] I32, by maximum
    // The candidate superblocks in index order (ids < 2^24: exact in F32), so the candidates are in block order.
    let ids = g.cast(&top, Dtype::F32)?;
    let ids = g.scale(&ids, -1.0)?;
    let (ids, _) = g.topk(&ids, block_topk)?;
    let ids = g.scale(&ids, -1.0)?;
    let ids = g.cast(&ids, Dtype::I32)?; // [rows, block_topk] ascending
    let base = g.slice(iota, 0, 0, rows)?;
    let base = g.scale_i32(&base, superblocks as i32)?;
    let base = g.reshape(&base, &[rows, 1])?;
    let flat = g.add(&ids, &base)?;
    let flat = g.reshape(&flat, &[rows * block_topk])?;
    let all = g.reshape(&masked, &[rows * superblocks, SUPERBLOCK])?;
    let candidates = g.index_select(&all, 0, &flat)?;
    let width = block_topk * SUPERBLOCK;
    let candidates = g.reshape(&candidates, &[rows, width])?; // -1 for invisible blocks
    let cap = g.constant(Dtype::I32, &[1], width as f32)?;
    let candidate_len = g.minimum(len, &cap)?;
    // Pass 1's bisection needs scores >= 0: invisible candidates as 0 (they only matter when the threshold is 0,
    // which then is the row's as well: a row bisected here has more than block_topk visible blocks).
    let nonnegative = g.unary("relu", &candidates)?;
    let known = g
        .node(
            "flashinfer_gaudi_qsa_select_threshold_gaudi2",
            &[Some(&nonnegative), Some(&candidate_len)],
            &[(Dtype::I32, &[rows, 8 * (width.div_ceil(64) + 1)])],
            Some(params),
        )?
        .remove(0);
    if qsa_cut() == 2 {
        let probe = g.slice(&known, 1, 0, 1)?;
        let zero = g.constant(Dtype::I32, &[rows, 4 * block_topk + 3], 0.0)?;
        return g.mul(&zero, &probe);
    }
    // Each candidate above / at the threshold as a bit, a superblock's 16 to an I32 word, and a word of the nonzero
    // words per 16 (TPC vectors have no lane-to-scalar move, so the emit kernel reads masks the graph packed). Every
    // block at or above the threshold is a candidate, so these are the row's.
    let threshold = g.slice(&known, 1, 0, 1)?;
    let threshold = g.reinterpret(&threshold, Dtype::F32, &[rows, 1])?;
    let mut powers = Vec::new();
    for i in 0..16 {
        powers.push(g.constant(Dtype::F32, &[1], (1u32 << i) as f32)?);
    }
    let refs: Vec<&Tensor> = powers.iter().collect();
    let powers = g.concat(&refs, 0)?;
    let powers = g.reshape(&powers, &[1, 1, 16])?; // F32 1, 2, 4, ...
    let zero3 = g.constant(Dtype::F32, &[1, 1, 1], 0.0)?;
    let pack = |g: &mut Graph, bits: &Tensor, words: u64| -> Result<(Tensor, Tensor)> {
        let bits = g.reshape(bits, &[rows, words, 16])?;
        let x = g.where_(&bits, &powers, &zero3)?;
        let x = g.sum(&x, &[-1], false)?; // [rows, words] F32, exact (< 2^16)
        Ok((g.cast(&x, Dtype::I32)?, x))
    };
    let above = g.compare("greater", &candidates, &threshold)?;
    let at = g.compare("equal", &candidates, &threshold)?;
    let (above_bits, above_f) = pack(g, &above, block_topk)?;
    let (at_bits, at_f) = pack(g, &at, block_topk)?;
    let any = g.add(&above_f, &at_f)?;
    let zero_w = g.constant(Dtype::F32, &[1, 1], 0.0)?;
    let nonzero = g.compare("greater", &any, &zero_w)?;
    let (summary, _) = pack(g, &nonzero, block_topk / 16)?;
    let width_out = 4 * block_topk + 3;
    Ok(g
        .node(
            "flashinfer_gaudi_qsa_select_emit_sparse_gaudi2",
            &[Some(len), Some(pos), Some(seq), Some(&known), Some(&above_bits), Some(&at_bits), Some(&summary), Some(&ids), Some(slot_table)],
            &[(Dtype::I32, &[rows, width_out])],
            Some(params),
        )?
        .remove(0))
}

/// Each row's selection (`qsa_backend._select_prefill`): the top `block_topk` complete groups by indexer score and
/// the open group's tokens, as entries of `slot_table` [1, >= 4 block_topk] I32 (the identity for logical positions,
/// or the request's cache rows), -1 for none: [T, 4 block_topk + 3] I32. `rows_pos` [T] I32 each row's position.
#[allow(clippy::too_many_arguments)]
fn select(
    g: &mut Graph,
    config: &Qwen4Config,
    iota: &Tensor,
    index_q: &Tensor,
    compressed: &Tensor,
    plan: &AttnPlan,
    rows_pos: &Tensor,
    slot_table: &Tensor,
) -> Result<Tensor> {
    let (tokens, heads, dim) = (index_q.shape[0], index_q.shape[1], index_q.shape[2]);
    let keys = plan.key_table.shape[0] / config.compress_ratio;
    let block_topk = config.index_budget / config.compress_ratio;
    // The request's complete groups and each group's compressed slot (its first token's cache row / ratio).
    let total = g.cast(&plan.total_len, Dtype::F32)?;
    let groups = g.scale(&total, 1.0 / config.compress_ratio as f32)?;
    let groups = g.unary("floor", &groups)?; // [1] F32
    let firsts = g.reshape(&plan.key_table, &[keys, config.compress_ratio])?;
    let firsts = g.slice(&firsts, 1, 0, 1)?;
    let firsts = g.reshape(&firsts, &[keys])?;
    let firsts = g.cast(&firsts, Dtype::F32)?;
    let slots = g.scale(&firsts, 1.0 / config.compress_ratio as f32)?;
    let slots = g.unary("floor", &slots)?;
    let column_ids = g.slice(iota, 0, 0, keys)?;
    let column_ids = g.cast(&column_ids, Dtype::F32)?;
    let inside = g.compare("less", &column_ids, &groups)?;
    let zero = g.constant(Dtype::F32, &[1], 0.0)?;
    let slots = g.where_(&inside, &slots, &zero)?;
    let slots = g.cast(&slots, Dtype::I32)?;
    let k = g.index_select(compressed, 0, &slots)?; // [keys, 1, dim]
    let k = g.reshape(&k, &[keys, dim])?;
    let k = if score_bf16() { k } else { g.cast(&k, Dtype::F32)? };
    // A row of position p sees min((p + 1) / ratio, groups) complete groups.
    let visible = g.cast(rows_pos, Dtype::F32)?;
    let one = g.constant(Dtype::F32, &[1], 1.0)?;
    let visible = g.add(&visible, &one)?;
    let visible = g.scale(&visible, 1.0 / config.compress_ratio as f32)?;
    let visible = g.unary("floor", &visible)?;
    let lengths = g.minimum(&visible, &groups)?;
    let lengths = g.cast(&lengths, Dtype::I32)?;
    let one_i = g.constant(Dtype::I32, &[1], 1.0)?;
    let seq_lengths = g.add(rows_pos, &one_i)?;
    let block = (SCORE_BYTES / (keys * heads * 4)).clamp(1, tokens);
    let block = 1u64 << (63 - block.leading_zeros());
    let params = SelectParams { block_topk: block_topk as i32 };
    let width = 4 * block_topk + 3;
    let meta_width = 8 * (keys.div_ceil(64) + 1);
    let mut outs = Vec::new();
    let mut first = 0;
    while first < tokens {
        let rows = block.min(tokens - first);
        let q = g.slice(index_q, 0, first, first + rows)?;
        let q = if score_bf16() { q } else { g.cast(&q, Dtype::F32)? };
        let q = g.reshape(&q, &[rows * heads, dim])?;
        // BF16 operands, F32 products and sums (as the F32 GEMM of the same BF16 values, up to summation order).
        let scores = g.bmm_to(&q, &k, true, Dtype::F32)?; // [rows * heads, keys]
        let scores = g.unary("relu", &scores)?;
        let scores = g.reshape(&scores, &[rows, heads, keys])?;
        let scores = g.sum(&scores, &[1], false)?;
        let len = g.slice(&lengths, 0, first, first + rows)?;
        let pos = g.slice(rows_pos, 0, first, first + rows)?;
        let seq = g.slice(&seq_lengths, 0, first, first + rows)?;
        if qsa_cut() == 1 {
            // Timing probe: the scores only (every row then attends cache row 0).
            let probe = g.sum(&scores, &[-1], true)?;
            let probe = g.cast(&probe, Dtype::I32)?;
            let zero = g.constant(Dtype::I32, &[rows, width], 0.0)?;
            outs.push(g.mul(&zero, &probe)?);
            first += rows;
            continue;
        }
        if keys >= TWO_LEVEL_MIN_GROUPS && two_level() {
            outs.push(two_level_select(g, iota, &scores, &len, &pos, &seq, slot_table, block_topk, &params)?);
            first += rows;
            continue;
        }
        let meta = g
            .node(
                "flashinfer_gaudi_qsa_select_threshold_gaudi2",
                &[Some(&scores), Some(&len)],
                &[(Dtype::I32, &[rows, meta_width])],
                Some(&params),
            )?
            .remove(0);
        outs.push(
            g.node(
                "flashinfer_gaudi_qsa_select_emit_gaudi2",
                &[Some(&scores), Some(&len), Some(&pos), Some(&seq), Some(&meta), Some(slot_table)],
                &[(Dtype::I32, &[rows, width])],
                Some(&params),
            )?
            .remove(0),
        );
        first += rows;
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    if refs.len() == 1 { Ok(outs[0].clone()) } else { g.concat(&refs, 0) }
}

/// Dense attention of the chunk's rows over the request's first K positions (K/V read back from the cache, as
/// stored): `allowed` [T, K] I8 which keys a row attends; a row with none reads key 0 and comes out zero
/// (`qsa_backend._dense_prefill`). q [T, H, D] BF16; returns [T, H * D] BF16.
fn dense_attend(
    g: &mut Graph,
    shape: AttentionShape,
    q: &Tensor,
    k_cache: &KvBuffer,
    v_cache: &KvBuffer,
    key_rows: &Tensor,
    allowed: &Tensor,
    scaling: f32,
) -> Result<Tensor> {
    let (tokens, heads, d) = (q.shape[0], shape.heads, shape.head_dim);
    let (kv_heads, keys) = (shape.kv_heads, key_rows.shape[0]);
    let group = heads / kv_heads;
    let any = g.cast(allowed, Dtype::F32)?;
    let any = g.amax(&any, &[-1], true)?; // [T, 1]
    let zero = g.constant(Dtype::F32, &[1, 1], 0.0)?;
    let empty = g.compare("equal", &any, &zero)?; // [T, 1]
    let first = g.slice(allowed, 1, 0, 1)?;
    let first = g.cast(&first, Dtype::F32)?;
    let empty_f = g.cast(&empty, Dtype::F32)?;
    let first = g.maximum(&first, &empty_f)?;
    let first = g.cast(&first, Dtype::I8)?;
    let rest = g.slice(allowed, 1, 1, keys)?;
    let mask = g.concat(&[&first, &rest], 1)?;
    let mask = g.reshape(&mask, &[1, 1, tokens, keys])?;
    let qh = g.permute(q, &[1, 0, 2])?;
    let qh = g.reshape(&qh, &[1, heads, tokens, d])?;
    let read = |g: &mut Graph, cache: &KvBuffer| -> Result<Tensor> {
        let x = cache.read(g, key_rows, Dtype::Bf16)?; // [K, KVH, D]
        let x = g.permute(&x, &[1, 0, 2])?;
        let x = g.reshape(&x, &[kv_heads, 1, keys, d])?;
        let x = g.expand(&x, &[kv_heads, group, keys, d])?;
        g.reshape(&x, &[1, heads, keys, d])
    };
    let keys_t = read(g, k_cache)?;
    let values = read(g, v_cache)?;
    let out = g.sdpa_with(&qh, &keys_t, &values, Some(&mask), scaling, SdpaOptions::default())?;
    let out = g.permute(&out, &[0, 2, 1, 3])?;
    let out = g.reshape(&out, &[tokens, heads * d])?;
    let keep = g.unary("not", &empty)?;
    let keep = g.cast(&keep, Dtype::Bf16)?;
    g.mul(&out, &keep)
}

/// Opt-in (compile-time env `QWEN4_SPARSE_FP8=1`): prefill sparse attention on the FP8 cache bytes. About 45% off the
/// gathered attention (47.5 -> 27.6 ms a layer at 8192 rows) but only ~7% end to end at 30K, and the queries and
/// softmax numerators in FP8 flip borderline greedy tokens (facts12k), so it is off.
fn sparse_fp8() -> bool {
    std::env::var("QWEN4_SPARSE_FP8").map(|v| v == "1").unwrap_or(false)
}

/// `sparse_attend` alone: q [T, H, D] and slots [T, W] in, [T, H * D] out.
pub fn probe_sparse_graph(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout, tokens: u64) -> Result<()> {
    let attention = config.attention;
    let width = 4 * (config.index_budget / config.compress_ratio) + 3;
    let decode_layout = super::qwen::DecodeLayout {
        layers_prefix: String::new(),
        embed: String::new(),
        final_norm: String::new(),
        kv_rows: layout.kv_rows,
        kv_dtype: layout.kv_dtype,
        slots: layout.slots,
        spec_slots: 0,
        max_positions: layout.max_positions,
    };
    let k_cache = KvBuffer::input(g, "k_cache", &decode_layout, attention)?;
    let v_cache = KvBuffer::input(g, "v_cache", &decode_layout, attention)?;
    let q = g.input("q", Dtype::Bf16, &[tokens, attention.heads, attention.head_dim])?;
    let slots = g.input("slots", Dtype::I32, &[tokens, width])?;
    let out = sparse_attend(g, attention, &q, &k_cache, &v_cache, &slots, 0.0625, sparse_fp8())?;
    let x_out = g.input("x_out", Dtype::Bf16, &[tokens, attention.heads * attention.head_dim])?;
    g.cast_into(&out, &x_out)
}

/// Each row over its selected cache rows `slots` [T, W] I32 (-1: none), gathered a block of rows at a time
/// (`qsa_backend.sparse_attend`): q [T, H, D]; returns [T, H * D] BF16.
pub fn sparse_attend(
    g: &mut Graph,
    shape: AttentionShape,
    q: &Tensor,
    k_cache: &KvBuffer,
    v_cache: &KvBuffer,
    slots: &Tensor,
    scaling: f32,
    fp8: bool,
) -> Result<Tensor> {
    let (tokens, heads, d) = (q.shape[0], shape.heads, shape.head_dim);
    let (kv_heads, width) = (shape.kv_heads, slots.shape[1]);
    let group = heads / kv_heads;
    let mut outs = Vec::new();
    let mut first = 0;
    while first < tokens {
        let rows = ROW_BLOCK.min(tokens - first);
        let block = g.slice(slots, 0, first, first + rows)?;
        let zero = g.constant(Dtype::I32, &[1, 1], 0.0)?;
        let valid = g.compare("greater_equal", &block, &zero)?; // [rows, W]
        let index = g.maximum(&block, &zero)?;
        let index = g.reshape(&index, &[rows * width])?;
        if k_cache.fp8 && fp8 {
            // FP8 cache bytes straight into FP8 GEMMs (no BF16 copy of the gathered K/V): the queries quantized per
            // row, the softmax numerators as FP8 at x128 (the row peak is 128), both products accumulated in F32.
            let gather = |g: &mut Graph, cache: &KvBuffer| -> Result<Tensor> {
                let x = g.index_select(&cache.tensor, 0, &index)?; // [rows * W, KVH, D / 2] FP8 pairs
                let x = g.reshape(&x, &[rows, width, kv_heads, d / 2])?;
                let x = g.permute(&x, &[0, 2, 1, 3])?;
                g.reinterpret(&x, Dtype::Fp8, &[rows, kv_heads, width, d])
            };
            let keys = gather(g, k_cache)?;
            let values = gather(g, v_cache)?;
            let qb = g.slice(q, 0, first, first + rows)?;
            let qb = g.reshape(&qb, &[rows, kv_heads, group, d])?;
            let (q8, q_scale) = quantize_rows(g, &qb)?; // scale [rows, KVH, group, 1]
            let scores = g.fp8_bmm_to(&q8, &keys, true, Dtype::F32)?; // [rows, KVH, group, W]
            let q_scale = g.scale(&q_scale, scaling)?;
            let scores = g.mul(&scores, &q_scale)?;
            let hidden = g.unary("not", &valid)?;
            let hidden = g.reshape(&hidden, &[rows, 1, 1, width])?;
            let scores = g.masked_fill(&scores, &hidden, MASKED)?;
            let peak = g.amax(&scores, &[-1], true)?;
            let shifted = g.sub(&scores, &peak)?;
            let exp = g.unary("exp", &shifted)?;
            let total = g.sum(&exp, &[-1], true)?;
            let lift = g.constant(Dtype::F32, &[1], 128.0)?;
            let p8 = g.convert_to_fp8(&exp, &lift)?;
            let out = g.fp8_bmm_to(&p8, &values, false, Dtype::F32)?; // [rows, KVH, group, D]
            let any = g.cast(&valid, Dtype::F32)?;
            let any = g.amax(&any, &[-1], true)?;
            let any = g.reshape(&any, &[rows, 1, 1, 1])?;
            let total = g.scale(&total, 128.0)?;
            let norm = g.div(&any, &total)?;
            let out = g.mul(&out, &norm)?;
            let out = g.cast(&out, Dtype::Bf16)?;
            outs.push(g.reshape(&out, &[rows, heads * d])?);
            first += rows;
            continue;
        }
        let gather = |g: &mut Graph, cache: &KvBuffer| -> Result<Tensor> {
            let x = cache.read(g, &index, Dtype::Bf16)?; // [rows * W, KVH, D]
            let x = g.reshape(&x, &[rows, width, kv_heads, d])?;
            g.permute(&x, &[0, 2, 1, 3]) // [rows, KVH, W, D]
        };
        let keys = gather(g, k_cache)?;
        let values = gather(g, v_cache)?;
        let qb = g.slice(q, 0, first, first + rows)?;
        let qb = g.reshape(&qb, &[rows, kv_heads, group, d])?;
        let scores = g.bmm_to(&qb, &keys, true, Dtype::F32)?; // [rows, KVH, group, W]
        let scores = g.scale(&scores, scaling)?;
        let hidden = g.unary("not", &valid)?;
        let hidden = g.reshape(&hidden, &[rows, 1, 1, width])?;
        let scores = g.masked_fill(&scores, &hidden, MASKED)?;
        let peak = g.amax(&scores, &[-1], true)?;
        let shifted = g.sub(&scores, &peak)?;
        let exp = g.unary("exp", &shifted)?;
        let total = g.sum(&exp, &[-1], true)?;
        let probs = g.div(&exp, &total)?;
        let any = g.cast(&valid, Dtype::F32)?;
        let any = g.amax(&any, &[-1], true)?;
        let any = g.reshape(&any, &[rows, 1, 1, 1])?;
        let probs = g.mul(&probs, &any)?;
        let probs = g.cast(&probs, Dtype::Bf16)?;
        let out = g.bmm_to(&probs, &values, false, Dtype::F32)?; // [rows, KVH, group, D]
        let out = g.cast(&out, Dtype::Bf16)?;
        outs.push(g.reshape(&out, &[rows, heads * d])?);
        first += rows;
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    if refs.len() == 1 { Ok(outs[0].clone()) } else { g.concat(&refs, 0) }
}

/// A QSA (full-attention) decoder layer over one sequence's chunk of T rows whose request is at most K = `keys`
/// positions long (with this chunk): mix, q/k/v (Gemma norms, M-RoPE), the indexer's queries and the pending ring /
/// compressed keys it writes, the K/V write, the attention (causal at `CAUSAL_KEYS`; else the indexer's selection,
/// dense up to `DENSE_MAX_KEYS`, gathered past it), the output gate and projection, and the MLP half.
#[allow(clippy::too_many_arguments)]
pub fn qsa_layer(
    g: &mut Graph,
    config: &Qwen4Config,
    streams: &Tensor,
    k_cache: &KvBuffer,
    v_cache: &KvBuffer,
    index: &mut IndexBuffers,
    plan: &Plan,
    attn: &AttnPlan,
) -> Result<Tensor> {
    let shape = config.attention;
    let (heads, kv_heads, d) = (shape.heads, shape.kv_heads, shape.head_dim);
    let (ih, id, ratio) = (config.index_heads, config.index_dim, config.compress_ratio);
    let tokens = streams.shape[0];
    let keys = attn.key_table.shape[0];
    let (hidden, attn_residual) = hc_mix(g, config, &format!("{LAYER}.attn_hyper_connection"), streams, true)?;
    let (q_size, kv_size) = (heads * d, kv_heads * d);
    let qkv_w = linear_weight(g, &format!("{LAYER}.qkv_proj"), 2 * q_size + 2 * kv_size, config.hidden)?;
    let qkv = linear(g, &hidden, &qkv_w)?;
    let q_gate = g.slice(&qkv, -1, 0, 2 * q_size)?;
    let q_gate = g.reshape(&q_gate, &[tokens, heads, 2 * d])?;
    let q = g.slice(&q_gate, -1, 0, d)?;
    let gate = g.slice(&q_gate, -1, d, 2 * d)?;
    let k = g.slice(&qkv, -1, 2 * q_size, 2 * q_size + kv_size)?;
    let k = g.reshape(&k, &[tokens, kv_heads, d])?;
    let v = g.slice(&qkv, -1, 2 * q_size + kv_size, 2 * q_size + 2 * kv_size)?;
    let v = g.reshape(&v, &[tokens, kv_heads, d])?;
    let q_norm = g.input(&format!("{LAYER}.q_norm.weight"), Dtype::Bf16, &[d])?;
    let k_norm = g.input(&format!("{LAYER}.k_norm.weight"), Dtype::Bf16, &[d])?;
    let q = gemma_norm(g, &q, &q_norm, config.eps)?;
    let k = gemma_norm(g, &k, &k_norm, config.eps)?;
    let q = rotate(g, &q, &attn.rope_cos, &attn.rope_sin, shape.rotary_dim)?;
    let k = rotate(g, &k, &attn.rope_cos, &attn.rope_sin, shape.rotary_dim)?;

    // The indexer: queries normed and rotated; raw token keys into the pending ring with their positions; each
    // completed group's mean key normed and rotated to its first member's position into the compressed buffer.
    let indexer = format!("{LAYER}.indexer");
    let iqk_w = linear_weight(g, &format!("{indexer}.index_qk_proj"), (ih + 1) * id, config.hidden)?;
    let iqk = linear(g, &hidden, &iqk_w)?;
    let index_q = g.slice(&iqk, -1, 0, ih * id)?;
    let index_q = g.reshape(&index_q, &[tokens, ih, id])?;
    let iq_norm = g.input(&format!("{indexer}.q_layernorm.weight"), Dtype::Bf16, &[id])?;
    let index_q = gemma_norm(g, &index_q, &iq_norm, config.eps)?;
    let index_q = rotate(g, &index_q, &attn.rope_cos, &attn.rope_sin, shape.rotary_dim)?;
    let token_k = g.slice(&iqk, -1, ih * id, (ih + 1) * id)?;
    let token_k = g.reshape(&token_k, &[tokens, 1, id])?;
    let ring_slots = g.index_select(&attn.ring_slots, 0, &attn.ring_rows)?; // [ratio]
    let ring_k = g.index_select(&token_k, 0, &attn.ring_rows)?;
    let ring_k = g.cast(&ring_k, index.key_state.dtype)?;
    index.key_state = g.index_copy_(&index.key_state, 0, &ring_slots, &ring_k)?;
    // The ring's I64 positions move as I32 pairs (Gaudi has no I64 index_copy): the ring is bound as [rows, 6] I32.
    let ring_pos = g.permute(&attn.positions, &[1, 0])?; // [T, 3] I64
    let ring_pos = g.reinterpret(&ring_pos, Dtype::I32, &[tokens, 6])?;
    let ring_pos = g.index_select(&ring_pos, 0, &attn.ring_rows)?;
    index.rope_ring = g.index_copy_(&index.rope_ring, 0, &ring_slots, &ring_pos)?;
    let groups = attn.member_rows.shape[0];
    // Index arithmetic in I32 (Gaudi has no I64 add/min kernels).
    let offsets = g.slice(&plan.iota, 0, 0, ratio)?;
    let offsets = g.reshape(&offsets, &[1, ratio])?;
    let member_rows = g.cast(&attn.member_rows, Dtype::I32)?;
    let members = g.reshape(&member_rows, &[groups, 1])?;
    let members = g.add(&members, &offsets)?;
    let last = g.constant(Dtype::I32, &[1, 1], (tokens - 1) as f32)?;
    let members = g.minimum(&members, &last)?;
    let members = g.reshape(&members, &[groups * ratio])?;
    let grouped = g.index_select(&token_k, 0, &members)?;
    let grouped = g.reshape(&grouped, &[groups, ratio, 1, id])?;
    let grouped = g.cast(&grouped, Dtype::F32)?;
    let pooled = g.sum(&grouped, &[1], false)?;
    let pooled = g.scale(&pooled, 1.0 / ratio as f32)?;
    let pooled = g.cast(&pooled, Dtype::Bf16)?; // [G, 1, id]
    let ik_norm = g.input(&format!("{indexer}.k_layernorm.weight"), Dtype::Bf16, &[id])?;
    let pooled = gemma_norm(g, &pooled, &ik_norm, config.eps)?;
    let group_cos = g.index_select(&attn.rope_cos, 0, &member_rows)?;
    let group_sin = g.index_select(&attn.rope_sin, 0, &member_rows)?;
    let pooled = rotate(g, &pooled, &group_cos, &group_sin, shape.rotary_dim)?;
    let pooled = g.cast(&pooled, index.compressed.dtype)?;
    index.compressed = g.index_copy_(&index.compressed, 0, &attn.write_locs, &pooled)?;

    // K/V written as the cache stores them; the attention reads them back from it.
    let k_cache = k_cache.write(g, &attn.out_cache_loc, &k)?;
    let v_cache = v_cache.write(g, &attn.out_cache_loc, &v)?;
    let rows = g.slice(&plan.iota, 0, 0, tokens)?;
    let rows_pos = g.add(&rows, &attn.prefix_len)?; // [T] I32
    let scaling = (d as f32).powf(-0.5);
    let attended = if keys <= CAUSAL_KEYS {
        let columns = g.slice(&plan.iota, 0, 0, keys)?;
        let columns = g.reshape(&columns, &[1, keys])?;
        let pos = g.reshape(&rows_pos, &[tokens, 1])?;
        let causal = g.compare("less_equal", &columns, &pos)?;
        let total = g.reshape(&attn.total_len, &[1, 1])?;
        let inside = g.compare("less", &columns, &total)?;
        let allowed = g.and(&causal, &inside)?;
        dense_attend(g, shape, &q, &k_cache, &v_cache, &attn.key_table, &allowed, scaling)?
    } else if keys <= DENSE_MAX_KEYS {
        let identity = g.slice(&plan.iota, 0, 0, keys)?;
        let identity = g.reshape(&identity, &[1, keys])?;
        let selected = select(g, config, &plan.iota, &index_q, &index.compressed, attn, &rows_pos, &identity)?;
        // The kept groups (column 4j holds group j's first position, -1 for none) marked on [T, K / 4 + 1] (-1 into
        // the extra column) and expanded to their 4 positions; the open group's positions (from the row's last
        // complete group boundary to the row itself) by arithmetic. Marking positions on [T, K + 1] instead cost ~9 ms
        // at 8192 rows and 8192 keys.
        let groups = keys / ratio;
        let width = selected.shape[1] - 3;
        let kept = g.slice(&selected, 1, 0, width)?;
        let kept = g.reshape(&kept, &[tokens, width / 4, 4])?;
        let kept = g.slice(&kept, 2, 0, 1)?;
        let kept = g.reshape(&kept, &[tokens, width / 4])?;
        let zero = g.constant(Dtype::I32, &[1, 1], 0.0)?;
        let none = g.compare("less", &kept, &zero)?;
        let kept_f = g.cast(&kept, Dtype::F32)?;
        let kept_f = g.scale(&kept_f, 1.0 / ratio as f32)?;
        let kept_g = g.cast(&kept_f, Dtype::I32)?;
        let extra = g.constant(Dtype::I32, &[1, 1], groups as f32)?;
        let target = g.where_(&none, &extra, &kept_g)?;
        let base = g.constant(Dtype::F32, &[tokens, groups + 1], 0.0)?;
        let ones = g.constant(Dtype::F32, &[tokens, width / 4], 1.0)?;
        let marked = g.scatter_dim(&base, 1, &target, &ones)?;
        let marked = g.slice(&marked, 1, 0, groups)?;
        let half = g.constant(Dtype::F32, &[1, 1], 0.5)?;
        let picked = g.compare("greater", &marked, &half)?; // [T, G]
        let picked = g.reshape(&picked, &[tokens, groups, 1])?;
        let picked = g.expand(&picked, &[tokens, groups, ratio])?;
        let picked = g.reshape(&picked, &[tokens, keys])?;
        let pos = g.reshape(&rows_pos, &[tokens, 1])?;
        let one = g.constant(Dtype::I32, &[1, 1], 1.0)?;
        let visible = g.add(&pos, &one)?;
        let visible = g.cast(&visible, Dtype::F32)?;
        let tail = g.scale(&visible, 1.0 / ratio as f32)?;
        let tail = g.unary("floor", &tail)?;
        let tail = g.scale(&tail, ratio as f32)?;
        let tail = g.cast(&tail, Dtype::I32)?; // [T, 1] the open group's first position
        let cols = g.slice(&plan.iota, 0, 0, keys)?;
        let cols = g.reshape(&cols, &[1, keys])?;
        let after_tail = g.compare("greater_equal", &cols, &tail)?;
        let upto = g.compare("less_equal", &cols, &pos)?;
        let open = g.and(&after_tail, &upto)?;
        let picked = g.cast(&picked, Dtype::F32)?;
        let open = g.cast(&open, Dtype::F32)?;
        let any = g.maximum(&picked, &open)?;
        let picked = g.compare("greater", &any, &half)?;
        let columns = g.slice(&plan.iota, 0, 0, keys)?;
        let columns = g.reshape(&columns, &[1, keys])?;
        let total = g.reshape(&attn.total_len, &[1, 1])?;
        let inside = g.compare("less", &columns, &total)?;
        let allowed = g.and(&picked, &inside)?;
        dense_attend(g, shape, &q, &k_cache, &v_cache, &attn.key_table, &allowed, scaling)?
    } else {
        let table = g.reshape(&attn.key_table, &[1, keys])?;
        let slots = select(g, config, &plan.iota, &index_q, &index.compressed, attn, &rows_pos, &table)?;
        sparse_attend(g, shape, &q, &k_cache, &v_cache, &slots, scaling, sparse_fp8())?
    };
    let gate = g.reshape(&gate, &[tokens, heads * d])?;
    let gate = g.unary("sigmoid", &gate)?;
    let attended = g.mul(&attended, &gate)?;
    let o_w = linear_weight(g, &format!("{LAYER}.o_proj"), config.hidden, q_size)?;
    let block = linear(g, &attended, &o_w)?;
    mlp_half(g, config, &block, &attn_residual, &plan.iota)
}

/// Any QSA layer over one sequence's chunk of `tokens` rows of a request at most `keys` positions long; its KV
/// buffers and indexer buffers are bound per launch.
pub fn prefill_qsa_graph(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout, tokens: u64, keys: u64) -> Result<()> {
    let (streams_in, streams_out) = layer_io(g, config, tokens)?;
    let plan = Plan::inputs(g, config)?;
    let attn = AttnPlan::inputs(g, config, tokens, keys)?;
    let attention = config.attention;
    let decode_layout = super::qwen::DecodeLayout {
        layers_prefix: String::new(),
        embed: String::new(),
        final_norm: String::new(),
        kv_rows: layout.kv_rows,
        kv_dtype: layout.kv_dtype,
        slots: layout.slots,
        spec_slots: 0,
        max_positions: layout.max_positions,
    };
    let k_cache = KvBuffer::input(g, "k_cache", &decode_layout, attention)?;
    let v_cache = KvBuffer::input(g, "v_cache", &decode_layout, attention)?;
    let mut index = IndexBuffers {
        key_state: g.input("key_state", Dtype::Bf16, &[layout.ring_rows, 1, config.index_dim])?,
        compressed: g.input("compressed_keys", Dtype::Bf16, &[layout.compressed_rows, 1, config.index_dim])?,
        rope_ring: g.input("rope_ring", Dtype::I32, &[layout.ring_rows, 6])?,
    };
    let out = qsa_layer(g, config, &streams_in, &k_cache, &v_cache, &mut index, &plan, &attn)?;
    g.cast_into(&out, &streams_out)
}

// ---------------- the n-gram (PLE) block ----------------

/// What the PLE block of a chunk reads besides the model's tensors: the chunk's n-gram embeddings (gathered on the
/// host from the offloaded table, `Qwen4ExpNGramEmbedding`), and its short-conv state's slot and rows.
pub struct PlePlan {
    /// [T, ple_dim] BF16.
    pub embeddings: Tensor,
    /// [1] I32 the sequence's short-conv state slot.
    pub state_slot: Tensor,
    /// [state_len] I64 rows n.. of [state; tokens]: the state after the chunk's last real token.
    pub state_tail: Tensor,
    /// [1] I32 the prefix cache's slot for the tracked state (slot 0 when none), and [state_len] I64 its rows.
    pub track_slot: Tensor,
    pub track_rows: Tensor,
}

impl PlePlan {
    pub fn inputs(g: &mut Graph, config: &Qwen4Config, tokens: u64) -> Result<Self> {
        let state = (config.ple_taps - 1) * config.ngram;
        Ok(Self {
            embeddings: g.input("ple_embeddings", Dtype::Bf16, &[tokens, config.ple_dim])?,
            state_slot: g.input("ple_state_slot", Dtype::I32, &[1])?,
            state_tail: g.input("ple_state_tail", Dtype::I64, &[state])?,
            track_slot: g.input("ple_track_slot", Dtype::I32, &[1])?,
            track_rows: g.input("ple_track_rows", Dtype::I64, &[state])?,
        })
    }
}

/// `Qwen4ExpPLELayer.forward` for one sequence's prefill chunk: the streams plus the block's output. The conv is
/// depthwise over the streams' channels with dilation `ngram` and `ple_taps` taps, over [state (channel-major in its
/// pool [slots, C, state_len]); the chunk's rows].
pub fn ple_block(g: &mut Graph, config: &Qwen4Config, streams: &Tensor, ple: &PlePlan, pool: &mut Tensor, plan: &Plan) -> Result<Tensor> {
    let (tokens, h, hc) = (streams.shape[0], config.hidden, config.hc_count);
    let channels = hc * h;
    let (taps, dilation) = (config.ple_taps, config.ngram);
    let state_len = (taps - 1) * dilation;
    let prefix = format!("{LAYER}.ple");
    let key_w = linear_weight(g, &format!("{prefix}.key_proj"), channels, config.ple_dim)?;
    let value_w = linear_weight(g, &format!("{prefix}.value_proj"), h, config.ple_dim)?;
    let key = linear(g, &ple.embeddings, &key_w)?;
    let value = linear(g, &ple.embeddings, &value_w)?;
    let norm = |g: &mut Graph, name: &str, x: &Tensor| -> Result<Tensor> {
        let w = g.input(&format!("{prefix}.{name}.weight"), Dtype::Bf16, &[channels])?;
        grouped_norm(g, x, &w, h, config.eps)
    };
    let key_n = norm(g, "norm_key", &key)?;
    let query_n = norm(g, "norm_query", streams)?;
    let key_n = g.reshape(&key_n, &[tokens, hc, h])?;
    let query_n = g.reshape(&query_n, &[tokens, hc, h])?;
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
    let gate = g.unary("sigmoid", &gate)?; // [T, hc, 1]
    let value = g.reshape(&value, &[tokens, 1, h])?;
    let gated = g.mul(&gate, &value)?; // [T, hc, H]
    let gated = g.reshape(&gated, &[tokens, channels])?;
    let gated_n = norm(g, "norm_conv", &gated)?;

    let slot = g.cast(&ple.state_slot, Dtype::I64)?;
    let state = g.index_select(pool, 0, &slot)?; // [1, C, S]
    let state = g.reshape(&state, &[channels, state_len])?;
    let state = g.permute(&state, &[1, 0])?; // [S, C]
    let state = g.cast(&state, Dtype::Bf16)?;
    let rows = g.concat(&[&state, &gated_n], 0)?; // [S + T, C]
    let weight = g.input(&format!("{prefix}.conv1d.weight"), Dtype::Bf16, &[channels, taps])?;
    let mut conv: Option<Tensor> = None;
    for tap in 0..taps {
        let window = g.slice(&rows, 0, tap * dilation, tap * dilation + tokens)?;
        let w = g.slice(&weight, 1, tap, tap + 1)?;
        let w = g.permute(&w, &[1, 0])?;
        let term = g.mul(&window, &w)?;
        let term = g.cast(&term, Dtype::F32)?;
        conv = Some(match conv {
            None => term,
            Some(sum) => g.add(&sum, &term)?,
        });
    }
    let conv = g.cast(&conv.unwrap(), Dtype::Bf16)?;
    let conv = g.unary("silu", &conv)?;
    let out = g.add(&gated, &conv)?;
    let valid = plan.valid(g, tokens)?;
    let valid = g.reshape(&valid, &[tokens, 1])?;
    let valid = g.cast(&valid, Dtype::Bf16)?;
    let out = g.mul(&out, &valid)?;
    // The state after the chunk, and the prefix cache's tracked one.
    let write = |g: &mut Graph, pool: &Tensor, rows_at: &Tensor, slot: &Tensor| -> Result<Tensor> {
        let next = g.index_select(&rows, 0, rows_at)?; // [S, C]
        let next = g.permute(&next, &[1, 0])?;
        let next = g.cast(&next, pool.dtype)?;
        let next = g.reshape(&next, &[1, channels, state_len])?;
        let slot = g.cast(slot, Dtype::I64)?;
        g.index_copy_(pool, 0, &slot, &next)
    };
    *pool = write(g, pool, &ple.state_tail, &ple.state_slot)?;
    *pool = write(g, pool, &ple.track_rows, &ple.track_slot)?;
    g.add(streams, &out)
}

/// The GDN layer that carries the n-gram block: its streams plus the block, then the GDN layer.
pub fn prefill_gdn_ple_graph(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout, tokens: u64) -> Result<()> {
    let (streams_in, streams_out) = layer_io(g, config, tokens)?;
    let plan = Plan::inputs(g, config)?;
    let ple = PlePlan::inputs(g, config, tokens)?;
    let state_len = (config.ple_taps - 1) * config.ngram;
    let mut ple_pool = g.input("ple_conv_pool", Dtype::Bf16, &[layout.slots, config.wide(), state_len])?;
    let pool_offset = g.input("pool_offset", Dtype::I32, &[1])?;
    let mut pools = Pools::inputs(g, config, layout)?;
    let streams = ple_block(g, config, &streams_in, &ple, &mut ple_pool, &plan)?;
    let out = gdn_layer(g, config, &streams, &mut pools, &pool_offset, &plan)?;
    g.cast_into(&out, &streams_out)
}

// ---------------- embed and final mix ----------------

/// The chunk's embeddings widened to the streams, and the cos/sin of its M-RoPE positions every QSA layer reads:
/// `input_ids` [T] I64, `positions` [3, T] I64 -> `streams_out` [T, hc * H], `rope_cos` / `rope_sin` [T, 1, r / 2].
pub fn embed_graph(g: &mut Graph, config: &Qwen4Config, layout: &Qwen4Layout, tokens: u64) -> Result<()> {
    let ids = g.input("input_ids", Dtype::I64, &[tokens])?;
    let table = g.input("embed_tokens.weight", Dtype::Bf16, &[config.vocab, config.hidden])?;
    let embedded = g.index_select(&table, 0, &ids)?;
    // Rows whose embedding the host gives (`embeds_mask` 1: a chunk with image features, the multimodal routine's
    // merged input embeddings) instead of the table's.
    let given = g.input("embeds_override", Dtype::Bf16, &[tokens, config.hidden])?;
    let mask = g.input("embeds_mask", Dtype::I8, &[tokens, 1])?;
    let embedded = g.where_(&mask, &given, &embedded)?;
    let copies: Vec<&Tensor> = std::iter::repeat_n(&embedded, config.hc_count as usize).collect();
    let streams = g.concat(&copies, -1)?;
    let streams_out = g.input("streams_out", Dtype::Bf16, &[tokens, config.wide()])?;
    g.cast_into(&streams, &streams_out)?;
    let attention = config.attention;
    let half = attention.rotary_dim / 2;
    let positions = g.input("positions", Dtype::I64, &[3, tokens])?;
    let positions = g.reshape(&positions, &[3 * tokens])?;
    let select = g.input("mrope_select", Dtype::I64, &[half])?;
    let cache = g.input("cos_sin_cache", Dtype::Bf16, &[layout.max_positions, attention.rotary_dim])?;
    let (cos, sin) = super::qwen::mrope_cos_sin(g, attention, &cache, &select, &positions, tokens)?;
    let rope_cos = g.input("rope_cos", Dtype::Bf16, &[tokens, 1, half])?;
    let rope_sin = g.input("rope_sin", Dtype::Bf16, &[tokens, 1, half])?;
    g.cast_into(&cos, &rope_cos)?;
    g.cast_into(&sin, &rope_sin)
}

/// The model's final mix of the streams (`hyper_connection_mixer.mix`, no inject gate): `hidden_out` [T, H].
pub fn final_graph(g: &mut Graph, config: &Qwen4Config, tokens: u64) -> Result<()> {
    let streams = g.input("streams_in", Dtype::Bf16, &[tokens, config.wide()])?;
    let (hidden, _) = hc_mix(g, config, "hyper_connection_mixer", &streams, false)?;
    let out = g.input("hidden_out", Dtype::Bf16, &[tokens, config.hidden])?;
    g.cast_into(&hidden, &out)
}

// ---------------- probes (component checks against the PyTorch modules) ----------------

/// A layer's attention hyper-connection mix alone: `streams_in` -> `mixed_out` [T, H], `inject_out` [T, hc].
pub fn probe_mix_graph(g: &mut Graph, config: &Qwen4Config, tokens: u64) -> Result<()> {
    let streams = g.input("streams_in", Dtype::Bf16, &[tokens, config.wide()])?;
    let (mixed, residual) = hc_mix(g, config, &format!("{LAYER}.attn_hyper_connection"), &streams, true)?;
    let mixed_out = g.input("mixed_out", Dtype::Bf16, &[tokens, config.hidden])?;
    g.cast_into(&mixed, &mixed_out)?;
    let inject_out = g.input("inject_out", Dtype::Bf16, &[tokens, config.hc_count])?;
    g.cast_into(residual.inject.as_ref().unwrap(), &inject_out)
}

/// A layer's MoE block alone: `x_in` [T, H] -> `x_out` [T, H].
pub fn probe_moe_graph(g: &mut Graph, config: &Qwen4Config, tokens: u64) -> Result<()> {
    let x = g.input("x_in", Dtype::Bf16, &[tokens, config.hidden])?;
    let iota = g.input("iota", Dtype::I32, &[IOTA])?;
    let out = moe_block(g, config, &format!("{LAYER}.mlp"), &x, &iota)?;
    let x_out = g.input("x_out", Dtype::Bf16, &[tokens, config.hidden])?;
    g.cast_into(&out, &x_out)
}
