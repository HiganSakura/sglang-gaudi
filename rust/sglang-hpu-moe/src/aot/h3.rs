//! One MiniMax-H3 DiT block (`multimodal_gen/runtime/models/dits/minimax_h3.py`, `MiniMaxH3DiTBlock.forward` on its
//! non-CUDA path), op for op: the AdaLN projection of the timestep embeddings, RMSNorm -> indexed scale/shift ->
//! fused QKV -> per-head q/k RMSNorm -> NeoX RoPE on the first `rope_dim` dims -> non-causal attention over the live
//! prefix -> out projection -> indexed gated residual, then RMSNorm -> scale/shift -> SwiGLU MLP -> gated residual.
//! Weights bind as `layer.<parameter path>` of the block; with `fp8` the linears take FP8 weights with per-channel
//! scales and per-row dynamic activation scales (`linear_fp8_online`), norms, RoPE and attention stay BF16/FP32.
//!
//! With tensor parallelism a block is recipes over one rank's shards, as sglang's TP shards them: the AdaLN
//! projection's column shard (`h3_adaln_graph`, all-gathered across ranks by the caller), then attention to the
//! row-parallel out projection's partial sum (`h3_attention_graph`), the gated residual and the MLP to fc2's partial
//! sum a row half at a time (`h3_mlp_graph`), and the last gated residual (`h3_finish_graph`). The caller all-reduces
//! the partial sums in row halves, the second attention half and the first MLP half's while an MLP half computes.

use super::ops::{Dtype, Graph, Tensor};
use super::qwen::{fp8_linear, fp8_weights, rotate};
use crate::synapse::{ffi, Result};

/// Rows a packed sequence is padded to (`MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT`).
pub const ROW_ALIGNMENT: u64 = 64;
/// Trailing keys of a bucket the attention masks against the live length: a bucket of R rows takes R - KEY_TAIL < live
/// <= R. Arbitrary: covers a 64-row padding plus ~576 tokens of prompt-length spread a bucket.
pub const KEY_TAIL: u64 = 640;
/// AdaLN tables a timestep embedding projects to: visual, text, audio (`MINIMAX_H3_ADALN_MODALITY_NUM`).
pub const MODALITIES: u64 = 3;
/// shift, scale and gate for attention and for the MLP.
const ADALN_CHUNKS: u64 = 6;

#[derive(Clone, Copy, Debug)]
pub struct H3Config {
    pub hidden: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub ffn: u64,
    /// The timestep embedding width the AdaLN projection takes.
    pub time_embed_dim: u64,
    /// Head dims RoPE rotates (6 x `rope_inv_freq_len`: t, h, w frequencies as cos and sin).
    pub rope_dim: u64,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
}

impl H3Config {
    /// From the checkpoint's `transformer/config.json` (the Diffusers names or the native ones,
    /// `MiniMaxH3DiTConfig.update_model_arch`).
    pub fn from_json(text: &str) -> std::result::Result<Self, String> {
        let c: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let num = |keys: &[&str]| -> std::result::Result<u64, String> {
            keys.iter().find_map(|k| c[*k].as_u64()).ok_or_else(|| format!("config.json has no integer {}", keys.join(" / ")))
        };
        let eps = |keys: &[&str]| -> std::result::Result<f32, String> {
            keys.iter().find_map(|k| c[*k].as_f64()).map(|v| v as f32).ok_or_else(|| format!("config.json has no {}", keys.join(" / ")))
        };
        let heads = num(&["num_attention_heads"])?;
        let head_dim = num(&["attention_head_dim"])?;
        let config = Self {
            hidden: num(&["hidden_size", "dim"])?,
            heads,
            head_dim,
            ffn: num(&["ffn_hidden_size", "ffn_dim"])?,
            time_embed_dim: num(&["time_embed_dim"])?,
            rope_dim: 6 * num(&["rope_inv_freq_len", "rope_freq_dim"])?,
            norm_eps: eps(&["norm_eps", "eps"])?,
            qk_norm_eps: eps(&["qk_norm_eps", "norm_eps", "eps"])?,
        };
        if config.rope_dim > head_dim || config.rope_dim % 2 != 0 {
            return Err(format!("RoPE over {} of {head_dim} head dims", config.rope_dim));
        }
        Ok(config)
    }

    pub fn inner(&self) -> u64 {
        self.heads * self.head_dim
    }

    /// One rank's shard under `tp`-way tensor parallelism: its heads and MLP width (`MiniMaxH3Attention.num_heads`,
    /// fc1's MergedColumnParallel halves). Heads and MLP width that do not split evenly are zero-padded to a multiple
    /// of `tp` as the model pads them (`_tp_padded`: 56 heads -> 60 and 14336 -> 14340 at TP6), so every rank's
    /// recipes have one shape.
    pub fn shard(&self, tp: u64) -> std::result::Result<Self, String> {
        if tp == 0 || (MODALITIES * ADALN_CHUNKS * self.hidden) % tp != 0 || self.hidden % tp != 0 {
            return Err(format!("hidden {} and its AdaLN tables do not split {tp} ways", self.hidden));
        }
        Ok(Self { heads: self.heads.div_ceil(tp), ffn: self.ffn.div_ceil(tp), ..*self })
    }

    /// The AdaLN projection's output width: three modalities' six H-wide tables.
    pub fn adaln_features(&self) -> u64 {
        MODALITIES * ADALN_CHUNKS * self.hidden
    }
}

/// `nn.RMSNorm` (BF16 weight) over the last dim: `x * rsqrt(mean(x^2) + eps)` in F32, times the weight in F32, back
/// to `x`'s dtype (`torch.rms_norm`'s upcast).
pub fn rms_norm(g: &mut Graph, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    rms_norm_scaled(g, x, weight, eps, 1.0)
}

/// `rms_norm` with its F32 weight times `factor` (one rounding, as the unscaled norm).
fn rms_norm_scaled(g: &mut Graph, x: &Tensor, weight: &Tensor, eps: f32, factor: f32) -> Result<Tensor> {
    let width = *x.shape.last().unwrap();
    let ones = vec![1; x.rank()];
    let xf = g.cast(x, Dtype::F32)?;
    let square = g.mul(&xf, &xf)?;
    let total = g.sum(&square, &[-1], true)?;
    let mean = g.scale(&total, 1.0 / width as f32)?;
    let eps = g.constant(Dtype::F32, &ones, eps)?;
    let mean = g.add(&mean, &eps)?;
    let inverse = g.unary("rsqrt", &mean)?;
    let normed = g.mul(&xf, &inverse)?;
    let mut w_shape = ones;
    *w_shape.last_mut().unwrap() = width;
    let w = g.cast(weight, Dtype::F32)?;
    let w = if factor != 1.0 { g.scale(&w, factor)? } else { w };
    let w = g.reshape(&w, &w_shape)?;
    let out = g.mul(&normed, &w)?;
    g.cast(&out, x.dtype)
}

/// A linear layer of the block, `x` [M, in] BF16 -> [M, out] BF16, its weight bound as `{module}.weight` [out, in]
/// (BF16, or FP8 with `{module}.weight_scale` [1, out] F32) and its bias as `{module}.bias` [out] BF16.
fn linear(g: &mut Graph, module: &str, x: &Tensor, out_features: u64, bias: bool, fp8: bool) -> Result<Tensor> {
    let in_features = x.shape[1];
    let y = if fp8 {
        let (weight, scale) = fp8_weights(g, module, out_features, in_features)?;
        fp8_linear(g, x, &weight, &scale)?
    } else {
        let weight = g.input(&format!("{module}.weight"), Dtype::Bf16, &[out_features, in_features])?;
        // With a bias, the product stays F32 until the bias is added: one rounding, as addmm.
        g.bmm_to(x, &weight, true, if bias { Dtype::F32 } else { Dtype::Bf16 })?
    };
    if !bias {
        return Ok(y);
    }
    let b = g.input(&format!("{module}.bias"), Dtype::Bf16, &[out_features])?;
    let b = g.reshape(&b, &[1, out_features])?;
    if fp8 {
        return g.add(&y, &b);
    }
    let b = g.cast(&b, Dtype::F32)?;
    let y = g.add(&y, &b)?;
    g.cast(&y, Dtype::Bf16)
}

/// The block's per-row AdaLN parameters: each [rows, H] BF16, `scale` already as 1 + scale (`_modulate_scale_shift`
/// rounds 1.0 + scale in BF16 too).
struct Modulation {
    shift: Tensor,
    scale_plus_one: Tensor,
    gate: Tensor,
}

/// The six tables' order in `MiniMaxH3DiTBlock.forward`.
const SHIFT_MSA: u64 = 0;
const SCALE_MSA: u64 = 1;
const GATE_MSA: u64 = 2;
const SHIFT_MLP: u64 = 3;
const SCALE_MLP: u64 = 4;
const GATE_MLP: u64 = 5;

/// `MiniMaxH3AdalnProj.split_output` then the row gather: `table` [M, 3 * 6H] viewed as [3M, 6H], chunk `chunk`
/// (a scale as 1 + scale, on the small table before the gather) gathered by `indices` to [rows, H].
fn modulation_rows(g: &mut Graph, cfg: &H3Config, table: &Tensor, indices: &Tensor, chunk: u64) -> Result<Tensor> {
    let (m, h) = (table.shape[0], cfg.hidden);
    let table = g.reshape(table, &[m * MODALITIES, ADALN_CHUNKS * h])?;
    let part = g.slice(&table, -1, chunk * h, (chunk + 1) * h)?;
    let part = if chunk == SCALE_MSA || chunk == SCALE_MLP {
        let one = g.constant(Dtype::Bf16, &[1, 1], 1.0)?;
        g.add(&one, &part)?
    } else {
        part
    };
    g.index_select(&part, 0, indices)
}

fn modulation(g: &mut Graph, cfg: &H3Config, table: &Tensor, indices: &Tensor, first: u64) -> Result<Modulation> {
    Ok(Modulation {
        shift: modulation_rows(g, cfg, table, indices, first)?,
        scale_plus_one: modulation_rows(g, cfg, table, indices, first + 1)?,
        gate: modulation_rows(g, cfg, table, indices, first + 2)?,
    })
}

/// `MiniMaxH3AdalnProj.project_local`: [M, t_dim] -> this rank's [M, 3 * 6H / tp] columns.
fn adaln_table(g: &mut Graph, cfg: &H3Config, embeddings: &Tensor, tp: u64, fp8: bool) -> Result<Tensor> {
    linear(g, "layer.adaln_proj.linear", embeddings, cfg.adaln_features() / tp, true, fp8)
}

/// The whole AdaLN table [M, 3 * 6H] from every rank's columns, bound as `adaln_<rank>` [M, 3 * 6H / tp] (the
/// all-gather's rank-major blocks; `tensor_model_parallel_all_gather` concatenates them on the last dim).
fn gathered_table(g: &mut Graph, cfg: &H3Config, embeddings: u64, tp: u64) -> Result<Tensor> {
    let parts: Vec<Tensor> = (0..tp)
        .map(|rank| g.input(&format!("adaln_{rank}"), Dtype::Bf16, &[embeddings, cfg.adaln_features() / tp]))
        .collect::<Result<_>>()?;
    if tp == 1 {
        return Ok(parts[0].clone());
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    g.concat(&refs, -1)
}

/// `_modulate_rmsnorm_scale_shift`: norm(x) * (1 + scale[idx]) + shift[idx] in BF16.
fn norm_modulate(g: &mut Graph, x: &Tensor, norm: &str, eps: f32, modulation: &Modulation) -> Result<Tensor> {
    let weight = g.input(&format!("layer.{norm}.weight"), Dtype::Bf16, &[x.shape[1]])?;
    let normed = rms_norm(g, x, &weight, eps)?;
    let scaled = g.mul(&normed, &modulation.scale_plus_one)?;
    g.add(&scaled, &modulation.shift)
}

/// `_modulate_gate`: x + gate[idx] * h in BF16.
fn gated_residual(g: &mut Graph, x: &Tensor, h: &Tensor, modulation: &Modulation) -> Result<Tensor> {
    let gated = g.mul(&modulation.gate, h)?;
    g.add(x, &gated)
}

/// Query rows a softmax node takes, and heads a node group takes (measured at 28 heads x 32640 rows).
pub const FLASH_QUERY_CHUNK: u64 = 4096;
pub const FLASH_HEAD_GROUP: u64 = 1;
/// Non-causal attention of `q` (already in log2 units: softmax scale times log2(e)) over the keys of `k`/`v` before
/// `live` (I32 [1]), all [1, heads, rows, d] BF16, exact up to rounding: scores q k^T (MME, FP16: 3 more mantissa
/// bits than the BF16 scores of Synapse's SDPA, same bytes), probabilities 2^(score - row max) in BF16 and their
/// FP32 row sums in one TPC kernel, P v in F32 over the sums. Synapse's `sdpa_recomp_fwd` materializes a head's
/// whole score matrix and runs the multi-pass stock softmax over it (~6.5 ps a score at 32K rows); here the scores
/// and probabilities cross HBM once each.
pub fn flash_attention(g: &mut Graph, q: &Tensor, k: &Tensor, v: &Tensor, live: &Tensor) -> Result<Tensor> {
    flash_attention_with(g, q, k, v, live, FLASH_QUERY_CHUNK, FlashSoftmax::Exp2, None)
}

/// Block-sparse attention (approximate): a query chunk starting at or after `prefix` attends to the keys before
/// `prefix` (text, audio: the packed sequence's head) and to those within `radius` rows of the chunk; earlier chunks
/// attend to every key. Rows are static: a bucket's live length moves frame boundaries by under its key tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashWindow {
    pub prefix: u64,
    pub radius: u64,
}

/// Block-sparse attention chosen per query chunk from the data (approximate, SpargeAttn-like): the keys before
/// `prefix`, the last `block` keys (they hold the bucket's padding tail, so the kernel's live count still masks it)
/// and the `keep` middle blocks of `block` keys whose pooled score is highest. A block's score is the largest
/// product of its mean key with the mean query of any `QUERY_POOL`-row slice of the chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashTopK {
    pub prefix: u64,
    pub block: u64,
    /// Middle blocks kept, in thousandths of the middle blocks (rounded up).
    pub keep_permille: u32,
    /// Query rows that share one selection (0: `FLASH_QUERY_CHUNK`).
    pub query_chunk: u64,
    /// Middle blocks within this many rows of the query chunk are always among the kept ones.
    pub local: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashSparse {
    Window(FlashWindow),
    TopK(FlashTopK),
}

/// Query rows a pooled query of `FlashTopK` covers (every chunk is a multiple of 128 rows).
const QUERY_POOL: u64 = 128;

/// The probabilities `flash_attention_with` computes: the served kernel, or (probes only) the scores merely cast
/// to BF16 with unit row sums, which keeps every byte the MME moves and drops the TPC's arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashSoftmax {
    Exp2,
    CastOnly,
    /// Probes: the experimental library's `minimax_h3_exp2_rows_f16_v<N>` (timing-only variants).
    Exp2Variant(u8),
    /// Probes (timing only, not attention): stock elementwise exp of the scores, row sums from the P.V MME through a
    /// ones column appended to v. The shape a known-shift softmax would hand the graph compiler.
    StockExpOnesSums,
    /// Probes (timing; shift 0, not attention): the key-sliceable `exp2_shift` kernel, row sums through the ones
    /// columns of v.
    ShiftOnesSums,
    /// Probes: the one-pass row kernel against the persistent per-row shift "row_shift" [1, heads, rows, 1] F32.
    RowShift,
    /// Probes (correctness): the one-pass row kernel against each chunk's exact row maximum (a stock reduce first).
    RowShiftExact,
}

/// `flash_attention` with `chunk` query rows a softmax node.
pub fn flash_attention_with(
    g: &mut Graph,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    live: &Tensor,
    chunk: u64,
    softmax: FlashSoftmax,
    sparse: Option<FlashSparse>,
) -> Result<Tensor> {
    let (heads, rows) = (q.shape[1], q.shape[2]);
    match sparse {
        Some(FlashSparse::Window(w)) => {
            assert!(w.prefix % 128 == 0 && w.radius % 128 == 0, "window {w:?} is not in 128-key tiles")
        }
        Some(FlashSparse::TopK(t)) => assert!(
            t.prefix % t.block == 0 && rows % t.block == 0 && t.block % 128 == 0,
            "top-k blocks {t:?} do not tile {rows} rows"
        ),
        None => {}
    }
    let group = FLASH_HEAD_GROUP.min(heads);
    assert!(heads % group == 0, "{heads} heads in groups of {group}");
    let mut per_group = Vec::with_capacity((heads / group) as usize);
    let all_row_shift = if softmax == FlashSoftmax::RowShift {
        Some(g.input("row_shift", Dtype::F32, &[1, heads, rows, 1])?)
    } else {
        None
    };
    for h0 in (0..heads).step_by(group as usize) {
        let qh = g.slice(q, 1, h0, h0 + group)?;
        let kh = g.slice(k, 1, h0, h0 + group)?;
        let vh = g.slice(v, 1, h0, h0 + group)?;
        let row_shift = match &all_row_shift {
            Some(all) => Some(g.slice(all, 1, h0, h0 + group)?),
            None => None,
        };
        let pooled = match sparse {
            Some(FlashSparse::TopK(t)) => Some(pool_key_blocks(g, &kh, &vh, t)?),
            _ => None,
        };
        // Node order is software-pipelined: chunk c + 1's scores come before chunk c's softmax, so the graph
        // compiler gives them separate buffers and the MME computes them while the TPC exponentiates chunk c.
        let chunks: Vec<(u64, u64)> =
            (0..rows).step_by(chunk as usize).map(|s| (s, (s + chunk).min(rows))).collect();
        let mut pending: Option<(Tensor, Tensor, Tensor, Option<Tensor>)> = None;
        let mut outs = Vec::with_capacity(chunks.len());
        for (index, &(start, end)) in chunks.iter().enumerate() {
            let qc = g.slice(&qh, 2, start, end)?;
            let (kc, vc, live_c) = match (sparse, &pooled) {
                (Some(FlashSparse::TopK(t)), Some(pooled)) if start >= t.prefix => {
                    top_k_keys(g, &kh, &vh, live, &qc, start, pooled, t)?
                }
                (Some(FlashSparse::Window(w)), _) => window_keys(g, &kh, &vh, live, Some(w), start, end)?,
                _ => (kh.clone(), vh.clone(), live.clone()),
            };
            let ones_sums = matches!(softmax, FlashSoftmax::StockExpOnesSums | FlashSoftmax::ShiftOnesSums);
            let vc = if ones_sums {
                // 64 ones columns: 129 or 136 columns run the MME far slower than 192 (measured 0.47 / 0.45 vs
                // 0.31 ms for a 4096 x 46080 P.V).
                let mut shape = vc.shape.clone();
                *shape.last_mut().unwrap() = 64;
                let ones = g.constant(vc.dtype, &shape, 1.0)?;
                g.concat(&[&vc, &ones], -1)?
            } else {
                vc
            };
            let scores = g.bmm_to(&qc, &kc, true, Dtype::F16)?;
            let shift_c = match &row_shift {
                Some(all) => Some(g.slice(all, 2, start, end)?),
                None if softmax == FlashSoftmax::RowShiftExact => {
                    let top = g.amax(&scores, &[-1], true)?;
                    Some(g.cast(&top, Dtype::F32)?)
                }
                None => None,
            };
            let previous = pending.replace((scores, vc, live_c, shift_c));
            let mut ready: Vec<(Tensor, Tensor, Tensor, Option<Tensor>)> = previous.into_iter().collect();
            if index + 1 == chunks.len() {
                ready.extend(pending.take());
            }
            for (scores, vh, live, shift) in ready {
                let (probs, sums) = match softmax {
                    FlashSoftmax::RowShift | FlashSoftmax::RowShiftExact => {
                        let (probs, sums, _maxima) = g.exp2_rows_shift(&scores, &live, shift.as_ref().unwrap())?;
                        (probs, sums)
                    }
                    FlashSoftmax::Exp2 => g.exp2_rows(&scores, &live)?,
                    FlashSoftmax::StockExpOnesSums => {
                        let probs = g.unary("exp", &scores)?;
                        (g.cast(&probs, Dtype::Bf16)?, g.constant(Dtype::F32, &[1], 1.0)?)
                    }
                    FlashSoftmax::ShiftOnesSums => {
                        let mut shape = scores.shape.clone();
                        *shape.last_mut().unwrap() = 1;
                        let shift = g.constant(Dtype::F32, &shape, 0.0)?;
                        (g.exp2_shift(&scores, &shift, &live)?.0, g.constant(Dtype::F32, &[1], 1.0)?)
                    }
                    FlashSoftmax::Exp2Variant(n) => {
                        g.exp2_rows_guid(&format!("minimax_h3_exp2_rows_f16_v{n}"), &scores, &live)?
                    }
                    FlashSoftmax::CastOnly => {
                        let mut shape = scores.shape.clone();
                        *shape.last_mut().unwrap() = 1;
                        (g.cast(&scores, Dtype::Bf16)?, g.constant(Dtype::F32, &shape, 1.0)?)
                    }
                };
                let out = g.bmm_to(&probs, &vh, false, Dtype::F32)?;
                let out = if ones_sums {
                    let d = out.shape.last().unwrap() - 64;
                    let sums = g.slice(&out, -1, d, d + 1)?;
                    let out = g.slice(&out, -1, 0, d)?;
                    g.div(&out, &sums)?
                } else {
                    g.div(&out, &sums)?
                };
                outs.push(g.cast(&out, q.dtype)?);
            }
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        per_group.push(if refs.len() == 1 { outs[0].clone() } else { g.concat(&refs, 2)? });
    }
    if per_group.len() == 1 {
        return Ok(per_group.pop().unwrap());
    }
    let refs: Vec<&Tensor> = per_group.iter().collect();
    g.concat(&refs, 1)
}

/// `FlashTopK`'s key blocks of one head: the summed keys of each middle block [1, blocks, d], and all the keys and
/// values as [rows / block, block * d] (views, no copy) for the one gather of a chunk's list.
struct PooledKeys {
    means: Tensor,
    k_blocks: Tensor,
    v_blocks: Tensor,
    blocks: u64,
    keep: u64,
}

fn pool_key_blocks(g: &mut Graph, k: &Tensor, v: &Tensor, t: FlashTopK) -> Result<PooledKeys> {
    let (group, rows, d) = (k.shape[1], k.shape[2], k.shape[3]);
    assert_eq!(group, 1, "top-k attention selects per head");
    let blocks = (rows - t.prefix) / t.block - 1;
    let keep = (blocks * t.keep_permille as u64).div_ceil(1000).min(blocks);
    let all = |g: &mut Graph, x: &Tensor| g.reshape(x, &[rows / t.block, t.block * d]);
    let (k_blocks, v_blocks) = (all(g, k)?, all(g, v)?);
    let middle = g.slice(k, 2, t.prefix, rows - t.block)?;
    let grouped = g.reshape(&middle, &[1, blocks, t.block, d])?;
    let means = g.sum(&grouped, &[2], false)?;
    Ok(PooledKeys { means, k_blocks, v_blocks, blocks, keep })
}

/// Attention whose softmax shift carries over between forwards (`attention_seed` / `attention_shift` recipes): each
/// forward writes its rows' maxima to the persistent "row_max_out" [1, heads, rows, 1] F32; a seed forward runs the
/// two-pass kernel, a shift forward the one-pass kernel against "row_shift" (the previous forward's maxima; the driver
/// checks they did not drift apart).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowShift {
    Seed,
    Shift,
}

/// Dense `flash_attention` (`FLASH_QUERY_CHUNK` rows a node, the served pipelining) under `RowShift`: the output, with
/// every row's maximum written into `maxima_out` [1, heads, rows, 1] F32; `shift` [1, heads, rows, 1] F32 for
/// `RowShift::Shift`.
pub fn flash_attention_rowmax(
    g: &mut Graph,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    live: &Tensor,
    shift: Option<&Tensor>,
    maxima_out: &Tensor,
) -> Result<Tensor> {
    let (heads, rows) = (q.shape[1], q.shape[2]);
    let chunks: Vec<(u64, u64)> =
        (0..rows).step_by(FLASH_QUERY_CHUNK as usize).map(|s| (s, (s + FLASH_QUERY_CHUNK).min(rows))).collect();
    let (mut per_head, mut maxima_per_head) = (Vec::new(), Vec::new());
    for h in 0..heads {
        let (qh, kh, vh) = (g.slice(q, 1, h, h + 1)?, g.slice(k, 1, h, h + 1)?, g.slice(v, 1, h, h + 1)?);
        let shift_h = match shift {
            Some(all) => Some(g.slice(all, 1, h, h + 1)?),
            None => None,
        };
        // Software-pipelined as flash_attention_with: chunk c + 1's scores before chunk c's softmax.
        let mut pending: Option<(Tensor, Option<Tensor>)> = None;
        let (mut outs, mut maxima) = (Vec::new(), Vec::new());
        for (index, &(start, end)) in chunks.iter().enumerate() {
            let qc = g.slice(&qh, 2, start, end)?;
            let scores = g.bmm_to(&qc, &kh, true, Dtype::F16)?;
            let shift_c = match &shift_h {
                Some(all) => Some(g.slice(all, 2, start, end)?),
                None => None,
            };
            let mut ready: Vec<(Tensor, Option<Tensor>)> = pending.replace((scores, shift_c)).into_iter().collect();
            if index + 1 == chunks.len() {
                ready.extend(pending.take());
            }
            for (scores, shift_c) in ready {
                let (probs, sums, m) = match &shift_c {
                    Some(sc) => g.exp2_rows_shift(&scores, live, sc)?,
                    None => g.exp2_rows_max(&scores, live)?,
                };
                let out = g.bmm_to(&probs, &vh, false, Dtype::F32)?;
                let out = g.div(&out, &sums)?;
                outs.push(g.cast(&out, q.dtype)?);
                maxima.push(m);
            }
        }
        let concat = |g: &mut Graph, xs: &[Tensor]| -> Result<Tensor> {
            let refs: Vec<&Tensor> = xs.iter().collect();
            if refs.len() == 1 { Ok(xs[0].clone()) } else { g.concat(&refs, 2) }
        };
        per_head.push(concat(g, &outs)?);
        maxima_per_head.push(concat(g, &maxima)?);
    }
    let refs: Vec<&Tensor> = maxima_per_head.iter().collect();
    let maxima = if refs.len() == 1 { maxima_per_head[0].clone() } else { g.concat(&refs, 1)? };
    g.cast_into(&maxima, maxima_out)?;
    let refs: Vec<&Tensor> = per_head.iter().collect();
    if refs.len() == 1 { Ok(per_head[0].clone()) } else { g.concat(&refs, 1) }
}

/// `flash_attention_tiled`'s tiles and the persistent ring buffers they live in: a query tile's scores (FP16) and
/// probabilities (BF16) against one key block, two of each, which the launch binds in SRAM ("sram_s0", "sram_s1",
/// "sram_p0", "sram_p1"), so neither ever reaches HBM.
pub struct FlashTiles {
    pub query_rows: u64,
    pub key_rows: u64,
    scores: [Tensor; 2],
    /// None: the probabilities are ordinary graph tensors (HBM), only the scores ring through SRAM.
    probs: Option<[Tensor; 2]>,
    /// The tiles are transposed [keys, queries] (`exp2_cols`: lanes are queries, no cross-lane reductions).
    transposed: bool,
    /// Transposed only: 2^x linear in the mantissa (`minimax_h3_exp2_cols_lin_f16`).
    linear: bool,
}

impl FlashTiles {
    pub fn new(g: &mut Graph, query_rows: u64, key_rows: u64) -> Result<Self> {
        let shape = [1, 1, query_rows, key_rows];
        let scores = [g.input("sram_s0", Dtype::F16, &shape)?, g.input("sram_s1", Dtype::F16, &shape)?];
        let probs = [g.input("sram_p0", Dtype::Bf16, &shape)?, g.input("sram_p1", Dtype::Bf16, &shape)?];
        Ok(Self { query_rows, key_rows, scores, probs: Some(probs), transposed: false, linear: false })
    }

    /// The same tiles with 2^x linear in the mantissa (transposed tiles only).
    pub fn linear(mut self, linear: bool) -> Self {
        assert!(!linear || self.transposed, "the linear exp2 is a transposed-tile kernel");
        self.linear = linear;
        self
    }

    /// Transposed tiles [key_rows, query_rows] (query_rows a multiple of 128) for `exp2_cols`; `probs_ring` false
    /// leaves the probabilities to the graph (HBM), which halves the SRAM a tile needs.
    pub fn new_transposed(g: &mut Graph, query_rows: u64, key_rows: u64, probs_ring: bool) -> Result<Self> {
        assert!(query_rows % 128 == 0, "transposed tiles take queries in 128s");
        let shape = [key_rows, query_rows];
        let scores = [g.input("sram_s0", Dtype::F16, &shape)?, g.input("sram_s1", Dtype::F16, &shape)?];
        let probs = if probs_ring {
            Some([g.input("sram_p0", Dtype::Bf16, &shape)?, g.input("sram_p1", Dtype::Bf16, &shape)?])
        } else {
            None
        };
        Ok(Self { query_rows, key_rows, scores, probs, transposed: true, linear: false })
    }
}

/// `flash_attention` of `q`, `k`, `v` [1, heads, rows, d] (q in log2 units) over the keys before `live`, tile by
/// tile through `tiles`' ring buffers: per head, query tile and key block, q k^T into a score buffer, the exp2 row
/// kernel into a probability buffer (with its row sums and maxima), P v into F32 partials [query, d]; then each
/// query tile merges its key blocks exactly, out = sum_j 2^(m_j - M) O_j / sum_j 2^(m_j - M) l_j.
pub fn flash_attention_tiled(
    g: &mut Graph,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    live: &Tensor,
    tiles: &FlashTiles,
) -> Result<Tensor> {
    let (heads, rows) = (q.shape[1], q.shape[2]);
    let (mq, nk) = (tiles.query_rows, tiles.key_rows);
    // Rows pad with zeros to whole tiles: padding queries' outputs are sliced off, padding keys are past `live` (a
    // block wholly past it gets merge weight 0 from the kernel).
    let (query_tiles, blocks) = (rows.div_ceil(mq), rows.div_ceil(nk));
    let padded = (query_tiles * mq).max(blocks * nk);
    assert!(tiles.transposed || padded == rows, "the row kernel takes no fully padded key block: {rows} rows");
    let pad = |g: &mut Graph, x: &Tensor| -> Result<Tensor> {
        if padded == rows {
            return Ok(x.clone());
        }
        let zeros = g.constant(x.dtype, &[1, heads, padded - rows, x.shape[3]], 0.0)?;
        g.concat(&[x, &zeros], 2)
    };
    let (q, k, v) = (&pad(g, q)?, &pad(g, k)?, &pad(g, v)?);
    // Every key block's live count, once: live - j * nk (the kernel clamps it to the block), sliced per tile.
    let offsets: Vec<Tensor> =
        (0..blocks).map(|j| g.constant(Dtype::I32, &[1], -((j * nk) as f32))).collect::<Result<_>>()?;
    let refs: Vec<&Tensor> = offsets.iter().collect();
    let offsets = if refs.len() == 1 { offsets[0].clone() } else { g.concat(&refs, 0)? };
    let block_live = g.add(&offsets, live)?;
    // Every tile in order (head, query tile, key block). The MME runs its nodes in order, so tile t + 1's scores are
    // issued before tile t's P v: the TPC's exp of tile t then overlaps the next scores instead of waiting behind P v.
    let tile_list: Vec<(u64, u64, u64)> = (0..heads)
        .flat_map(|h| (0..query_tiles).flat_map(move |i| (0..blocks).map(move |j| (h, i * mq, j))))
        .collect();
    let mut heads_qkv = Vec::with_capacity(heads as usize);
    for h in 0..heads {
        heads_qkv.push((g.slice(q, 1, h, h + 1)?, g.slice(k, 1, h, h + 1)?, g.slice(v, 1, h, h + 1)?));
    }
    // Per ring slot, the last reader of its score buffer (an exp node) and of its probability buffer (a P v node):
    // the next write to that buffer waits for it.
    let mut last_exp: [Option<ffi::synNodeId>; 2] = [None, None];
    let mut last_pv: [Option<ffi::synNodeId>; 2] = [None, None];
    let scores_of = |g: &mut Graph, t: usize, last_exp: &[Option<ffi::synNodeId>; 2]| -> Result<(Tensor, ffi::synNodeId)> {
        let (h, q0, j) = tile_list[t];
        let (qh, kh, _) = &heads_qkv[h as usize];
        let qt = g.slice(qh, 2, q0, q0 + mq)?;
        let kb = g.slice(kh, 2, j * nk, (j + 1) * nk)?;
        let scores = g.written(&tiles.scores[t % 2])?;
        if tiles.transposed {
            // S^T [nk, mq] = k_j q^T.
            let (k2, q2) = (g.reshape(&kb, &[nk, kb.shape[3]])?, g.reshape(&qt, &[mq, qt.shape[3]])?);
            g.bmm_into(&k2, &q2, true, &scores)?;
        } else {
            g.bmm_into(&qt, &kb, true, &scores)?;
        }
        let node = g.last_node();
        if let Some(reader) = last_exp[t % 2] {
            g.order(reader, node)?;
        }
        Ok((scores, node))
    };
    let mut next = Some(scores_of(g, 0, &last_exp)?);
    let (mut outs, mut sums, mut maxima) = (Vec::new(), Vec::new(), Vec::new());
    let (mut out_tiles, mut per_head) = (Vec::new(), Vec::with_capacity(heads as usize));
    for t in 0..tile_list.len() {
        let (h, _, j) = tile_list[t];
        let slot = t % 2;
        let (scores, _) = next.take().unwrap();
        let live_j = g.slice(&block_live, 0, j, j + 1)?;
        let probs = match &tiles.probs {
            Some(ring) => g.written(&ring[slot])?,
            None => g.tmp(Dtype::Bf16, &tiles.scores[0].shape.clone())?,
        };
        let (l, m, exp) = if tiles.transposed {
            let (l, m, node) = g.exp2_cols_into(
                if tiles.linear { "minimax_h3_exp2_cols_lin_f16" } else { "minimax_h3_exp2_cols_f16" },
                &scores,
                &live_j,
                &probs,
            )?;
            (g.reshape(&l, &[1, 1, mq, 1])?, g.reshape(&m, &[1, 1, mq, 1])?, node)
        } else {
            let (l, m) = g.exp2_rows_max_into(&scores, &live_j, &probs)?;
            (l, m, g.last_node())
        };
        if let (Some(reader), Some(_)) = (last_pv[slot], &tiles.probs) {
            g.order(reader, exp)?;
        }
        last_exp[slot] = Some(exp);
        // The next tile's scores go to the MME ahead of this tile's P v.
        let next_scores = if t + 1 < tile_list.len() { Some(scores_of(g, t + 1, &last_exp)?) } else { None };
        let vb = g.slice(&heads_qkv[h as usize].2, 2, j * nk, (j + 1) * nk)?;
        let (partial, pv) = if tiles.transposed {
            let v2 = g.reshape(&vb, &[nk, vb.shape[3]])?;
            let o = g.gemm_ta(&probs, &v2, Dtype::F32)?;
            let pv = g.last_node();
            (g.reshape(&o, &[1, 1, mq, v2.shape[1]])?, pv)
        } else {
            let o = g.bmm_to(&probs, &vb, false, Dtype::F32)?;
            (o, g.last_node())
        };
        if let Some((_, st)) = &next_scores {
            g.order(*st, pv)?;
        }
        next = next_scores;
        outs.push(partial);
        last_pv[slot] = Some(pv);
        sums.push(l);
        maxima.push(m);
        if j + 1 == blocks {
            out_tiles.push(merge_key_blocks(g, &outs, &sums, &maxima, q.dtype)?);
            outs.clear();
            sums.clear();
            maxima.clear();
            if out_tiles.len() as u64 == query_tiles {
                let refs: Vec<&Tensor> = out_tiles.iter().collect();
                let head = if refs.len() == 1 { out_tiles[0].clone() } else { g.concat(&refs, 2)? };
                per_head.push(if padded == rows { head } else { g.slice(&head, 2, 0, rows)? });
                out_tiles.clear();
            }
        }
    }
    let refs: Vec<&Tensor> = per_head.iter().collect();
    if refs.len() == 1 { Ok(per_head[0].clone()) } else { g.concat(&refs, 1) }
}

/// The exact merge of a query tile's key blocks: partial outputs [1, 1, mq, d] F32 with their row sums and maxima
/// [1, 1, mq, 1] (log2 units), into [1, 1, mq, d] of `dtype`.
fn merge_key_blocks(g: &mut Graph, outs: &[Tensor], sums: &[Tensor], maxima: &[Tensor], dtype: Dtype) -> Result<Tensor> {
    let stack = |g: &mut Graph, xs: &[Tensor]| -> Result<Tensor> {
        let refs: Vec<&Tensor> = xs.iter().collect();
        if refs.len() == 1 { Ok(xs[0].clone()) } else { g.concat(&refs, 1) }
    };
    let (outs, sums, maxima) = (stack(g, outs)?, stack(g, sums)?, stack(g, maxima)?);
    let top = g.amax(&maxima, &[1], true)?;
    let gap = g.sub(&maxima, &top)?;
    // 2^gap as exp(gap * ln 2).
    let gap = g.scale(&gap, std::f32::consts::LN_2)?;
    let weight = g.unary("exp", &gap)?;
    let numerator = g.mul(&outs, &weight)?;
    let numerator = g.sum(&numerator, &[1], true)?;
    let denominator = g.mul(&sums, &weight)?;
    let denominator = g.sum(&denominator, &[1], true)?;
    let out = g.div(&numerator, &denominator)?;
    g.cast(&out, dtype)
}

/// The keys and values of `FlashTopK` for the query chunk `qc` [1, 1, rows, d]: prefix, the `keep` best middle
/// blocks, the last block; and the live length in that list.
fn top_k_keys(
    g: &mut Graph,
    k: &Tensor,
    v: &Tensor,
    live: &Tensor,
    qc: &Tensor,
    start: u64,
    pooled: &PooledKeys,
    t: FlashTopK,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (rows, d) = (k.shape[2], k.shape[3]);
    if pooled.keep >= pooled.blocks {
        return Ok((k.clone(), v.clone(), live.clone()));
    }
    let chunk = qc.shape[2];
    assert!(chunk % QUERY_POOL == 0, "a {chunk}-row chunk in {QUERY_POOL}-row pools");
    let q_pools = g.reshape(qc, &[1, chunk / QUERY_POOL, QUERY_POOL, d])?;
    let q_means = g.sum(&q_pools, &[2], false)?;
    // [1, pools, blocks]: every pooled query against every mean key; a block scores its best pool.
    let scores = g.bmm_to(&q_means, &pooled.means, true, Dtype::F32)?;
    let best = g.amax(&scores, &[1], false)?;
    let best = g.reshape(&best, &[pooled.blocks])?;
    let best = boost_local_blocks(g, &best, start, start + chunk, pooled, t)?;
    // NaN scores (x != x) rank last; the indices are clamped to the blocks. Either guard alone keeps the gather in
    // bounds: an out-of-range index left the card with no progress.
    let finite = g.compare("equal", &best, &best)?;
    let floor = g.constant(Dtype::F32, &[1], -1.0e30)?;
    let best = g.where_(&finite, &best, &floor)?;
    let index = g.topk_indices(&best, pooled.keep)?;
    let first = g.constant(Dtype::I32, &[1], 0.0)?;
    let last = g.constant(Dtype::I32, &[1], (pooled.blocks - 1) as f32)?;
    let index = g.maximum(&index, &first)?;
    let over = g.compare("greater", &index, &last)?;
    let index = g.where_(&over, &last, &index)?;
    // One gather a tensor: the prefix blocks, the chosen middle blocks (topk indexes the middle ones), the last
    // block, as indices into all the blocks.
    let prefix_blocks = t.prefix / t.block;
    let mut parts = Vec::with_capacity(prefix_blocks as usize + 2);
    for b in 0..prefix_blocks {
        parts.push(g.constant(Dtype::I32, &[1], b as f32)?);
    }
    let offset = g.constant(Dtype::I32, &[1], prefix_blocks as f32)?;
    parts.push(g.add(&index, &offset)?);
    parts.push(g.constant(Dtype::I32, &[1], (rows / t.block - 1) as f32)?);
    let refs: Vec<&Tensor> = parts.iter().collect();
    let index = g.concat(&refs, 0)?;
    let listed = t.prefix + pooled.keep * t.block + t.block;
    let pick = |g: &mut Graph, blocks: &Tensor| -> Result<Tensor> {
        let chosen = g.index_select(blocks, 0, &index)?;
        g.reshape(&chosen, &[1, 1, listed, d])
    };
    let (kc, vc) = (pick(g, &pooled.k_blocks)?, pick(g, &pooled.v_blocks)?);
    // The last block sits at the end of the list, so its padding tail is the list's: live moves down by the
    // dropped keys.
    let shift = g.constant(Dtype::I32, &[1], -((rows - listed) as f32))?;
    let live_c = g.add(live, &shift)?;
    Ok((kc, vc, live_c))
}

/// `scores` [blocks] with the middle blocks within `t.local` rows of query rows `start..end` raised above any
/// pooled score, so top-k keeps them (as many as `keep` allows).
fn boost_local_blocks(
    g: &mut Graph,
    scores: &Tensor,
    start: u64,
    end: u64,
    pooled: &PooledKeys,
    t: FlashTopK,
) -> Result<Tensor> {
    if t.local == 0 {
        return Ok(scores.clone());
    }
    // Middle block b covers rows prefix + b * block ..; clamp the local range to the middle blocks.
    let lo = start.saturating_sub(t.local).max(t.prefix);
    let hi = (end + t.local).min(t.prefix + pooled.blocks * t.block);
    if hi <= lo {
        return Ok(scores.clone());
    }
    let first = (lo - t.prefix) / t.block;
    let last = (hi - t.prefix).div_ceil(t.block).min(pooled.blocks);
    let mut parts = Vec::new();
    if first > 0 {
        parts.push(g.constant(Dtype::F32, &[first], 0.0)?);
    }
    // Pooled scores are sums of 128 x 640 products of normed vectors: far below 1e30.
    parts.push(g.constant(Dtype::F32, &[last - first], 1.0e30)?);
    if last < pooled.blocks {
        parts.push(g.constant(Dtype::F32, &[pooled.blocks - last], 0.0)?);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    let boost = if refs.len() == 1 { parts[0].clone() } else { g.concat(&refs, 0)? };
    g.add(scores, &boost)
}

/// The keys and values query rows `start..end` attend to under `window`, and the live length in that key list
/// (keys from it on are padding; the kernel clamps it to the list).
fn window_keys(
    g: &mut Graph,
    k: &Tensor,
    v: &Tensor,
    live: &Tensor,
    window: Option<FlashWindow>,
    start: u64,
    end: u64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let rows = k.shape[2];
    let Some(w) = window.filter(|w| start >= w.prefix) else {
        return Ok((k.clone(), v.clone(), live.clone()));
    };
    let lo = start.saturating_sub(w.radius).max(w.prefix);
    let hi = (end + w.radius).min(rows);
    let pick = |g: &mut Graph, x: &Tensor| -> Result<Tensor> {
        if lo == w.prefix {
            return g.slice(x, 2, 0, hi);
        }
        let head = g.slice(x, 2, 0, w.prefix)?;
        let band = g.slice(x, 2, lo, hi)?;
        g.concat(&[&head, &band], 2)
    };
    let (kc, vc) = (pick(g, k)?, pick(g, v)?);
    if lo == w.prefix {
        return Ok((kc, vc, live.clone()));
    }
    // Key `lo` sits at `prefix` in the list: the live length moves down by `lo - prefix`.
    let shift = g.constant(Dtype::I32, &[1], -((lo - w.prefix) as f32))?;
    let live_c = g.add(live, &shift)?;
    Ok((kc, vc, live_c))
}

/// `MiniMaxH3Attention.forward` (no VSA, no sequence parallelism) over modulated rows `x` [rows, H]: rows from
/// `live` (I32 [1]) on are padding, are not attended and come out zero (`HPUFusedSDPAImpl.forward_varlen`).
fn attention(
    g: &mut Graph,
    cfg: &H3Config,
    x: &Tensor,
    rope_cache: &Tensor,
    live: &Tensor,
    fp8: bool,
    sparse: Option<FlashSparse>,
    row_shift: Option<RowShift>,
) -> Result<Tensor> {
    let rows = x.shape[0];
    let [q, k, v] = project_qkv(g, cfg, x, rope_cache, fp8)?;
    let queries = live_rows_mask(g, rows, 0, live)?;
    attend(g, cfg, &q, &k, &v, live, &queries, fp8, sparse, row_shift)
}

/// The fused QKV projection, per-head q/k RMSNorm and RoPE: q, k, v [1, heads, rows, head_dim].
fn project_qkv(g: &mut Graph, cfg: &H3Config, x: &Tensor, rope_cache: &Tensor, fp8: bool) -> Result<[Tensor; 3]> {
    let (rows, heads, d, inner) = (x.shape[0], cfg.heads, cfg.head_dim, cfg.inner());
    let qkv = linear(g, "layer.attn.qkv_proj", x, 3 * inner, false, fp8)?;
    let half = cfg.rope_dim / 2;
    let cos = g.slice(rope_cache, -1, 0, half)?;
    let cos = g.reshape(&cos, &[rows, 1, half])?;
    let sin = g.slice(rope_cache, -1, half, cfg.rope_dim)?;
    let sin = g.reshape(&sin, &[rows, 1, half])?;
    let mut parts = Vec::with_capacity(3);
    for (index, norm) in [(0, Some("q_norm")), (1, Some("k_norm")), (2, None)] {
        let part = g.slice(&qkv, -1, index * inner, (index + 1) * inner)?;
        let mut part = g.reshape(&part, &[rows, heads, d])?;
        if let Some(norm) = norm {
            let weight = g.input(&format!("layer.attn.{norm}.weight"), Dtype::Bf16, &[d])?;
            // q in log2 units of the softmax (`flash_attention`): its scale and log2(e) folded into the norm weight.
            let factor = if index == 0 { (d as f32).powf(-0.5) * std::f32::consts::LOG2_E } else { 1.0 };
            part = rms_norm_scaled(g, &part, &weight, cfg.qk_norm_eps, factor)?;
            part = rotate(g, &part, &cos, &sin, cfg.rope_dim)?;
        }
        let part = g.permute(&part, &[1, 0, 2])?;
        parts.push(g.reshape(&part, &[1, heads, rows, d])?);
    }
    let v = parts.pop().unwrap();
    let k = parts.pop().unwrap();
    Ok([parts.pop().unwrap(), k, v])
}

/// I8 [rows, 1]: row `offset + r` is live (`offset + r + 1 <= live`).
fn live_rows_mask(g: &mut Graph, rows: u64, offset: u64, live: &Tensor) -> Result<Tensor> {
    let ones = g.constant(Dtype::F32, &[rows, 1], 1.0)?;
    let mut position = g.cumsum(&ones, 0)?;
    if offset > 0 {
        let shift = g.constant(Dtype::F32, &[1, 1], offset as f32)?;
        position = g.add(&position, &shift)?;
    }
    let live = g.cast(live, Dtype::F32)?;
    let live = g.reshape(&live, &[1, 1])?;
    g.compare("less_equal", &position, &live)
}

/// Queries `q` [1, heads, Lq, d] (log2 units) over the keys of `k`/`v` before `live` through the out projection:
/// [Lq, H]; padding queries (`queries` I8 [Lq, 1] false) come out zero.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn attend(
    g: &mut Graph,
    cfg: &H3Config,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    live: &Tensor,
    queries: &Tensor,
    fp8: bool,
    sparse: Option<FlashSparse>,
    row_shift: Option<RowShift>,
) -> Result<Tensor> {
    let (heads, rows) = (cfg.heads, q.shape[2]);
    // Padding rows' values are whatever the bucket's tail holds: a zero probability times a non-finite value is
    // NaN in the P v product, so they are zeroed (the kernel already gives padding keys probability 0).
    let keys = g.reshape(queries, &[1, 1, rows, 1])?;
    let zero_v = g.constant(Dtype::Bf16, &[1, 1, 1, 1], 0.0)?;
    let v = g.where_(&keys, v, &zero_v)?;
    // Top-k pools the queries of a chunk: a non-finite padding row would make every block score NaN and the
    // gather's indices garbage (the card hung). Padding queries' outputs are zeroed below anyway.
    let q = match sparse {
        Some(FlashSparse::TopK(_)) => {
            let zero_q = g.constant(q.dtype, &[1, 1, 1, 1], 0.0)?;
            g.where_(&keys, q, &zero_q)?
        }
        _ => q.clone(),
    };
    let q = &q;
    let chunk = match sparse {
        Some(FlashSparse::TopK(t)) if t.query_chunk > 0 => t.query_chunk,
        _ => FLASH_QUERY_CHUNK,
    };
    let out = match row_shift {
        Some(mode) => {
            assert!(sparse.is_none(), "row-shift attention is dense");
            let shape = [1, heads, rows, 1];
            let maxima_out = g.input("row_max_out", Dtype::F32, &shape)?;
            let shift = match mode {
                RowShift::Shift => Some(g.input("row_shift", Dtype::F32, &shape)?),
                RowShift::Seed => None,
            };
            flash_attention_rowmax(g, q, k, &v, live, shift.as_ref(), &maxima_out)?
        }
        None => flash_attention_with(g, q, k, &v, live, chunk, FlashSoftmax::Exp2, sparse)?,
    };
    out_project(g, cfg, &out, queries, fp8)
}

/// Attention outputs [1, heads, rows, d] to the out projection [rows, H], padding queries zeroed.
fn out_project(g: &mut Graph, cfg: &H3Config, out: &Tensor, queries: &Tensor, fp8: bool) -> Result<Tensor> {
    let (heads, rows, d, inner) = (cfg.heads, out.shape[2], cfg.head_dim, cfg.inner());
    let out = g.reshape(out, &[heads, rows, d])?;
    let out = g.permute(&out, &[1, 0, 2])?;
    let out = g.reshape(&out, &[rows, inner])?;
    let zero = g.constant(Dtype::Bf16, &[1, 1], 0.0)?;
    let out = g.where_(queries, &out, &zero)?;
    linear(g, "layer.attn.out_proj", &out, cfg.hidden, false, fp8)
}

/// `MiniMaxH3MLP`: fc2(silu(gate) * up) over fc1's [gate | up], SiLU and product in BF16.
fn mlp(g: &mut Graph, cfg: &H3Config, x: &Tensor, fp8: bool) -> Result<Tensor> {
    let hidden = linear(g, "layer.mlp.fc1", x, 2 * cfg.ffn, false, fp8)?;
    let gate = g.slice(&hidden, -1, 0, cfg.ffn)?;
    let up = g.slice(&hidden, -1, cfg.ffn, 2 * cfg.ffn)?;
    let gate = g.unary("silu", &gate)?;
    let act = g.mul(&gate, &up)?;
    linear(g, "layer.mlp.fc2", &act, cfg.hidden, false, fp8)
}

/// One DiT block over a packed sequence of `rows` (a multiple of 64): reads `hidden_in` [rows, H], the post-SiLU
/// timestep embeddings `adaln_input` [embeddings, t_dim] (unused rows of the bucket are ignored), `combined_indices`
/// [rows] I32 (= inverse index * 3 + token tag), the RoPE `rope_cache` [rows, rope_dim] BF16 (cos | sin halves) and
/// `live_rows` [1] I32; writes `hidden_out` [rows, H].
pub fn h3_block_graph(g: &mut Graph, cfg: &H3Config, rows: u64, embeddings: u64, fp8: bool) -> Result<()> {
    assert!(rows % ROW_ALIGNMENT == 0, "H3 block rows {rows} are not a multiple of {ROW_ALIGNMENT}");
    let x = g.input("hidden_in", Dtype::Bf16, &[rows, cfg.hidden])?;
    let embeds = g.input("adaln_input", Dtype::Bf16, &[embeddings, cfg.time_embed_dim])?;
    let indices = g.input("combined_indices", Dtype::I32, &[rows])?;
    let rope_cache = g.input("rope_cache", Dtype::Bf16, &[rows, cfg.rope_dim])?;
    let live = g.input("live_rows", Dtype::I32, &[1])?;
    let out = g.input("hidden_out", Dtype::Bf16, &[rows, cfg.hidden])?;

    let table = adaln_table(g, cfg, &embeds, 1, fp8)?;
    let msa = modulation(g, cfg, &table, &indices, SHIFT_MSA)?;
    let mlp_mod = modulation(g, cfg, &table, &indices, SHIFT_MLP)?;
    let h = norm_modulate(g, &x, "norm1", cfg.norm_eps, &msa)?;
    let h = attention(g, cfg, &h, &rope_cache, &live, fp8, None, None)?;
    let x = gated_residual(g, &x, &h, &msa)?;
    let h = norm_modulate(g, &x, "norm2", cfg.norm_eps, &mlp_mod)?;
    let h = mlp(g, cfg, &h, fp8)?;
    let x = gated_residual(g, &x, &h, &mlp_mod)?;
    g.cast_into(&x, &out)
}

/// TP: this rank's AdaLN columns, `adaln_input` [embeddings, t_dim] -> `adaln_local` [embeddings, 3 * 6H / tp].
pub fn h3_adaln_graph(g: &mut Graph, cfg: &H3Config, embeddings: u64, tp: u64, fp8: bool) -> Result<()> {
    let embeds = g.input("adaln_input", Dtype::Bf16, &[embeddings, cfg.time_embed_dim])?;
    let out = g.input("adaln_local", Dtype::Bf16, &[embeddings, cfg.adaln_features() / tp])?;
    let table = adaln_table(g, cfg, &embeds, tp, fp8)?;
    g.cast_into(&table, &out)
}

/// TP: norm1 -> scale/shift -> this rank's heads -> its out-projection partial sum `attn_partial` [rows, H] (the
/// caller all-reduces it). Reads `hidden_in`, the gathered `adaln_<rank>` tables, `combined_indices`, `rope_cache`
/// and `live_rows` as `h3_block_graph`.
/// `sparse`: block-sparse attention (`FlashSparse`), the `attention_sparse` recipes; `row_shift`: the
/// `attention_seed` / `attention_shift` recipes (`RowShift`).
pub fn h3_attention_graph(
    g: &mut Graph,
    cfg: &H3Config,
    rows: u64,
    embeddings: u64,
    tp: u64,
    fp8: bool,
    sparse: Option<FlashSparse>,
    row_shift: Option<RowShift>,
) -> Result<()> {
    assert!(rows % ROW_ALIGNMENT == 0, "H3 block rows {rows} are not a multiple of {ROW_ALIGNMENT}");
    let local = cfg.shard(tp).expect("the caller checks the TP split");
    let x = g.input("hidden_in", Dtype::Bf16, &[rows, cfg.hidden])?;
    let indices = g.input("combined_indices", Dtype::I32, &[rows])?;
    let rope_cache = g.input("rope_cache", Dtype::Bf16, &[rows, cfg.rope_dim])?;
    let live = g.input("live_rows", Dtype::I32, &[1])?;
    let out = g.input("attn_partial", Dtype::Bf16, &[rows, cfg.hidden])?;
    let table = gathered_table(g, cfg, embeddings, tp)?;
    let shift = modulation_rows(g, cfg, &table, &indices, SHIFT_MSA)?;
    let scale_plus_one = modulation_rows(g, cfg, &table, &indices, SCALE_MSA)?;
    let weight = g.input("layer.norm1.weight", Dtype::Bf16, &[cfg.hidden])?;
    let normed = rms_norm(g, &x, &weight, cfg.norm_eps)?;
    let scaled = g.mul(&normed, &scale_plus_one)?;
    let h = g.add(&scaled, &shift)?;
    let h = attention(g, &local, &h, &rope_cache, &live, fp8, sparse, row_shift)?;
    g.cast_into(&h, &out)
}

/// The flash attention a dense TP attention runs as three recipe kinds: `attention_qkv` (norm1, scale/shift, the
/// rank's q, k, v), `attention_flash` once a head (`flash_attention_tiled` with SRAM rings) and `attention_out`.
#[derive(Clone, Copy, Debug)]
pub struct FlashTileSpec {
    pub query_rows: u64,
    pub key_rows: u64,
    /// 2^x linear in the mantissa (`minimax_h3_exp2_cols_lin_f16`) rather than the quadratic.
    pub linear: bool,
}

/// TP `attention_qkv`: as `h3_attention_graph` up to the projections; writes `q_heads` (log2 units), `k_heads` and
/// `v_heads` [1, heads, rows, d] BF16, v zeroed past `live_rows` (a zero probability times a non-finite padding
/// value is NaN in P v).
pub fn h3_attention_qkv_graph(g: &mut Graph, cfg: &H3Config, rows: u64, embeddings: u64, tp: u64, fp8: bool) -> Result<()> {
    assert!(rows % ROW_ALIGNMENT == 0, "H3 block rows {rows} are not a multiple of {ROW_ALIGNMENT}");
    let local = cfg.shard(tp).expect("the caller checks the TP split");
    let x = g.input("hidden_in", Dtype::Bf16, &[rows, cfg.hidden])?;
    let indices = g.input("combined_indices", Dtype::I32, &[rows])?;
    let rope_cache = g.input("rope_cache", Dtype::Bf16, &[rows, cfg.rope_dim])?;
    let live = g.input("live_rows", Dtype::I32, &[1])?;
    let shape = [1, local.heads, rows, cfg.head_dim];
    let outs = [
        g.input("q_heads", Dtype::Bf16, &shape)?,
        g.input("k_heads", Dtype::Bf16, &shape)?,
        g.input("v_heads", Dtype::Bf16, &shape)?,
    ];
    let table = gathered_table(g, cfg, embeddings, tp)?;
    let shift = modulation_rows(g, cfg, &table, &indices, SHIFT_MSA)?;
    let scale_plus_one = modulation_rows(g, cfg, &table, &indices, SCALE_MSA)?;
    let weight = g.input("layer.norm1.weight", Dtype::Bf16, &[cfg.hidden])?;
    let normed = rms_norm(g, &x, &weight, cfg.norm_eps)?;
    let scaled = g.mul(&normed, &scale_plus_one)?;
    let h = g.add(&scaled, &shift)?;
    let [q, k, v] = project_qkv(g, &local, &h, &rope_cache, fp8)?;
    let queries = live_rows_mask(g, rows, 0, &live)?;
    let keys = g.reshape(&queries, &[1, 1, rows, 1])?;
    let zero_v = g.constant(Dtype::Bf16, &[1, 1, 1, 1], 0.0)?;
    let v = g.where_(&keys, &v, &zero_v)?;
    for (x, out) in [q, k, v].iter().zip(&outs) {
        g.cast_into(x, out)?;
    }
    Ok(())
}

/// TP `attention_flash`: one head, `q_head`, `k_head`, `v_head` [1, 1, rows, d] BF16 (q in log2 units) over the keys
/// before `live_rows`, to `o_head` [1, 1, rows, d] BF16, through the rings "sram_s0", "sram_s1", "sram_p0", "sram_p1"
/// the launch binds in SRAM. Compile with the graph compiler's own SRAM use off (SRAM_SLICER_MAX_CAPACITY_BYTES=0).
pub fn h3_attention_flash_graph(g: &mut Graph, rows: u64, head_dim: u64, spec: FlashTileSpec) -> Result<()> {
    let shape = [1, 1, rows, head_dim];
    let q = g.input("q_head", Dtype::Bf16, &shape)?;
    let k = g.input("k_head", Dtype::Bf16, &shape)?;
    let v = g.input("v_head", Dtype::Bf16, &shape)?;
    let live = g.input("live_rows", Dtype::I32, &[1])?;
    let out = g.input("o_head", Dtype::Bf16, &shape)?;
    let tiles = FlashTiles::new_transposed(g, spec.query_rows, spec.key_rows, true)?.linear(spec.linear);
    let o = flash_attention_tiled(g, &q, &k, &v, &live, &tiles)?;
    g.cast_into(&o, &out)
}

/// TP `attention_out`: `o_heads` [1, heads, rows, d] BF16 to the out projection's partial sum `attn_partial` [rows, H].
pub fn h3_attention_out_graph(g: &mut Graph, cfg: &H3Config, rows: u64, tp: u64, fp8: bool) -> Result<()> {
    let local = cfg.shard(tp).expect("the caller checks the TP split");
    let o = g.input("o_heads", Dtype::Bf16, &[1, local.heads, rows, cfg.head_dim])?;
    let live = g.input("live_rows", Dtype::I32, &[1])?;
    let out = g.input("attn_partial", Dtype::Bf16, &[rows, cfg.hidden])?;
    let queries = live_rows_mask(g, rows, 0, &live)?;
    let h = out_project(g, &local, &o, &queries, fp8)?;
    g.cast_into(&h, &out)
}

/// TP: `hidden_mid` = `hidden_in` + gate_msa * `attn_out` (the all-reduced attention), then norm2 -> scale/shift ->
/// this rank's MLP columns -> its fc2 partial sum `mlp_partial` [rows, H] (all-reduced by the caller).
pub fn h3_mlp_graph(g: &mut Graph, cfg: &H3Config, rows: u64, embeddings: u64, tp: u64, fp8: bool) -> Result<()> {
    assert!(rows % ROW_ALIGNMENT == 0, "H3 block rows {rows} are not a multiple of {ROW_ALIGNMENT}");
    let local = cfg.shard(tp).expect("the caller checks the TP split");
    let x = g.input("hidden_in", Dtype::Bf16, &[rows, cfg.hidden])?;
    let attn = g.input("attn_out", Dtype::Bf16, &[rows, cfg.hidden])?;
    let indices = g.input("combined_indices", Dtype::I32, &[rows])?;
    let mid = g.input("hidden_mid", Dtype::Bf16, &[rows, cfg.hidden])?;
    let out = g.input("mlp_partial", Dtype::Bf16, &[rows, cfg.hidden])?;
    let table = gathered_table(g, cfg, embeddings, tp)?;
    let gate = modulation_rows(g, cfg, &table, &indices, GATE_MSA)?;
    let gated = g.mul(&gate, &attn)?;
    let x = g.add(&x, &gated)?;
    g.cast_into(&x, &mid)?;
    let mlp_mod = modulation(g, cfg, &table, &indices, SHIFT_MLP)?;
    let h = norm_modulate(g, &x, "norm2", cfg.norm_eps, &mlp_mod)?;
    let h = mlp(g, &local, &h, fp8)?;
    g.cast_into(&h, &out)
}

/// TP: `hidden_out` = `hidden_mid` + gate_mlp * `mlp_out` (the all-reduced MLP).
pub fn h3_finish_graph(g: &mut Graph, cfg: &H3Config, rows: u64, embeddings: u64, tp: u64) -> Result<()> {
    assert!(rows % ROW_ALIGNMENT == 0, "H3 block rows {rows} are not a multiple of {ROW_ALIGNMENT}");
    let mid = g.input("hidden_mid", Dtype::Bf16, &[rows, cfg.hidden])?;
    let mlp_out = g.input("mlp_out", Dtype::Bf16, &[rows, cfg.hidden])?;
    let indices = g.input("combined_indices", Dtype::I32, &[rows])?;
    let out = g.input("hidden_out", Dtype::Bf16, &[rows, cfg.hidden])?;
    let table = gathered_table(g, cfg, embeddings, tp)?;
    let gate = modulation_rows(g, cfg, &table, &indices, GATE_MLP)?;
    let gated = g.mul(&gate, &mlp_out)?;
    let x = g.add(&mid, &gated)?;
    g.cast_into(&x, &out)
}
