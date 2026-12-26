//! Card-free recipes of MiniMax-H3's attention at one rank's shape, for timing and comparing variants with
//! devtools/hpu/minimax_h3_recipe_bench.py. Each binds q, k, v [1, heads, rows, head_dim] BF16 and writes `out` of
//! the same shape (BF16), so two variants' outputs compare one-for-one on the same inputs.
//!
//!   h3_attention_probe OUT.recipe VARIANT --rows 32640 [--heads 28] [--head-dim 128] [--softmax 0]
//!
//! Variants: sdpa (inference SDPA over every key), stats (SDPA keeping row statistics), flash (the served
//! `aot::h3::flash_attention` of `q_log2` (q times the softmax scale and log2(e)), binding `live` I32 [1]; compile under the H3 kernel library;
//! --chunk sets its query rows a softmax node), flash_cast (flash with the softmax kernel replaced by a cast: the MME
//! and its HBM traffic without the TPC's arithmetic; its output is not attention), fp8 (q, k, v
//! quantized per tensor in-graph, FP8 SDPA), gemm (a [rows, 5376] x [10752, 5376]^T BF16 GEMM: the MME rate at a
//! QKV shard's shape, binding x and w). --softmax is `SdpaSoftmaxMode_t` (0 exact, 1 HF8_1B, 2 HF8_1C, 3 fast BF16,
//! 4 FP32). op_<exp|max|sum|softmax|exp2>[_f32|_f16]: one TPC op over a [rows, rows] matrix (exp2: the H3 kernel, binding
//! live; with _f16 its input is bound as is, so op_exp2_f16 and op_exp_f16 move the same bytes).

use clap::Parser;
use sglang_hpu_moe::aot::h3::{
    flash_attention_tiled, flash_attention_with, FlashSoftmax, FlashSparse, FlashTiles, FlashTopK, FlashWindow,
    FLASH_QUERY_CHUNK,
};
use sglang_hpu_moe::aot::ops::{Dtype, Graph, SdpaOptions};
use sglang_hpu_moe::synapse::{check, ffi};
use std::ffi::CString;

#[derive(Parser, Debug)]
struct Args {
    out: String,
    variant: String,
    #[arg(long)]
    rows: u64,
    #[arg(long, default_value_t = 28)]
    heads: u64,
    #[arg(long, default_value_t = 128)]
    head_dim: u64,
    #[arg(long, default_value_t = 0)]
    softmax: u32,
    /// flash: query rows a softmax node takes.
    #[arg(long, default_value_t = FLASH_QUERY_CHUNK)]
    chunk: u64,
    /// flash: block-sparse PREFIX,RADIUS rows (`FlashWindow`).
    #[arg(long, value_delimiter = ',')]
    window: Option<Vec<u64>>,
    /// op_*: keys a row (default: --rows, a square score matrix).
    #[arg(long)]
    keys: Option<u64>,
    /// flash_tiled: QUERY_ROWS,KEY_ROWS of a tile (scores and probabilities in the sram_* ring buffers).
    #[arg(long, value_delimiter = ',', default_value = "1280,3840")]
    tile: Vec<u64>,
    /// flash: top-k block-sparse PREFIX,BLOCK,KEEP_PERMILLE (`FlashTopK`).
    #[arg(long, value_delimiter = ',')]
    topk: Option<Vec<u64>>,
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    // SAFETY: process-wide initialization; no device is acquired.
    unsafe { check("synInitialize", ffi::synInitialize()).map_err(|e| e.to_string())? };
    let mut g = Graph::new().map_err(|e| e.to_string())?;
    build(&mut g, &args).map_err(|e| e.to_string())?;
    let recipe = g.compile(&args.variant).map_err(|e| e.to_string())?;
    let path = CString::new(args.out.clone()).unwrap();
    // SAFETY: a live recipe and a NUL-terminated path.
    unsafe { check("synRecipeSerialize", ffi::synRecipeSerialize(recipe, path.as_ptr())).map_err(|e| e.to_string())? };
    println!("{}: {} rows x {} heads, softmax mode {}", args.out, args.rows, args.heads, args.softmax);
    Ok(())
}

fn build(g: &mut Graph, args: &Args) -> sglang_hpu_moe::synapse::Result<()> {
    let (rows, heads, d) = (args.rows, args.heads, args.head_dim);
    if args.variant == "gemm" {
        let x = g.input("x", Dtype::Bf16, &[rows, 5376])?;
        let w = g.input("w", Dtype::Bf16, &[10752, 5376])?;
        let out = g.input("out", Dtype::Bf16, &[rows, 10752])?;
        let y = g.bmm(&x, &w, true)?;
        return g.cast_into(&y, &out);
    }
    // A flash tile's two products alone: rows = keys of the tile, --keys = its queries.
    if args.variant == "gemm_st" || args.variant == "gemm_pv" {
        let queries = args.keys.unwrap_or(rows);
        if args.variant == "gemm_st" {
            let k = g.input("k", Dtype::Bf16, &[rows, d])?;
            let q = g.input("q", Dtype::Bf16, &[queries, d])?;
            let out = g.input("out", Dtype::F16, &[rows, queries])?;
            return g.bmm_into(&k, &q, true, &out);
        }
        let p = g.input("p", Dtype::Bf16, &[rows, queries])?;
        let v = g.input("v", Dtype::Bf16, &[rows, d])?;
        let out = g.input("out", Dtype::F32, &[queries, d])?;
        let o = g.gemm_ta(&p, &v, Dtype::F32)?;
        return g.cast_into(&o, &out);
    }
    if let Some(op) = args.variant.strip_prefix("op_") {
        // One TPC op over x [rows, rows] (one head's score matrix) into out.
        let (dtype, op) = if let Some(o) = op.strip_suffix("_f32") {
            (Dtype::F32, o)
        } else if let Some(o) = op.strip_suffix("_f16") {
            (Dtype::F16, o)
        } else {
            (Dtype::Bf16, op)
        };
        let keys = args.keys.unwrap_or(rows);
        let x = g.input("x", dtype, &[rows, keys])?;
        let y = match op {
            "exp" => g.unary("exp", &x)?,
            "max" => g.amax(&x, &[-1], true)?,
            "sum" => g.sum(&x, &[-1], true)?,
            "softmax" => {
                let params = sglang_hpu_moe::synapse::params::root::ns_Softmax::Params { dim: 0 };
                let guid = if dtype == Dtype::F32 { "softmax_fwd_f32" } else { "softmax_fwd_bf16" };
                g.node(guid, &[Some(&x)], &[(dtype, &[rows, keys])], Some(&params))?.remove(0)
            }
            exp2 if exp2.starts_with("exp2") => {
                let scores = g.reshape(&x, &[1, 1, rows, keys])?;
                let scores = if dtype == Dtype::F16 { scores } else { g.cast(&scores, Dtype::F16)? };
                let live = g.input("live", Dtype::I32, &[1])?;
                // exp2cols: the transposed-tile kernel, x read as [keys, queries].
                if exp2 == "exp2cols" || exp2 == "exp2colslin" {
                    let guid = if exp2 == "exp2cols" { "minimax_h3_exp2_cols_f16" } else { "minimax_h3_exp2_cols_lin_f16" };
                    let (probs, sums, maxima) = g.exp2_cols_guid(guid, &x, &live)?;
                    let sums_out = g.input("sums", Dtype::F32, &[keys])?;
                    g.cast_into(&sums, &sums_out)?;
                    let maxima_out = g.input("maxima", Dtype::F32, &[keys])?;
                    g.cast_into(&maxima, &maxima_out)?;
                    let out = g.input("out", probs.dtype, &probs.shape.clone())?;
                    return g.cast_into(&probs, &out);
                }
                // exp2rowshift: the one-pass row kernel against a bound per-row shift.
                if exp2 == "exp2rowshift" {
                    let shift = g.input("row_shift", Dtype::F32, &[1, 1, rows, 1])?;
                    let (probs, sums, maxima) = g.exp2_rows_shift(&scores, &live, &shift)?;
                    let sums_out = g.input("sums", Dtype::F32, &[1, 1, rows, 1])?;
                    g.cast_into(&sums, &sums_out)?;
                    let maxima_out = g.input("maxima", Dtype::F32, &[1, 1, rows, 1])?;
                    g.cast_into(&maxima, &maxima_out)?;
                    let probs = g.reshape(&probs, &[rows, keys])?;
                    let out = g.input("out", probs.dtype, &probs.shape.clone())?;
                    return g.cast_into(&probs, &out);
                }
                // exp2shift: the key-sliceable kernel against a zero shift (its group maxima land in `sums`).
                if exp2 == "exp2shift" {
                    let shift = g.constant(Dtype::F32, &[1, 1, rows, 1], 0.0)?;
                    let (probs, group_max) = g.exp2_shift(&scores, &shift, &live)?;
                    let maxima = g.input("maxima", Dtype::F32, &[1, 1, rows, rows / 640])?;
                    g.cast_into(&group_max, &maxima)?;
                    let probs = g.reshape(&probs, &[rows, keys])?;
                    let out = g.input("out", probs.dtype, &probs.shape.clone())?;
                    return g.cast_into(&probs, &out);
                }
                // exp2v<N>: the experimental library's variant N.
                let (probs, sums) = match exp2.strip_prefix("exp2v") {
                    Some(n) => g.exp2_rows_guid(&format!("minimax_h3_exp2_rows_f16_v{n}"), &scores, &live)?,
                    None => g.exp2_rows(&scores, &live)?,
                };
                let sums_out = g.input("sums", Dtype::F32, &[1, 1, rows, 1])?;
                g.cast_into(&sums, &sums_out)?;
                g.reshape(&probs, &[rows, keys])?
            }
            other => panic!("unknown op {other}"),
        };
        // exp2 writes BF16 probabilities whatever its input.
        let out = g.input("out", y.dtype, &y.shape.clone())?;
        return g.cast_into(&y, &out);
    }
    let shape = [1, heads, rows, d];
    // flash takes q already in log2 units (the served graph folds the scale into the q norm), as `q_log2`.
    let q = g.input(if args.variant.starts_with("flash") { "q_log2" } else { "q" }, Dtype::Bf16, &shape)?;
    let k = g.input("k", Dtype::Bf16, &shape)?;
    let v = g.input("v", Dtype::Bf16, &shape)?;
    let out = g.input("out", Dtype::Bf16, &shape)?;
    let scale = (d as f32).powf(-0.5);
    let options = SdpaOptions { softmax_mode: args.softmax, ..Default::default() };
    let y = match args.variant.as_str() {
        "sdpa" => g.sdpa_with(&q, &k, &v, None, scale, options)?,
        "stats" => g.sdpa_with(&q, &k, &v, None, scale, SdpaOptions { stats: true, ..options })?,
        variant if variant == "flash" || variant == "flash_cast" || variant == "flash_stock" || variant == "flash_shift" || variant.starts_with("flash_rowshift") || variant.starts_with("flash_v") => {
            let live = g.input("live", Dtype::I32, &[1])?;
            // flash_v<N>: the served graph with the experimental library's kernel variant N.
            let softmax = match variant.strip_prefix("flash_v") {
                Some(n) => FlashSoftmax::Exp2Variant(n.parse().expect("flash_v<N>")),
                None if variant == "flash" => FlashSoftmax::Exp2,
                None if variant == "flash_stock" => FlashSoftmax::StockExpOnesSums,
                None if variant == "flash_shift" => FlashSoftmax::ShiftOnesSums,
                None if variant == "flash_rowshift" => FlashSoftmax::RowShift,
                None if variant == "flash_rowshift_exact" => FlashSoftmax::RowShiftExact,
                None => FlashSoftmax::CastOnly,
            };
            let sparse = args
                .window
                .as_ref()
                .map(|w| {
                    assert_eq!(w.len(), 2, "--window takes PREFIX,RADIUS");
                    FlashSparse::Window(FlashWindow { prefix: w[0], radius: w[1] })
                })
                .or(args.topk.as_ref().map(|t| {
                    assert!((3..=5).contains(&t.len()), "--topk takes PREFIX,BLOCK,KEEP_PERMILLE[,QUERY_CHUNK[,LOCAL]]");
                    FlashSparse::TopK(FlashTopK {
                        prefix: t[0],
                        block: t[1],
                        keep_permille: t[2] as u32,
                        query_chunk: t.get(3).copied().unwrap_or(0),
                        local: t.get(4).copied().unwrap_or(0),
                    })
                }));
            flash_attention_with(g, &q, &k, &v, &live, args.chunk, softmax, sparse)?
        }
        "flash_tiled" | "flash_tiled_t" | "flash_tiled_tl" | "flash_tiled_ts" | "flash_tiled_tsl" => {
            let live = g.input("live", Dtype::I32, &[1])?;
            let tiles = if args.variant != "flash_tiled" {
                // flash_tiled_ts: only the scores ring through SRAM.
                FlashTiles::new_transposed(g, args.tile[0], args.tile[1], !args.variant.starts_with("flash_tiled_ts"))?
                    .linear(args.variant.ends_with('l'))
            } else {
                FlashTiles::new(g, args.tile[0], args.tile[1])?
            };
            flash_attention_tiled(g, &q, &k, &v, &live, &tiles)?
        }
        "fp8" => {
            let (qf, q_scale) = quantize_tensor(g, &q)?;
            let (kf, k_scale) = quantize_tensor(g, &k)?;
            let (vf, v_scale) = quantize_tensor(g, &v)?;
            g.sdpa_fp8(&qf, &kf, &vf, &q_scale, &k_scale, &v_scale, scale, options)?
        }
        other => panic!("unknown variant {other}"),
    };
    g.cast_into(&y, &out)
}

/// `x` as E4M3 with one scale (its absolute max over 240) and that scale [1] F32.
fn quantize_tensor(g: &mut Graph, x: &sglang_hpu_moe::aot::ops::Tensor) -> sglang_hpu_moe::synapse::Result<(sglang_hpu_moe::aot::ops::Tensor, sglang_hpu_moe::aot::ops::Tensor)> {
    let magnitude = g.unary("abs", x)?;
    let dims: Vec<i64> = (0..x.rank() as i64).collect();
    let peak = g.amax(&magnitude, &dims, true)?;
    let peak = g.cast(&peak, Dtype::F32)?;
    let peak = g.reshape(&peak, &[1])?;
    let floor = g.constant(Dtype::F32, &[1], 1e-8)?;
    let peak = g.add(&peak, &floor)?;
    let scale = g.scale(&peak, 1.0 / 240.0)?;
    let inverse = g.unary("reciprocal", &scale)?;
    let xf = g.convert_to_fp8(x, &inverse)?;
    Ok((xf, scale))
}
