//! Compiles MiniMax-H3 DiT blocks ahead of time, with no card, plus `manifest.json`. At TP1 one recipe a precision and
//! packed-row bucket (a launch binds one block's weights, so one recipe serves all 50); at TP > 1 a block is the
//! AdaLN-column recipe (row-independent), the attention and finish recipes a bucket and the MLP recipe at half the
//! bucket, all-reduced in between (`aot::h3`).

use clap::Parser;
use rayon::prelude::*;
use sglang_hpu_moe::aot::h3::{
    FlashSparse, FlashTileSpec, FlashTopK, FlashWindow, H3Config, RowShift, KEY_TAIL, ROW_ALIGNMENT, h3_adaln_graph,
    h3_attention_flash_graph, h3_attention_graph, h3_attention_out_graph, h3_attention_qkv_graph, h3_block_graph,
    h3_finish_graph, h3_mlp_graph,
};
use sglang_hpu_moe::aot::ops::Graph;
use sglang_hpu_moe::synapse::{check, ffi};
use sha2::{Digest, Sha256};
use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(about = "Card-free ahead-of-time compile of MiniMax-H3 DiT blocks for Gaudi2")]
struct Args {
    /// The transformer's config.json.
    config: PathBuf,
    /// Where the recipes and manifest.json go.
    out: PathBuf,
    /// Packed-sequence row buckets (multiples of 64; the live rows a launch attends are an input).
    #[arg(long, value_delimiter = ',', required = true)]
    rows: Vec<u64>,
    /// Precisions: bf16, fp8 (FP8 linears with per-channel weight and per-row activation scales).
    #[arg(long, value_delimiter = ',', default_value = "bf16,fp8")]
    precisions: Vec<String>,
    /// Timestep-embedding rows the AdaLN projection takes (unique timesteps of a step, padded).
    #[arg(long, default_value_t = 4)]
    embeddings: u64,
    /// Tensor-parallel ranks the recipes are sharded for (each rank holds 1/tp of the heads, MLP and AdaLN columns).
    #[arg(long, default_value_t = 1)]
    tp: u64,
    /// Buckets compiled at once.
    #[arg(long, default_value_t = 4)]
    jobs: usize,
    /// Also compile block-sparse attention (`attention_sparse`, TP > 1): PREFIX,RADIUS rows (`FlashWindow`).
    #[arg(long, value_delimiter = ',')]
    sparse_window: Option<Vec<u64>>,
    /// Or data-chosen block-sparse attention: PREFIX,BLOCK,KEEP_PERMILLE[,QUERY_CHUNK[,LOCAL]] (`FlashTopK`).
    #[arg(long, value_delimiter = ',', conflicts_with = "sparse_window")]
    sparse_topk: Option<Vec<u64>>,
    /// Also compile attention_seed and attention_shift (TP > 1): the softmax shift carried over from the previous
    /// forward's row maxima, one pass over the scores (`RowShift`).
    #[arg(long)]
    row_shift: bool,
    /// Dense TP attention as flash attention through SRAM tiles: QUERY_ROWS,KEY_ROWS,LINEAR (`FlashTileSpec`;
    /// LINEAR 1 for 2^x linear in the mantissa, 0 for the quadratic). Compiles attention_qkv, attention_flash (one
    /// head, launched per head) and attention_out instead of attention.
    #[arg(long, value_delimiter = ',')]
    flash_tiles: Option<Vec<u64>>,
    /// Internal: compile only the attention_flash recipes and list them in flash-recipes.json (the parent runs this
    /// child with the graph compiler's own SRAM use off, which is process-wide configuration).
    #[arg(long, hide = true)]
    flash_only: bool,
}

/// The graph compiler settings an attention_flash recipe needs: no SRAM of its own (the launch binds the rings there).
const FLASH_COMPILE_ENV: [(&str, &str); 2] = [("ENABLE_EXPERIMENTAL_FLAGS", "1"), ("SRAM_SLICER_MAX_CAPACITY_BYTES", "0")];

fn sha256(path: &std::path::Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect())
}

/// The libSynapse this process loaded (the one that compiles the recipes).
fn synapse_library() -> Result<std::path::PathBuf, String> {
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    // SAFETY: a function address of the loaded library and an out-struct.
    if unsafe { libc::dladdr(ffi::synInitialize as *const libc::c_void, &mut info) } == 0 || info.dli_fname.is_null() {
        return Err("cannot locate the loaded libSynapse".into());
    }
    // SAFETY: dladdr returned a NUL-terminated path.
    let name = unsafe { CStr::from_ptr(info.dli_fname) }.to_string_lossy().into_owned();
    std::fs::canonicalize(&name).map_err(|e| format!("{name}: {e}"))
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let config = H3Config::from_json(&std::fs::read_to_string(&args.config).map_err(|e| e.to_string())?)?;
    let alignment = if args.tp == 1 { ROW_ALIGNMENT } else { 2 * ROW_ALIGNMENT };
    if let Some(bad) = args.rows.iter().find(|&&r| r == 0 || r % alignment != 0) {
        return Err(format!("row bucket {bad} is not a positive multiple of {alignment} (TP buckets split in halves)"));
    }
    if let Some(bad) = args.precisions.iter().find(|p| !matches!(p.as_str(), "bf16" | "fp8")) {
        return Err(format!("unknown precision {bad} (bf16, fp8)"));
    }
    let kernels = std::env::var("GC_KERNEL_PATH").map_err(|_| "GC_KERNEL_PATH must name the TPC kernel library")?;
    let identity = serde_json::json!({
        "config_sha256": sha256(&args.config)?,
        "kernel_library_sha256": sha256(std::path::Path::new(&kernels))?,
        "synapse_sha256": sha256(&synapse_library()?)?,
    });
    std::fs::create_dir_all(&args.out).map_err(|e| e.to_string())?;
    // SAFETY: process-wide initialization; no device is acquired.
    unsafe { check("synInitialize", ffi::synInitialize()).map_err(|e| e.to_string())? };
    config.shard(args.tp)?;
    if args.sparse_window.as_ref().is_some_and(|w| w.len() != 2) {
        return Err("--sparse-window takes PREFIX,RADIUS".into());
    }
    if args.sparse_topk.as_ref().is_some_and(|t| !(3..=5).contains(&t.len())) {
        return Err("--sparse-topk takes PREFIX,BLOCK,KEEP_PERMILLE[,QUERY_CHUNK[,LOCAL]]".into());
    }
    let window = args
        .sparse_window
        .as_ref()
        .map(|w| FlashSparse::Window(FlashWindow { prefix: w[0], radius: w[1] }))
        .or(args.sparse_topk.as_ref().map(|t| {
            FlashSparse::TopK(FlashTopK {
                prefix: t[0],
                block: t[1],
                keep_permille: t[2] as u32,
                query_chunk: t.get(3).copied().unwrap_or(0),
                local: t.get(4).copied().unwrap_or(0),
            })
        }));
    if args.row_shift && args.tp == 1 {
        return Err("--row-shift compiles TP attention recipes; TP1 blocks have none".into());
    }
    if window.is_some() && args.tp == 1 {
        return Err("sparse attention compiles TP attention recipes; TP1 blocks have none".into());
    }
    let flash = match args.flash_tiles.as_deref() {
        None => None,
        Some([q, k, l]) if q % 128 == 0 && *k > 0 && *l <= 1 && args.tp > 1 => {
            Some(FlashTileSpec { query_rows: *q, key_rows: *k, linear: *l == 1 })
        }
        Some(_) => return Err("--flash-tiles takes QUERY_ROWS (a multiple of 128),KEY_ROWS,LINEAR (0 or 1), TP > 1".into()),
    };
    if flash.is_some() && args.row_shift {
        return Err("--flash-tiles and --row-shift are two dense attentions; pick one".into());
    }
    if args.flash_only {
        let unset: Vec<_> = FLASH_COMPILE_ENV.iter().filter(|(k, v)| std::env::var(k).ok().as_deref() != Some(*v)).collect();
        if flash.is_none() || !unset.is_empty() {
            return Err(format!("--flash-only is h3_aot's own child: needs --flash-tiles and {FLASH_COMPILE_ENV:?}"));
        }
    }
    // (kind, precision, rows): rows 0 for the row-independent AdaLN projection.
    let mut units: Vec<(&str, &str, u64)> = Vec::new();
    for precision in &args.precisions {
        if args.tp == 1 {
            units.extend(args.rows.iter().map(|&r| ("block", precision.as_str(), r)));
            continue;
        }
        if !args.flash_only {
            units.push(("adaln", precision.as_str(), 0));
        }
        // The MLP runs a row half at a time (its partial sums all-reduce while the other half computes).
        for &rows in &args.rows {
            if args.flash_only {
                units.push(("attention_flash", precision.as_str(), rows));
                continue;
            }
            let dense: &[&str] = if flash.is_some() { &["attention_qkv", "attention_out"] } else { &["attention"] };
            units.extend(dense.iter().chain(["finish"].iter()).map(|&kind| (kind, precision.as_str(), rows)));
            // Top-k blocks must tile the bucket past the prefix; other buckets get no sparse recipe, so a sparse
            // request there fails in the driver ("no AOT recipe").
            let tiles = |t: FlashTopK| rows % t.block == 0 && rows >= t.prefix + 2 * t.block;
            match window {
                Some(FlashSparse::TopK(t)) if !tiles(t) => {}
                Some(_) => units.push(("attention_sparse", precision.as_str(), rows)),
                None => {}
            }
            if args.row_shift {
                units.extend(["attention_seed", "attention_shift"].iter().map(|&kind| (kind, precision.as_str(), rows)));
            }
            units.push(("mlp", precision.as_str(), rows / 2));
        }
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(args.jobs).build().map_err(|e| e.to_string())?;
    let compile = |&(kind, precision, rows): &(&str, &str, u64)| -> Result<serde_json::Value, String> {
        let started = Instant::now();
        let tp = args.tp;
        let name = if tp == 1 { format!("{kind}-{precision}-{rows}") } else { format!("tp{tp}-{kind}-{precision}-{rows}") };
        let fp8 = precision == "fp8";
        let mut graph = Graph::new().map_err(|e| e.to_string())?;
        let built = match kind {
            "block" => h3_block_graph(&mut graph, &config, rows, args.embeddings, fp8),
            "adaln" => h3_adaln_graph(&mut graph, &config, args.embeddings, tp, fp8),
            "attention" => h3_attention_graph(&mut graph, &config, rows, args.embeddings, tp, fp8, None, None),
            "attention_sparse" => h3_attention_graph(&mut graph, &config, rows, args.embeddings, tp, fp8, window, None),
            "attention_seed" => {
                h3_attention_graph(&mut graph, &config, rows, args.embeddings, tp, fp8, None, Some(RowShift::Seed))
            }
            "attention_shift" => {
                h3_attention_graph(&mut graph, &config, rows, args.embeddings, tp, fp8, None, Some(RowShift::Shift))
            }
            "mlp" => h3_mlp_graph(&mut graph, &config, rows, args.embeddings, tp, fp8),
            "attention_qkv" => h3_attention_qkv_graph(&mut graph, &config, rows, args.embeddings, tp, fp8),
            "attention_flash" => h3_attention_flash_graph(&mut graph, rows, config.head_dim, flash.unwrap()),
            "attention_out" => h3_attention_out_graph(&mut graph, &config, rows, tp, fp8),
            _ => h3_finish_graph(&mut graph, &config, rows, args.embeddings, tp),
        };
        built.map_err(|e| format!("{name}: {e}"))?;
        let recipe = graph.compile(&name).map_err(|e| format!("{name}: {e}"))?;
        let path = args.out.join(format!("{name}.recipe"));
        let c_path = CString::new(path.to_string_lossy().into_owned()).unwrap();
        // SAFETY: a live recipe and a NUL-terminated path.
        unsafe {
            check("synRecipeSerialize", ffi::synRecipeSerialize(recipe, c_path.as_ptr())).map_err(|e| e.to_string())?;
            ffi::synRecipeDestroy(recipe);
        }
        let seconds = started.elapsed().as_secs_f64();
        println!("{name}: compiled in {seconds:.1} s");
        Ok(serde_json::json!({"kind": kind, "precision": precision, "tp": tp, "rows": rows,
                              "file": format!("{name}.recipe"), "compile_seconds": seconds}))
    };
    let started = Instant::now();
    // The flash recipes in a child with the graph compiler's SRAM off, alongside this process's own compiles.
    let child = match flash {
        Some(_) if !args.flash_only => {
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            let mut command = std::process::Command::new(exe);
            command.args(std::env::args_os().skip(1)).arg("--flash-only").envs(FLASH_COMPILE_ENV);
            Some(command.spawn().map_err(|e| format!("h3_aot --flash-only: {e}"))?)
        }
        _ => None,
    };
    let mut recipes = pool.install(|| units.par_iter().map(compile).collect::<Result<Vec<_>, String>>())?;
    if args.flash_only {
        let list = serde_json::to_string_pretty(&recipes).unwrap();
        return std::fs::write(args.out.join("flash-recipes.json"), list).map_err(|e| e.to_string());
    }
    if let Some(mut child) = child {
        let status = child.wait().map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("h3_aot --flash-only failed: {status}"));
        }
        let listed = args.out.join("flash-recipes.json");
        let text = std::fs::read_to_string(&listed).map_err(|e| format!("{}: {e}", listed.display()))?;
        let flash_recipes: Vec<serde_json::Value> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        recipes.extend(flash_recipes);
        std::fs::remove_file(&listed).map_err(|e| e.to_string())?;
    }
    println!("{} recipes in {:.1} s", recipes.len(), started.elapsed().as_secs_f64());
    let manifest = serde_json::json!({
        "model": "minimax_h3",
        "identity": identity,
        "embeddings": args.embeddings,
        "tp": args.tp,
        // What the serving side checks the live module against (`MiniMaxH3DiTArchConfig`).
        "arch": {
            "hidden_size": config.hidden, "num_attention_heads": config.heads, "attention_head_dim": config.head_dim,
            "ffn_hidden_size": config.ffn, "time_embed_dim": config.time_embed_dim, "rope_dim": config.rope_dim,
            "norm_eps": config.norm_eps, "qk_norm_eps": config.qk_norm_eps,
        },
        "row_alignment": ROW_ALIGNMENT,
        // A bucket of R rows takes a live length in (R - key_tail, R].
        "key_tail": KEY_TAIL,
        // Exact attention through the kernel library's exp2 kernel (aot::h3::flash_attention).
        "attention": "flash_exp2",
        // attention_sparse recipes' FlashSparse, if compiled.
        "sparse_window": match window {
            Some(FlashSparse::Window(w)) => serde_json::json!({"prefix": w.prefix, "radius": w.radius}),
            Some(FlashSparse::TopK(t)) => {
                serde_json::json!({"topk": true, "prefix": t.prefix, "block": t.block, "keep_permille": t.keep_permille,
                    "query_chunk": t.query_chunk, "local": t.local})
            }
            None => serde_json::Value::Null,
        },
        // attention_seed / attention_shift recipes compiled (RowShift).
        "row_shift": args.row_shift,
        // attention_qkv / attention_flash / attention_out recipes compiled (FlashTileSpec), in place of attention.
        "flash_tiles": flash.map(|f| serde_json::json!({"query_rows": f.query_rows, "key_rows": f.key_rows,
            "linear": f.linear})),
        "recipes": recipes,
    });
    std::fs::write(args.out.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).map_err(|e| e.to_string())?;
    Ok(())
}
