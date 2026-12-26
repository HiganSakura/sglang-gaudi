//! Compiles the Qwen4-35B-A3B prefill for every bucket of a serving profile, with no card: one recipe a layer kind
//! and shape (a launch binds a layer's weights, pool layer or KV buffers), plus `manifest.json`
//! (`hardware_backend/hpu/aot_qwen4.py` reads it). GC_KERNEL_PATH must name the flashinfer_gaudi kernel library
//! (the QSA selection kernels).

use clap::Parser;
use rayon::prelude::*;
use sglang_hpu_moe::aot::ops::{Dtype, Graph};
use sglang_hpu_moe::aot::qwen4::{
    Qwen4Config, Qwen4Layout, embed_graph, final_graph, prefill_gdn_graph, prefill_gdn_ple_graph, prefill_qsa_graph,
    probe_mix_graph, probe_moe_graph, probe_sparse_graph,
};
use sglang_hpu_moe::aot::qwen4_decode::{decode_gdn_graph, decode_head_graph, decode_qsa_graph};
use sglang_hpu_moe::synapse::{check, ffi};
use sha2::{Digest, Sha256};
use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(about = "Card-free ahead-of-time compile of the Qwen4 prefill for Gaudi2")]
struct Args {
    /// The checkpoint's config.json.
    config: PathBuf,
    /// Where the recipes and manifest.json go.
    out: PathBuf,
    /// Chunk buckets: token rows of one sequence's chunk (multiples of 64).
    #[arg(long, value_delimiter = ',')]
    tokens: Vec<u64>,
    /// Rows of each full-attention layer's KV buffers.
    #[arg(long)]
    kv_rows: u64,
    /// The KV buffers' element type: bf16 or fp8.
    #[arg(long, default_value = "fp8")]
    kv_dtype: String,
    /// GDN state slots a layer holds.
    #[arg(long)]
    slots: u64,
    /// The GDN state pool's type: f32 or bf16.
    #[arg(long, default_value = "f32")]
    ssm_dtype: String,
    /// Rows of the rotary cos/sin cache.
    #[arg(long, default_value_t = 1048576)]
    max_positions: u64,
    /// Key buckets of the QSA layers: the request lengths (with the chunk) a recipe takes.
    #[arg(long, value_delimiter = ',')]
    keys: Vec<u64>,
    /// Columns of the request table (`req_to_token`).
    #[arg(long)]
    request_width: u64,
    /// Decode batch buckets (requests a step).
    #[arg(long, value_delimiter = ',')]
    batches: Vec<u64>,
    /// Decode request-table widths (`qsa_backend.DECODE_WIDTHS` and the context).
    #[arg(long, value_delimiter = ',')]
    widths: Vec<u64>,
    /// Rows of the indexer's pending ring and of its compressed-key buffer.
    #[arg(long)]
    ring_rows: u64,
    #[arg(long)]
    compressed_rows: u64,
    /// Only these recipe kinds (default: all).
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Buckets compiled at once.
    #[arg(long, default_value_t = 8)]
    jobs: usize,
}

fn sha256(path: &std::path::Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect())
}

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

fn dtype(name: &str) -> Result<Dtype, String> {
    match name {
        "bf16" => Ok(Dtype::Bf16),
        "fp8" => Ok(Dtype::Fp8),
        "f32" => Ok(Dtype::F32),
        other => Err(format!("unknown type {other}")),
    }
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let config = Qwen4Config::from_json(&std::fs::read_to_string(&args.config).map_err(|e| e.to_string())?)?;
    let kernels = std::env::var("GC_KERNEL_PATH").map_err(|_| "GC_KERNEL_PATH must name the flashinfer_gaudi kernel library")?;
    let identity = serde_json::json!({
        "config_sha256": sha256(&args.config)?,
        "kernel_library_sha256": sha256(std::path::Path::new(&kernels))?,
        "synapse_sha256": sha256(&synapse_library()?)?,
    });
    let layout = Qwen4Layout {
        slots: args.slots,
        kv_rows: args.kv_rows,
        kv_dtype: dtype(&args.kv_dtype)?,
        ssm_dtype: dtype(&args.ssm_dtype)?,
        max_positions: args.max_positions,
        ring_rows: args.ring_rows,
        compressed_rows: args.compressed_rows,
        request_rows: args.ring_rows / 4,
        request_width: args.request_width,
    };
    std::fs::create_dir_all(&args.out).map_err(|e| e.to_string())?;
    // SAFETY: process-wide initialization; no device is acquired.
    unsafe { check("synInitialize", ffi::synInitialize()).map_err(|e| e.to_string())? };
    let wanted = |kind: &str| args.only.is_empty() || args.only.iter().any(|o| o == kind);
    let mut buckets: Vec<(&str, u64, u64)> = Vec::new();
    for &t in &args.tokens {
        if t % 64 != 0 {
            return Err(format!("chunk bucket {t} is not a multiple of 64"));
        }
        for kind in ["embed", "final", "prefill_gdn", "prefill_gdn_ple"] {
            if wanted(kind) {
                buckets.push((kind, t, 0));
            }
        }
        // Component probes, only when asked for.
        for kind in ["probe_mix", "probe_moe", "probe_sparse"] {
            if args.only.iter().any(|o| o == kind) {
                buckets.push((kind, t, 0));
            }
        }
        if wanted("prefill_qsa") {
            buckets.extend(args.keys.iter().map(|&k| ("prefill_qsa", t, k)));
        }
    }
    for &b in &args.batches {
        if wanted("decode_gdn") {
            buckets.push(("decode_gdn", b, 0));
            buckets.push(("decode_gdn_ple", b, 0));
            buckets.push(("final", b, 0));
        }
        for &w in &args.widths {
            if wanted("decode_head") {
                buckets.push(("decode_head", b, w));
            }
            if wanted("decode_qsa") {
                buckets.push(("decode_qsa", b, w));
            }
        }
    }
    buckets.sort();
    buckets.dedup();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(args.jobs).build().map_err(|e| e.to_string())?;
    let compile = |&(kind, first, second): &(&str, u64, u64)| -> Result<serde_json::Value, String> {
        let started = Instant::now();
        let name = format!("{kind}-{first}-{second}");
        let mut graph = Graph::new().map_err(|e| e.to_string())?;
        match kind {
            "embed" => embed_graph(&mut graph, &config, &layout, first),
            "final" => final_graph(&mut graph, &config, first),
            "prefill_gdn" => prefill_gdn_graph(&mut graph, &config, &layout, first),
            "prefill_gdn_ple" => prefill_gdn_ple_graph(&mut graph, &config, &layout, first),
            "decode_head" => decode_head_graph(&mut graph, &config, &layout, first, second),
            "decode_gdn" => decode_gdn_graph(&mut graph, &config, &layout, first, false),
            "decode_gdn_ple" => decode_gdn_graph(&mut graph, &config, &layout, first, true),
            "decode_qsa" => decode_qsa_graph(&mut graph, &config, &layout, first, second),
            "probe_mix" => probe_mix_graph(&mut graph, &config, first),
            "probe_moe" => probe_moe_graph(&mut graph, &config, first),
            "probe_sparse" => probe_sparse_graph(&mut graph, &config, &layout, first),
            "prefill_qsa" => prefill_qsa_graph(&mut graph, &config, &layout, first, second),
            other => return Err(format!("unknown recipe kind {other}")),
        }
        .map_err(|e| format!("{name}: {e}"))?;
        let recipe = graph.compile(&name).map_err(|e| format!("{name}: {e}"))?;
        let path = args.out.join(format!("{name}.recipe"));
        let c_path = CString::new(path.to_string_lossy().into_owned()).unwrap();
        // SAFETY: a live recipe and a NUL-terminated path.
        unsafe {
            check("synRecipeSerialize", ffi::synRecipeSerialize(recipe, c_path.as_ptr())).map_err(|e| e.to_string())?;
            ffi::synRecipeDestroy(recipe);
        }
        println!("{name}: compiled in {:.1} s", started.elapsed().as_secs_f64());
        Ok(serde_json::json!({"kind": kind, "sizes": [first, second], "file": format!("{name}.recipe")}))
    };
    let started = Instant::now();
    let recipes = pool.install(|| buckets.par_iter().map(compile).collect::<Result<Vec<_>, String>>())?;
    println!("{} recipes in {:.1} s", recipes.len(), started.elapsed().as_secs_f64());
    let manifest = serde_json::json!({
        "model": "qwen4_moe_text",
        "identity": identity,
        "slots": layout.slots,
        "kv_rows": layout.kv_rows,
        "kv_dtype": args.kv_dtype,
        "ssm_dtype": args.ssm_dtype,
        "max_positions": layout.max_positions,
        "ring_rows": layout.ring_rows,
        "compressed_rows": layout.compressed_rows,
        "recipes": recipes,
    });
    std::fs::write(args.out.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).map_err(|e| e.to_string())?;
    Ok(())
}
