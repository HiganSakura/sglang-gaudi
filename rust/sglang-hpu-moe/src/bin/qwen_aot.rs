//! Compiles the Qwen3.8 hot path for every bucket of a serving profile, with no card, one recipe a layer kind and
//! shape (a launch binds a layer's weights, caches and pool offset): the embedding and final norm per row count, a GDN
//! and a full-attention layer per decode batch (and KV length) and per prefill chunk (and cached prefix), and the LM
//! head per row count; plus `manifest.json`.
//! GC_KERNEL_PATH must name the flashinfer_gaudi kernel library (the GDN state update).

use clap::Parser;
use rayon::prelude::*;
use sglang_hpu_moe::aot::ops::{Dtype, Graph};
use sglang_hpu_moe::aot::qwen::{
    DecodeLayout, QwenConfig, decode_attention_graph, decode_gdn_graph, mtp_head_graph, verify_commit_graph, verify_gdn_graph, embed_graph, final_graph, logits_step,
};
use sglang_hpu_moe::aot::qwen_prefill::{prefill_attention_graph, prefill_gdn_graph};
use sglang_hpu_moe::synapse::{check, ffi};
use sha2::{Digest, Sha256};
use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(about = "Card-free ahead-of-time compile of the Qwen3.8 decode step for Gaudi2")]
struct Args {
    /// The checkpoint's config.json.
    config: PathBuf,
    /// Where the recipes and manifest.json go.
    out: PathBuf,
    /// Decode batch buckets.
    #[arg(long, value_delimiter = ',')]
    batches: Vec<u64>,
    /// Decode KV length buckets (keys a request attends over, padded).
    #[arg(long, value_delimiter = ',')]
    kv_lens: Vec<u64>,
    /// The largest decode attention a launch takes, in batch x KV length: a step groups its requests by length so
    /// that a long context runs in a small group (its gathered keys bound the workspace).
    #[arg(long)]
    max_decode_keys: u64,
    /// Prefill chunk buckets: token rows of one sequence's chunk (multiples of 64).
    #[arg(long, value_delimiter = ',')]
    prefill_tokens: Vec<u64>,
    /// Prefill cached-prefix buckets (0: no prefix).
    #[arg(long, value_delimiter = ',')]
    prefill_prefixes: Vec<u64>,
    /// LM-head row buckets (rows the logits are computed for; defaults to the decode batch buckets).
    #[arg(long, value_delimiter = ',')]
    logits_rows: Vec<u64>,
    /// Speculative verify batch buckets (requests; each runs `verify_steps` tokens).
    #[arg(long, value_delimiter = ',')]
    verify_batches: Vec<u64>,
    /// Tokens a request verifies (draft tokens: the speculative steps + 1).
    #[arg(long, default_value_t = 0)]
    verify_steps: u64,
    /// Rows a layer's verify buffers hold a step (the largest verify batch).
    #[arg(long, default_value_t = 0)]
    spec_slots: u64,
    /// Rows of each full-attention layer's KV buffers.
    #[arg(long)]
    kv_rows: u64,
    /// The KV buffers' element type: bf16, or fp8 (E4M3, the server's --kv-cache-dtype fp8_e4m3).
    #[arg(long, default_value = "bf16")]
    kv_dtype: String,
    /// GDN state slots a layer holds.
    #[arg(long)]
    slots: u64,
    /// Rows of the rotary cos/sin cache.
    #[arg(long, default_value_t = 262144)]
    max_positions: u64,
    /// The decoder layers' module path, relative to the text model (`Qwen3_5ForCausalLM`'s `model`).
    #[arg(long, default_value = "layers")]
    layers_prefix: String,
    #[arg(long, default_value = "embed_tokens")]
    embed: String,
    #[arg(long, default_value = "norm")]
    final_norm: String,
    /// Buckets compiled at once (each a separate graph and compile).
    #[arg(long, default_value_t = 8)]
    jobs: usize,
}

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
    let config = QwenConfig::from_json(&std::fs::read_to_string(&args.config).map_err(|e| e.to_string())?)?;
    // What the recipes are valid for: a serving process refuses them for another config, kernel library or Synapse.
    let kernels = std::env::var("GC_KERNEL_PATH").map_err(|_| "GC_KERNEL_PATH must name the flashinfer_gaudi kernel library")?;
    let identity = serde_json::json!({
        "config_sha256": sha256(&args.config)?,
        "kernel_library_sha256": sha256(std::path::Path::new(&kernels))?,
        "synapse_sha256": sha256(&synapse_library()?)?,
    });
    let kv_dtype = match args.kv_dtype.as_str() {
        "bf16" => Dtype::Bf16,
        "fp8" => Dtype::Fp8,
        other => return Err(format!("--kv-dtype {other}: expected bf16 or fp8")),
    };
    let layout = DecodeLayout {
        layers_prefix: args.layers_prefix,
        embed: args.embed,
        final_norm: args.final_norm,
        kv_rows: args.kv_rows,
        kv_dtype,
        slots: args.slots,
        spec_slots: args.spec_slots,
        max_positions: args.max_positions,
    };
    std::fs::create_dir_all(&args.out).map_err(|e| e.to_string())?;
    // SAFETY: process-wide initialization; no device is acquired.
    unsafe { check("synInitialize", ffi::synInitialize()).map_err(|e| e.to_string())? };
    // (kind, first size, second size).
    let mut buckets: Vec<(&str, u64, u64)> = Vec::new();
    let mut rows: Vec<u64> = args.batches.iter().chain(&args.prefill_tokens).copied().collect();
    rows.sort_unstable();
    rows.dedup();
    for &r in &rows {
        buckets.push(("embed", r, 0));
        buckets.push(("final", r, 0));
    }
    for &b in &args.batches {
        buckets.push(("decode_gdn", b, 0));
        buckets.extend(args.kv_lens.iter().filter(|&&k| b * k <= args.max_decode_keys).map(|&k| ("decode_attention", b, k)));
    }
    for &b in &args.verify_batches {
        // The verify program runs the decode attention, embedding, final norm and LM head at its rows.
        if args.verify_steps < 2 || b > args.spec_slots || !args.batches.contains(&(b * args.verify_steps)) {
            return Err(format!("verify batch {b}: needs --verify-steps >= 2, --spec-slots >= {b} and decode batch {}", b * args.verify_steps));
        }
        buckets.push(("verify_gdn", b, args.verify_steps));
        buckets.push(("verify_commit", b, args.verify_steps));
        // The MTP draft's extend over the verify's tokens and its decode steps (a row a request): the MTP input
        // projection at those rows, then the decode attention, final norm and LM head recipes.
        buckets.push(("mtp_head", b * args.verify_steps, 0));
        if !args.batches.contains(&b) {
            return Err(format!("verify batch {b}: the MTP draft's decode steps need decode batch {b}"));
        }
        buckets.push(("mtp_head", b, 0));
    }
    for &t in &args.prefill_tokens {
        if !args.verify_batches.is_empty() {
            // The MTP draft's extend over a prompt chunk (then the prefill attention, final norm and LM head recipes).
            buckets.push(("mtp_head", t, 0));
        }
        buckets.push(("prefill_gdn", t, 0));
        buckets.extend(args.prefill_prefixes.iter().map(|&p| ("prefill_attention", t, p)));
    }
    let logits_rows = if args.logits_rows.is_empty() { &args.batches } else { &args.logits_rows };
    buckets.extend(logits_rows.iter().map(|&r| ("logits", r, 0)));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(args.jobs).build().map_err(|e| e.to_string())?;
    let compile = |&(kind, first, second): &(&str, u64, u64)| -> Result<serde_json::Value, String> {
        let started = Instant::now();
        let name = format!("{kind}-{first}-{second}");
        let mut graph = Graph::new().map_err(|e| e.to_string())?;
        match kind {
            "embed" => embed_graph(&mut graph, &config, &layout, first),
            "final" => final_graph(&mut graph, &config, &layout, first),
            "decode_gdn" => decode_gdn_graph(&mut graph, &config, &layout, first),
            "verify_gdn" => verify_gdn_graph(&mut graph, &config, &layout, first, second),
            "verify_commit" => verify_commit_graph(&mut graph, &config, &layout, first, second),
            "mtp_head" => mtp_head_graph(&mut graph, &config, first),
            "decode_attention" => decode_attention_graph(&mut graph, &config, &layout, first, second),
            "prefill_gdn" => prefill_gdn_graph(&mut graph, &config, &layout, first),
            "prefill_attention" => prefill_attention_graph(&mut graph, &config, &layout, first, second),
            _ => logits_step(&mut graph, &config, first),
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
        "model": "qwen3_5",
        "identity": identity,
        "layers_prefix": layout.layers_prefix,
        "embed": layout.embed,
        "final_norm": layout.final_norm,
        "kv_rows": layout.kv_rows,
        "kv_dtype": args.kv_dtype,
        "slots": layout.slots,
        "spec_slots": layout.spec_slots,
        "max_positions": layout.max_positions,
        "recipes": recipes,
    });
    std::fs::write(args.out.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).map_err(|e| e.to_string())?;
    Ok(())
}
