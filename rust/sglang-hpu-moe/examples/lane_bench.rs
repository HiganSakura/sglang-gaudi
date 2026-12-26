//! P0a: how fast the host computes missed experts, on real experts of the checkpoint.
//!
//! usage: lane_bench CHECKPOINT_DIR [EXPERTS] [TOKENS] [ROUNDS] [mapped|owned]
//! Runs EXPERTS distinct experts of one layer (as a layer's misses would be) in one `layer_forward` call, each over TOKENS
//! rows, ROUNDS times, and reports ms an expert and the weight bytes read per second. `mapped` reads the checkpoint's
//! page-cache mapping in place; `owned` first copies the experts into this process's memory on huge pages. The first
//! round is a warm-up. Also checks the kernel against the scalar reference on one expert. Threads: RAYON_NUM_THREADS.

use std::time::Instant;

use sglang_hpu_moe::checkpoint::Checkpoint;
use sglang_hpu_moe::mxfp4::{Expert, Job, expert_forward_reference, layer_forward};

const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const LIMIT: f32 = 10.0;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let root = args.get(1).expect("usage: lane_bench CHECKPOINT_DIR [EXPERTS] [TOKENS] [ROUNDS] [mapped|owned]");
    let count: usize = args.get(2).map_or(6, |v| v.parse().unwrap());
    let tokens: usize = args.get(3).map_or(1, |v| v.parse().unwrap());
    let rounds: usize = args.get(4).map_or(5, |v| v.parse().unwrap());
    let owned = args.get(5).is_some_and(|v| v == "owned");
    let layer = 3;

    let mut checkpoint = Checkpoint::open(root)?;
    checkpoint.map_layers([layer])?;
    let ids: Vec<usize> = (0..count).map(|i| (i * 61 + 7) % 384).collect();
    let copies = if owned { Some(checkpoint.copy_experts(layer, &ids, HIDDEN, INTER)?) } else { None };
    let experts: Vec<Expert> = match &copies {
        Some(copies) => (0..copies.len()).map(|i| copies.expert(i)).collect(),
        None => ids.iter().map(|&id| checkpoint.expert(layer, id, HIDDEN, INTER)).collect(),
    };
    let x: Vec<f32> = (0..tokens * HIDDEN).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
    let jobs: Vec<Job> = experts.iter().map(|&expert| Job { expert, x: &x, tokens }).collect();

    let got = layer_forward(&jobs[..1], LIMIT).pop().unwrap();
    let want = expert_forward_reference(&experts[0], &x, tokens, LIMIT);
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("check: layer {layer} expert {}: max |kernel - reference| {worst:.3e}, output scale {scale:.3e}", ids[0]);

    let bytes_per_expert = 2 * (INTER * HIDDEN / 2 + INTER * HIDDEN / 32) + (HIDDEN * INTER / 2 + HIDDEN * INTER / 32);
    let mut best = f64::INFINITY;
    for round in 0..rounds + 1 {
        let start = Instant::now();
        std::hint::black_box(layer_forward(&jobs, LIMIT));
        if round > 0 {
            best = best.min(start.elapsed().as_secs_f64());
        }
    }
    println!(
        "{} threads {count} experts {tokens} tokens {}: {:.3} ms an expert, {:.1} GB/s of weights (best of {rounds})",
        rayon::current_num_threads(),
        if owned { "owned" } else { "mapped" },
        best * 1e3 / count as f64,
        (count * bytes_per_expert) as f64 / best / 1e9,
    );
    Ok(())
}
