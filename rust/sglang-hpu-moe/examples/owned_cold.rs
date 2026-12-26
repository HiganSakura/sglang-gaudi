//! Cold expert reads from the checkpoint's page-cache mapping (4 KB pages) against owned copies on 2 MB pages.
//!
//! usage: owned_cold CHECKPOINT_DIR [mapped|owned] [EXPERTS_A_CALL] [THREADS]
//! Holds the first 64 experts of each of the 40 layers (~47 GB, far beyond any cache) and walks them layer by layer as
//! the decode step's host server does: one call a layer, EXPERTS_A_CALL experts, one row. Reports ms a call.

use std::time::Instant;

use sglang_hpu_moe::checkpoint::Checkpoint;
use sglang_hpu_moe::mxfp4::{Job, layer_forward};

const LAYERS: usize = 40;
const HELD: usize = 64;
const CALLS: usize = 1200;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let root = args.get(1).expect("usage: owned_cold CHECKPOINT_DIR [mapped|owned] [EXPERTS_A_CALL] [THREADS]");
    let owned = args.get(2).is_some_and(|v| v == "owned");
    let per_call: usize = args.get(3).map_or(1, |v| v.parse().unwrap());
    let threads: usize = args.get(4).map_or(64, |v| v.parse().unwrap());
    let mut checkpoint = Checkpoint::open(root)?;
    checkpoint.map_layers(0..LAYERS)?;
    let (inter, hidden) = checkpoint.expert_shape(0);
    let ids: Vec<usize> = (0..HELD).collect();
    let copies = if owned {
        let start = Instant::now();
        let copies: Vec<_> = (0..LAYERS).map(|layer| checkpoint.copy_experts(layer, &ids, hidden, inter)).collect::<Result<_, _>>()?;
        println!("copied {LAYERS} x {HELD} experts in {:.1} s", start.elapsed().as_secs_f64());
        Some(copies)
    } else {
        None
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let x: Vec<f32> = (0..hidden).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
    let mut times = Vec::new();
    let mut next = 0usize;
    for call in 0..CALLS {
        let layer = call % LAYERS;
        let chosen: Vec<usize> = (0..per_call).map(|i| (next + i * 17) % HELD).collect();
        next = (next + 23) % HELD;
        let jobs: Vec<Job> = chosen
            .iter()
            .map(|&e| Job {
                expert: match &copies {
                    Some(copies) => copies[layer].expert(e),
                    None => checkpoint.expert(layer, e, hidden, inter),
                },
                x: &x,
                tokens: 1,
            })
            .collect();
        let start = Instant::now();
        std::hint::black_box(pool.install(|| layer_forward(&jobs, 10.0)));
        if call >= LAYERS * 2 {
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    println!(
        "{} {threads} threads, {per_call} experts a call: {mean:.3} ms a call (p50 {:.3}, p90 {:.3})",
        if owned { "owned 2MB" } else { "mapped 4KB" },
        times[times.len() / 2],
        times[times.len() * 9 / 10]
    );
    Ok(())
}
