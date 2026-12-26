//! The lane as the decode step's host server calls it: one call a layer, each on different (cold) experts, with an
//! idle gap between calls while the card computes. Separates the per-call cost (pool wake-up, setup) from the reads.
//!
//! usage: [PREFAULT=1] lane_serving CHECKPOINT_DIR [EXPERTS] [GAP_US] [TOKENS] [THREADS]
//! Walks layers 0..40 round-robin for TOKENS decode tokens; each call computes EXPERTS experts the walk has not used
//! recently, for one row. Reports ms a call (mean, p50, p90) and the weight bytes read per second.

use std::time::{Duration, Instant};

use sglang_hpu_moe::lane::Lane;

const LAYERS: usize = 40;
const EXPERTS_PER_LAYER: usize = 384;
// 3 x 2304 x 5120 MXFP4 values with a scale every 32: the bytes one expert's call reads.
const EXPERT_BYTES: f64 = 3.0 * 2304.0 * 5120.0 * (0.5 + 1.0 / 32.0);

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = args.get(1).expect("usage: lane_serving CHECKPOINT_DIR [EXPERTS] [GAP_US] [TOKENS] [THREADS]");
    let experts: usize = args.get(2).map_or(3, |v| v.parse().unwrap());
    let gap = Duration::from_micros(args.get(3).map_or(500, |v| v.parse().unwrap()));
    let tokens: usize = args.get(4).map_or(20, |v| v.parse().unwrap());
    let threads: usize = args.get(5).map_or(64, |v| v.parse().unwrap());
    let lane = Lane::open(root, threads).expect("open the lane");
    let x: Vec<f32> = (0..lane.hidden).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
    if std::env::var("PREFAULT").is_ok() {
        // Every expert of every layer once, so the timed calls find the mapping's page tables populated.
        let start = Instant::now();
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS_PER_LAYER {
                std::hint::black_box(lane.run(layer, &[0], &[expert], &[1.0], &x, 1));
            }
        }
        println!("prefault: every expert once in {:.1} s", start.elapsed().as_secs_f64());
    }
    let mut times = Vec::new();
    let mut next = 0usize;
    for token in 0..tokens {
        for layer in 0..LAYERS {
            // A stride walk through the layer's experts: no expert repeats within a few hundred calls.
            let chosen: Vec<usize> = (0..experts).map(|i| (next + i * 97) % EXPERTS_PER_LAYER).collect();
            next = (next + 131) % EXPERTS_PER_LAYER;
            let rows = vec![0usize; experts];
            let weights = vec![1.0f32 / experts as f32; experts];
            let start = Instant::now();
            let out = lane.run(layer, &rows, &chosen, &weights, &x, 1);
            let elapsed = start.elapsed();
            std::hint::black_box(out);
            if token > 0 {
                times.push(elapsed.as_secs_f64() * 1e3);
            }
            let idle = Instant::now();
            while idle.elapsed() < gap {
                std::hint::spin_loop();
            }
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    println!(
        "{threads} threads, {experts} experts a call, gap {} us: {mean:.3} ms a call (p50 {:.3}, p90 {:.3}), {:.1} GB/s",
        gap.as_micros(),
        times[times.len() / 2],
        times[times.len() * 9 / 10],
        experts as f64 * EXPERT_BYTES / (mean / 1e3) / 1e9,
    );
}
