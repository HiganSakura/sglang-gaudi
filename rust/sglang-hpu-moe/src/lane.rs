//! The CPU expert lane: a layer's missed routed experts computed on the host, from the checkpoint's MXFP4 tensors, on
//! its own thread pool. Shared by the eager path (`ExpertLane`) and the decode step's host server (`mailbox`).

use std::sync::Arc;

use crate::checkpoint::Checkpoint;
use crate::mxfp4::{Job, MAX_TOKENS, layer_forward_on};
use crate::spin::SpinPool;

pub struct Lane {
    checkpoint: Arc<Checkpoint>,
    pool: SpinPool,
    pub hidden: usize,
    inter: usize,
    limit: f32,
}

impl Lane {
    /// The geometry and the SwiGLU limit come from the checkpoint itself, so they cannot drift from the weights.
    pub fn open(checkpoint_dir: &str, threads: usize) -> Result<Self, String> {
        let mut checkpoint = Checkpoint::open(checkpoint_dir).map_err(|e| e.to_string())?;
        let config = checkpoint.config().map_err(|e| e.to_string())?;
        let text = &config["text_config"];
        let layers = text["num_hidden_layers"].as_u64().ok_or("config has no num_hidden_layers")?;
        let limit = text["swiglu_limit"].as_f64().ok_or("config has no swiglu_limit")? as f32;
        checkpoint.map_layers(0..layers as usize).map_err(|e| e.to_string())?;
        let (inter, hidden) = checkpoint.expert_shape(0);
        let checkpoint = Arc::new(checkpoint);
        // Off the load path: the first calls take faults until it is done (a few seconds with the shards cached).
        let populating = checkpoint.clone();
        std::thread::Builder::new()
            .name("dsv41-lane-populate".into())
            .spawn(move || {
                if let Err(error) = populating.populate() {
                    eprintln!("dsv41 lane: populating the checkpoint's page tables failed ({error}); first reads fault");
                }
            })
            .map_err(|e| e.to_string())?;
        // Spinning workers: the host server calls once a layer, and waking sleeping ones cost more than the reads.
        let pool = SpinPool::new(threads, "dsv41-lane").map_err(|e| e.to_string())?;
        Ok(Self { checkpoint, pool, hidden, inter, limit })
    }

    /// `out[row] = sum of weights[i] * expert(x[row])` over the misses `(rows[i], experts[i], weights[i])` of `layer`;
    /// `x` and the result are `[total, hidden]` float32.
    pub fn run(&self, layer: usize, rows: &[usize], experts: &[usize], weights: &[f32], x: &[f32], total: usize) -> Vec<f32> {
        let hidden = self.hidden;
        // Group the misses by expert, at most MAX_TOKENS rows a job, in first-seen order.
        let mut groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        for ((&row, &expert), &weight) in rows.iter().zip(experts).zip(weights) {
            match groups.iter_mut().find(|(e, members)| *e == expert && members.len() < MAX_TOKENS) {
                Some((_, members)) => members.push((row, weight)),
                None => groups.push((expert, vec![(row, weight)])),
            }
        }
        let inputs: Vec<Vec<f32>> = groups
            .iter()
            .map(|(_, members)| members.iter().flat_map(|&(row, _)| x[row * hidden..(row + 1) * hidden].iter().copied()).collect())
            .collect();
        let jobs: Vec<Job> = groups
            .iter()
            .zip(&inputs)
            .map(|((expert, members), input)| Job {
                expert: self.checkpoint.expert(layer, *expert, hidden, self.inter),
                x: input,
                tokens: members.len(),
            })
            .collect();
        let outputs = layer_forward_on(&self.pool, &jobs, self.limit);
        let mut out = vec![0.0f32; total * hidden];
        for ((_, members), y) in groups.iter().zip(&outputs) {
            for (t, &(row, weight)) in members.iter().enumerate() {
                for (o, &v) in out[row * hidden..(row + 1) * hidden].iter_mut().zip(&y[t * hidden..(t + 1) * hidden]) {
                    *o += weight * v;
                }
            }
        }
        out
    }
}
