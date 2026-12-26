//! MXFP4 routed experts on the CPU.
//!
//! The checkpoint's format (`python/sglang/srt/hardware_backend/hpu/dsv4/mxfp4.py`): a row of `cols` weights is
//! `cols / 2` bytes of E2M1 codes, low nibble first, and `cols / 32` E8M0 scales (`2^(code - 127)`). An expert is
//! `down(silu(min(gate x, limit)) * clamp(up x, -limit, limit))` with gate = `w1`, up = `w3`, down = `w2`.

use std::sync::Mutex;

use rayon::prelude::*;

pub const GROUP: usize = 32;

/// The 16 E2M1 codes: an irregular set, so a table rather than a formula.
pub const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// `2^(code - 127)`. Code 0 is the subnormal 2^-127; code 255 (NaN) is rejected upstream by the layout validators.
pub fn e8m0(code: u8) -> f32 {
    if code == 0 { f32::from_bits(0x0040_0000) } else { f32::from_bits((code as u32) << 23) }
}

/// One MXFP4 matrix, `[rows, cols]`, borrowed from wherever its bytes live (the checkpoint's mapping).
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub packed: &'a [u8],
    pub scales: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

impl<'a> Matrix<'a> {
    pub fn new(packed: &'a [u8], scales: &'a [u8], rows: usize, cols: usize) -> Self {
        assert!(cols % GROUP == 0, "cols {cols} is not a whole number of groups");
        assert_eq!(packed.len(), rows * cols / 2, "packed bytes for [{rows}, {cols}]");
        assert_eq!(scales.len(), rows * cols / GROUP, "scales for [{rows}, {cols}]");
        Self { packed, scales, rows, cols }
    }

    fn row(&self, r: usize) -> (&'a [u8], &'a [u8]) {
        let (bytes, groups) = (self.cols / 2, self.cols / GROUP);
        (&self.packed[r * bytes..(r + 1) * bytes], &self.scales[r * groups..(r + 1) * groups])
    }
}

/// One routed expert's three matrices.
#[derive(Clone, Copy)]
pub struct Expert<'a> {
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}

/// An activation laid out for the kernel: per 32-wide group, the 16 even elements then the 16 odd ones, so a group's
/// low nibbles (elements 2b) and high nibbles (elements 2b + 1) each meet one contiguous vector.
pub fn deinterleave(x: &[f32]) -> Vec<f32> {
    assert!(x.len() % GROUP == 0);
    let mut out = vec![0.0; x.len()];
    for (group, chunk) in x.chunks_exact(GROUP).enumerate() {
        let base = group * GROUP;
        for b in 0..GROUP / 2 {
            out[base + b] = chunk[2 * b];
            out[base + GROUP / 2 + b] = chunk[2 * b + 1];
        }
    }
    out
}

/// Reference dot product of one row with `x` (natural order), summed as the format reads.
pub fn dot_row_reference(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (group, &code) in scales.iter().enumerate() {
        let mut partial = 0.0f32;
        for b in 0..GROUP / 2 {
            let byte = packed[group * GROUP / 2 + b];
            partial += E2M1[(byte & 15) as usize] * x[group * GROUP + 2 * b]
                + E2M1[(byte >> 4) as usize] * x[group * GROUP + 2 * b + 1];
        }
        acc += e8m0(code) * partial;
    }
    acc
}

/// The most token rows one call takes: a decode step's rows on one expert (up to a few with speculation).
pub const MAX_TOKENS: usize = 8;
/// Bytes of a row's packed weights prefetched ahead of the reads (one cache line every 4 groups); measured at 1 KB only.
#[cfg(target_arch = "x86_64")]
const NTA_AHEAD: usize = 1024;

/// `out[t] = row . xs[t]` for every token, `xs` deinterleaved. Decodes each weight once for all tokens.
fn dot_row(packed: &[u8], scales: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: the feature was detected at run time, and the slices' lengths are checked by the callers' matrices.
        unsafe { dot_row_avx512(packed, scales, xs, out) };
        return;
    }
    for (t, x) in xs.iter().enumerate() {
        out[t] = dot_row_deinterleaved_scalar(packed, scales, x);
    }
}

fn dot_row_deinterleaved_scalar(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (group, &code) in scales.iter().enumerate() {
        let (even, odd) = x[group * GROUP..(group + 1) * GROUP].split_at(GROUP / 2);
        let mut partial = 0.0f32;
        for b in 0..GROUP / 2 {
            let byte = packed[group * GROUP / 2 + b];
            partial += E2M1[(byte & 15) as usize] * even[b] + E2M1[(byte >> 4) as usize] * odd[b];
        }
        acc += e8m0(code) * partial;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_row_avx512(packed: &[u8], scales: &[u8], xs: &[&[f32]], out: &mut [f32]) {
    use std::arch::x86_64::*;
    // SAFETY: AVX-512F is enabled for this function; every load reads within the row and the token slices.
    unsafe {
        let tokens = xs.len();
        debug_assert!(tokens <= MAX_TOKENS);
        let table = _mm512_loadu_ps(E2M1.as_ptr());
        let low = _mm512_set1_epi32(15);
        let mut acc = [_mm512_setzero_ps(); MAX_TOKENS];
        for (group, &code) in scales.iter().enumerate() {
            if group % 4 == 0 {
                // Read once a token, the weights are fetched non-temporally: streamed through the shared L3 they evicted
                // the scheduler's working set between steps, and its per-step Python ran slower (SERVING_PERFORMANCE.md).
                // A prefetch past the row's end does not fault.
                _mm_prefetch::<_MM_HINT_NTA>(packed.as_ptr().wrapping_add(group * GROUP / 2 + NTA_AHEAD) as *const i8);
            }
            let bytes = _mm_loadu_si128(packed.as_ptr().add(group * GROUP / 2) as *const __m128i);
            let codes = _mm512_cvtepu8_epi32(bytes);
            // A power-of-two scale times an E2M1 value is exact in f32, so scaling the weights first changes no bit.
            let scale = _mm512_set1_ps(e8m0(code));
            let even = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(codes, low), table), scale);
            let odd = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(codes, 4), table), scale);
            for t in 0..tokens {
                let x = xs.get_unchecked(t).as_ptr().add(group * GROUP);
                acc[t] = _mm512_fmadd_ps(even, _mm512_loadu_ps(x), acc[t]);
                acc[t] = _mm512_fmadd_ps(odd, _mm512_loadu_ps(x.add(GROUP / 2)), acc[t]);
            }
        }
        for t in 0..tokens {
            out[t] = _mm512_reduce_add_ps(acc[t]);
        }
    }
}

/// One expert's work in a layer call: the expert and its tokens' activations, `[tokens, hidden]` in natural order.
#[derive(Clone, Copy)]
pub struct Job<'a> {
    pub expert: Expert<'a>,
    pub x: &'a [f32],
    pub tokens: usize,
}

/// Rows a task computes: one expert is 72 gate-up tasks and 160 down tasks for ~64 threads (measured best of 16/32/64).
const ROWS_PER_TASK: usize = 32;

/// Runs `body(0..tasks)` across a set of threads and returns once every call returned.
pub trait Parallel: Sync {
    fn for_each(&self, tasks: usize, body: &(dyn Fn(usize) + Sync));
}

/// Rayon's current pool: the global one, or the one an enclosing `install` runs in.
pub struct Rayon;

impl Parallel for Rayon {
    fn for_each(&self, tasks: usize, body: &(dyn Fn(usize) + Sync)) {
        (0..tasks).into_par_iter().for_each(body);
    }
}

/// [`layer_forward_on`] rayon's current pool.
pub fn layer_forward(jobs: &[Job], limit: f32) -> Vec<Vec<f32>> {
    layer_forward_on(&Rayon, jobs, limit)
}

/// Every job's output, `[tokens, hidden]` each. A layer's missed experts run together in two parallel regions - the gate
/// and up rows of every job, then the down rows of every job - instead of three regions an expert one after another.
pub fn layer_forward_on(pool: &impl Parallel, jobs: &[Job], limit: f32) -> Vec<Vec<f32>> {
    for job in jobs {
        let (hidden, inter) = (job.expert.gate.cols, job.expert.gate.rows);
        assert!((1..=MAX_TOKENS).contains(&job.tokens));
        assert_eq!(job.x.len(), job.tokens * hidden);
        assert_eq!((job.expert.up.rows, job.expert.up.cols), (inter, hidden));
        assert_eq!((job.expert.down.rows, job.expert.down.cols), (hidden, inter));
    }
    let xs: Vec<Vec<Vec<f32>>> =
        jobs.iter().map(|job| job.x.chunks_exact(job.expert.gate.cols).map(deinterleave).collect()).collect();
    // Gate and up for one row together, and the activation right away: `h` is `[inter, tokens]` a job.
    let mut h: Vec<Vec<f32>> = jobs.iter().map(|job| vec![0.0; job.expert.gate.rows * job.tokens]).collect();
    let gate_up = tasks(&mut h, jobs);
    pool.for_each(gate_up.len(), &|task| {
        let mut task = gate_up[task].lock().unwrap();
        let (k, first, chunk) = &mut *task;
        let job = &jobs[*k];
        let views: Vec<&[f32]> = xs[*k].iter().map(Vec::as_slice).collect();
        let (mut gate, mut up) = ([0.0f32; MAX_TOKENS], [0.0f32; MAX_TOKENS]);
        for (i, out) in chunk.chunks_exact_mut(job.tokens).enumerate() {
            let (gp, gs) = job.expert.gate.row(*first + i);
            let (up_p, up_s) = job.expert.up.row(*first + i);
            dot_row(gp, gs, &views, &mut gate[..job.tokens]);
            dot_row(up_p, up_s, &views, &mut up[..job.tokens]);
            for t in 0..job.tokens {
                out[t] = silu(gate[t].min(limit)) * up[t].clamp(-limit, limit);
            }
        }
    });
    drop(gate_up);
    let hs: Vec<Vec<Vec<f32>>> =
        jobs.iter().zip(&h).map(|(job, rows)| per_token(rows, job.tokens).iter().map(|v| deinterleave(v)).collect()).collect();
    let mut y: Vec<Vec<f32>> = jobs.iter().map(|job| vec![0.0; job.expert.down.rows * job.tokens]).collect();
    let down = tasks(&mut y, jobs);
    pool.for_each(down.len(), &|task| {
        let mut task = down[task].lock().unwrap();
        let (k, first, chunk) = &mut *task;
        let job = &jobs[*k];
        let views: Vec<&[f32]> = hs[*k].iter().map(Vec::as_slice).collect();
        for (i, out) in chunk.chunks_exact_mut(job.tokens).enumerate() {
            let (dp, ds) = job.expert.down.row(*first + i);
            dot_row(dp, ds, &views, out);
        }
    });
    drop(down);
    jobs.iter().zip(&y).map(|(job, rows)| per_token(rows, job.tokens).concat()).collect()
}

/// `[rows, tokens]` buffers cut into `(job, first row, rows)` tasks, each behind its own (uncontended) lock so a task
/// index hands out its rows.
fn tasks<'b>(buffers: &'b mut [Vec<f32>], jobs: &[Job]) -> Vec<Mutex<(usize, usize, &'b mut [f32])>> {
    buffers
        .iter_mut()
        .enumerate()
        .flat_map(|(k, buffer)| {
            let tokens = jobs[k].tokens;
            buffer.chunks_mut(ROWS_PER_TASK * tokens).enumerate().map(move |(c, chunk)| Mutex::new((k, c * ROWS_PER_TASK, chunk)))
        })
        .collect()
}

/// `[rows, tokens]` to one natural-order row a token.
fn per_token(rows: &[f32], tokens: usize) -> Vec<Vec<f32>> {
    (0..tokens).map(|t| rows.iter().skip(t).step_by(tokens).copied().collect()).collect()
}

/// One expert over `tokens` rows of `x` (`[tokens, hidden]`, natural order); returns `[tokens, hidden]`.
pub fn expert_forward(expert: &Expert, x: &[f32], tokens: usize, limit: f32) -> Vec<f32> {
    layer_forward(&[Job { expert: *expert, x, tokens }], limit).pop().unwrap()
}

/// The same expert with the reference dot product and no parallelism: what the kernel is tested against.
pub fn expert_forward_reference(expert: &Expert, x: &[f32], tokens: usize, limit: f32) -> Vec<f32> {
    let hidden = expert.gate.cols;
    let inter = expert.gate.rows;
    let mut y = vec![0.0f32; tokens * hidden];
    for t in 0..tokens {
        let xt = &x[t * hidden..(t + 1) * hidden];
        let h: Vec<f32> = (0..inter)
            .map(|r| {
                let (gp, gs) = expert.gate.row(r);
                let (up, us) = expert.up.row(r);
                silu(dot_row_reference(gp, gs, xt).min(limit)) * dot_row_reference(up, us, xt).clamp(-limit, limit)
            })
            .collect();
        for r in 0..hidden {
            let (dp, ds) = expert.down.row(r);
            y[t * hidden + r] = dot_row_reference(dp, ds, &h);
        }
    }
    y
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    fn random_matrix(rows: usize, cols: usize, seed: &mut u64) -> (Vec<u8>, Vec<u8>) {
        let packed = (0..rows * cols / 2).map(|_| lcg(seed) as u8).collect();
        // Scales near 2^-6 .. 2^-3, the range real expert weights sit in.
        let scales = (0..rows * cols / GROUP).map(|_| 121 + (lcg(seed) % 4) as u8).collect();
        (packed, scales)
    }

    #[test]
    fn e8m0_is_a_power_of_two() {
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(128), 2.0);
        assert_eq!(e8m0(126), 0.5);
        assert_eq!(e8m0(0), 2f32.powi(-127));
    }

    #[test]
    fn deinterleave_puts_evens_then_odds() {
        let x: Vec<f32> = (0..64).map(|v| v as f32).collect();
        let d = deinterleave(&x);
        assert_eq!(&d[..4], &[0.0, 2.0, 4.0, 6.0]);
        assert_eq!(d[16], 1.0);
        assert_eq!(d[32], 32.0);
    }

    #[test]
    fn kernel_row_equals_the_reference() {
        let mut seed = 7;
        let (packed, scales) = random_matrix(3, 512, &mut seed);
        let m = Matrix::new(&packed, &scales, 3, 512);
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..512).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let prepared: Vec<Vec<f32>> = xs.iter().map(|x| deinterleave(x)).collect();
        let views: Vec<&[f32]> = prepared.iter().map(Vec::as_slice).collect();
        for r in 0..3 {
            let (p, s) = m.row(r);
            let mut out = [0.0f32; 5];
            dot_row(p, s, &views, &mut out);
            for t in 0..5 {
                let want = dot_row_reference(p, s, &xs[t]);
                assert!((out[t] - want).abs() <= 1e-4 * want.abs().max(1.0), "row {r} token {t}: {} vs {want}", out[t]);
            }
        }
    }

    #[test]
    fn expert_equals_the_reference() {
        let mut seed = 11;
        let (hidden, inter, tokens) = (256, 128, 3);
        let (gp, gs) = random_matrix(inter, hidden, &mut seed);
        let (up, us) = random_matrix(inter, hidden, &mut seed);
        let (dp, ds) = random_matrix(hidden, inter, &mut seed);
        let expert = Expert {
            gate: Matrix::new(&gp, &gs, inter, hidden),
            up: Matrix::new(&up, &us, inter, hidden),
            down: Matrix::new(&dp, &ds, hidden, inter),
        };
        let x: Vec<f32> = (0..tokens * hidden).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
        let got = expert_forward(&expert, &x, tokens, 10.0);
        let want = expert_forward_reference(&expert, &x, tokens, 10.0);
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst <= 1e-4 * scale.max(1.0), "worst {worst} against scale {scale}");
    }
}
