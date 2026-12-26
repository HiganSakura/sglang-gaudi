//! What the guest hides: which vCPUs share a socket, and whether memory locality is controllable from inside the VM.
//!
//! usage: topology_probe [STRIDE]
//! 1. Cache-line ping-pong between vCPU 0 and every STRIDE-th vCPU: same-socket pairs are tens of ns, cross-socket pairs
//!    well over 100 ns, if the hypervisor pins vCPUs to physical cores.
//! 2. Read bandwidth of 16 threads pinned to the first half of the vCPUs, the second half, and 8 + 8 across both, each
//!    over memory its own threads first-touched.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

fn pin(cpu: usize) {
    // SAFETY: a zeroed cpu_set_t with one bit set, for the calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        assert_eq!(libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set), 0, "pin to {cpu}");
    }
}

#[repr(align(128))]
struct Line(AtomicU64);

/// Round-trip ns of a cache line bounced between `a` and `b`.
fn ping_pong(a: usize, b: usize, rounds: u64) -> f64 {
    let line = Arc::new(Line(AtomicU64::new(0)));
    let other = Arc::clone(&line);
    let responder = std::thread::spawn(move || {
        pin(b);
        for i in 0..rounds {
            while other.0.load(Ordering::Acquire) != 2 * i + 1 {}
            other.0.store(2 * i + 2, Ordering::Release);
        }
    });
    pin(a);
    let start = Instant::now();
    for i in 0..rounds {
        line.0.store(2 * i + 1, Ordering::Release);
        while line.0.load(Ordering::Acquire) != 2 * i + 2 {}
    }
    let ns = start.elapsed().as_nanos() as f64 / rounds as f64;
    responder.join().unwrap();
    ns
}

/// GB/s of threads on `read` cpus, each reading a 512 MiB block first touched by the thread on the matching `touch` cpu.
fn read_bandwidth(touch: &[usize], read: &[usize]) -> f64 {
    const BYTES: usize = 512 << 20;
    assert_eq!(touch.len(), read.len());
    let blocks: Vec<Vec<u64>> = touch
        .iter()
        .map(|&cpu| std::thread::spawn(move || { pin(cpu); vec![1u64; BYTES / 8] }).join().unwrap())
        .collect();
    let barrier = Arc::new(std::sync::Barrier::new(read.len()));
    let handles: Vec<_> = read
        .iter()
        .zip(blocks)
        .map(|(&cpu, block)| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                pin(cpu);
                barrier.wait();
                let start = Instant::now();
                let mut sum = 0u64;
                for _ in 0..4 {
                    sum = sum.wrapping_add(block.iter().fold(0u64, |a, &v| a.wrapping_add(v)));
                }
                std::hint::black_box(sum);
                (4 * BYTES) as f64 / start.elapsed().as_secs_f64()
            })
        })
        .collect();
    handles.into_iter().map(|h| h.join().unwrap()).sum::<f64>() / 1e9
}

fn main() {
    let cpus = std::thread::available_parallelism().unwrap().get();
    // Every pair, briefly: the nearest vCPU of each is its SMT sibling (one physical core).
    let mut latency = vec![vec![f64::MAX; cpus]; cpus];
    for i in 0..cpus {
        for j in i + 1..cpus {
            let ns = ping_pong(i, j, 400);
            latency[i][j] = ns;
            latency[j][i] = ns;
        }
    }
    let sibling: Vec<usize> = (0..cpus)
        .map(|i| (0..cpus).filter(|&j| j != i).min_by(|&a, &b| latency[i][a].total_cmp(&latency[i][b])).unwrap())
        .collect();
    let paired = (0..cpus).filter(|&i| sibling[sibling[i]] == i).count();
    // Socket of each vCPU: same-socket round trips from vCPU 0 are the low cluster after its sibling.
    let mut row: Vec<f64> = (1..cpus).filter(|&j| j != sibling[0]).map(|j| latency[0][j]).collect();
    row.sort_by(f64::total_cmp);
    let gaps: Vec<(f64, usize)> = row.windows(2).enumerate().map(|(k, w)| (w[1] - w[0], k)).collect();
    let (_, at) = gaps.iter().copied().fold((0.0, 0), |best, g| if g.0 > best.0 { g } else { best });
    let cut = (row[at] + row[at + 1]) / 2.0;
    let socket: Vec<u8> = (0..cpus).map(|j| if j == 0 || j == sibling[0] || latency[0][j] < cut { 0 } else { 1 }).collect();
    let mut cores: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for i in 0..cpus {
        if i < sibling[i] || sibling[sibling[i]] != i {
            cores[socket[i] as usize].push(i);
        }
    }
    println!("{paired} of {cpus} vCPUs in mutual sibling pairs; socket cut at {cut:.0} ns; sockets: {} and {} vCPUs; one vCPU per core: {} and {}",
        socket.iter().filter(|&&s| s == 0).count(), socket.iter().filter(|&&s| s == 1).count(), cores[0].len(), cores[1].len());
    println!("socket 0 cores: {:?}", cores[0]);
    println!("socket 1 cores: {:?}", cores[1]);
    let a: Vec<usize> = cores[0].iter().copied().take(20).collect();
    let b: Vec<usize> = cores[1].iter().copied().take(20).collect();
    println!("20 threads, one per core: 0 reading 0 {:.1} GB/s, 1 reading 1 {:.1} GB/s, 0 reading 1 {:.1} GB/s, 1 reading 0 {:.1} GB/s",
        read_bandwidth(&a, &a), read_bandwidth(&b, &b), read_bandwidth(&b, &a), read_bandwidth(&a, &b));
    let all: Vec<usize> = cores[0].iter().chain(&cores[1]).copied().collect();
    println!("one thread per core, both sockets ({} threads): {:.1} GB/s", all.len(), read_bandwidth(&all, &all));
}
