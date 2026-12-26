//! Worker threads that spin between jobs.
//!
//! The decode step's host server calls the lane once a layer, ~1 ms apart. Rayon's workers fall asleep in that gap, and
//! waking 64 of them cost ~0.25 ms a parallel region on this host (a VM: a wake-up is an inter-processor interrupt),
//! two regions a call, more than the expert's own reads. These workers spin, so a job starts within a microsecond;
//! after `SPIN` without work they block until the next job, so an idle lane takes no CPU from the serving threads.

use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::mxfp4::Parallel;

/// How long a worker spins after its last job before it blocks.
const SPIN: Duration = Duration::from_millis(200);
/// Spins between clock reads: a read is not free under a hypervisor.
const SPINS_PER_CHECK: u32 = 1024;

type Body = dyn Fn(usize) + Sync;

struct Shared {
    /// Bumped (release) once `job` holds the next job.
    generation: AtomicU64,
    /// The current job's task count and body, which lives on `for_each`'s caller's stack while it runs.
    job: UnsafeCell<(usize, *const Body)>,
    next: AtomicUsize,
    finished: AtomicUsize,
    panicked: AtomicBool,
    stop: AtomicBool,
    /// Blocked workers wait here; `for_each` and `drop` notify after bumping `generation` or setting `stop`.
    parked: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `job` is written only by `for_each`, before it bumps `generation` and while no worker reads it (every worker
// finished the previous job), and read by a worker only after it observed that bump; `for_each` returns only once
// every worker finished, so the body outlives every call of it.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub struct SpinPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// One job at a time: the eager path and the host server share the lane.
    running: Mutex<()>,
}

impl SpinPool {
    /// `threads` threads take part in a job: the caller and `threads - 1` workers.
    pub fn new(threads: usize, name: &str) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            generation: AtomicU64::new(0),
            job: UnsafeCell::new((0, std::ptr::null::<fn(usize)>() as *const Body)),
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            parked: Mutex::new(()),
            wake: Condvar::new(),
        });
        let workers = (1..threads.max(1))
            .map(|i| {
                let shared = shared.clone();
                std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || work(&shared))
            })
            .collect::<std::io::Result<_>>()?;
        Ok(Self { shared, workers, running: Mutex::new(()) })
    }
}

impl Parallel for SpinPool {
    fn for_each(&self, tasks: usize, body: &(dyn Fn(usize) + Sync)) {
        let _one = self.running.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let shared = &*self.shared;
        // SAFETY: only the pointer's lifetime changes; see `Shared` for why the body outlives its calls.
        let erased: *const Body = unsafe { std::mem::transmute(body as *const (dyn Fn(usize) + Sync + '_)) };
        // SAFETY: no worker reads `job` now (see `Shared`).
        unsafe { *shared.job.get() = (tasks, erased) };
        shared.next.store(0, Ordering::Relaxed);
        shared.finished.store(0, Ordering::Relaxed);
        shared.generation.fetch_add(1, Ordering::Release);
        // Under the lock: a worker checks `generation` holding it, so it is either past the check or waiting.
        drop(shared.parked.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        shared.wake.notify_all();
        claim(shared, tasks, body);
        while shared.finished.load(Ordering::Acquire) < self.workers.len() {
            std::hint::spin_loop();
        }
        if shared.panicked.swap(false, Ordering::Relaxed) {
            panic!("a lane task panicked");
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        drop(self.shared.parked.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        self.shared.wake.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn work(shared: &Shared) {
    let mut seen = 0u64;
    let mut last_job = Instant::now();
    let mut spins = 0u32;
    loop {
        let generation = shared.generation.load(Ordering::Acquire);
        if generation != seen {
            seen = generation;
            // SAFETY: the bump was observed (see `Shared`).
            let (tasks, body) = unsafe { *shared.job.get() };
            claim(shared, tasks, unsafe { &*body });
            shared.finished.fetch_add(1, Ordering::Release);
            last_job = Instant::now();
        } else if shared.stop.load(Ordering::Relaxed) {
            return;
        } else {
            spins += 1;
            if spins < SPINS_PER_CHECK {
                std::hint::spin_loop();
            } else {
                spins = 0;
                if last_job.elapsed() > SPIN {
                    let parked = shared.parked.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    if shared.generation.load(Ordering::Acquire) == seen && !shared.stop.load(Ordering::Relaxed) {
                        drop(shared.wake.wait(parked).unwrap_or_else(|poisoned| poisoned.into_inner()));
                    }
                }
            }
        }
    }
}

/// Takes tasks until none is left. A panicking task is recorded, not unwound: every thread must finish the job before
/// `for_each` may return.
fn claim(shared: &Shared, tasks: usize, body: &(dyn Fn(usize) + Sync + '_)) {
    loop {
        let task = shared.next.fetch_add(1, Ordering::Relaxed);
        if task >= tasks {
            return;
        }
        if catch_unwind(AssertUnwindSafe(|| body(task))).is_err() {
            shared.panicked.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once_per_job() {
        let pool = SpinPool::new(8, "test").unwrap();
        for tasks in [0, 1, 7, 100] {
            let counts: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            pool.for_each(tasks, &|i| {
                counts[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn a_panicking_task_fails_the_job() {
        let pool = SpinPool::new(4, "test").unwrap();
        let result = catch_unwind(AssertUnwindSafe(|| pool.for_each(10, &|i| assert!(i != 3))));
        assert!(result.is_err());
        let ran = AtomicUsize::new(0);
        pool.for_each(5, &|_| {
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.load(Ordering::Relaxed), 5);
    }
}
