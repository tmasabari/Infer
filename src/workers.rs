//! Persistent static sharding for projection rows and attention heads.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
};

use crate::{Error, Result};

pub const MAX_THREADS: usize = 16;

struct Job {
    shard: *mut (),
    run: unsafe fn(*mut ()),
}

// SAFETY: A job is published to exactly one worker and is drained before the
// stack-borrowed shard can be dropped. The shard owns a disjoint mutable slice
// and its callback is shared only when it implements Sync.
unsafe impl Send for Job {}

struct Shared {
    state: Mutex<State>,
    ready: Condvar,
    done: Condvar,
}

#[derive(Default)]
struct State {
    stop: bool,
    pending: usize,
    failed: bool,
    jobs: [Option<Job>; MAX_THREADS],
}

pub struct Workers {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    pub fn new(threads: usize) -> Result<Self> {
        if !(1..=MAX_THREADS).contains(&threads) {
            return Err(Error::new(
                "invalid_config",
                "threads must be between 1 and 16",
            ));
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            ready: Condvar::new(),
            done: Condvar::new(),
        });
        let mut pool = Self {
            shared,
            threads: Vec::with_capacity(threads - 1),
        };
        for index in 1..threads {
            let shared = Arc::clone(&pool.shared);
            let worker = thread::Builder::new()
                .name(format!("cpuinfer-{index}"))
                .spawn(move || worker(&shared, index))
                .map_err(|e| Error::io("worker_start", "could not start compute worker", e))?;
            pool.threads.push(worker);
        }
        Ok(pool)
    }

    pub fn chunks(
        &mut self,
        output: &mut [f32],
        width: usize,
        calculate: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<()> {
        self.partitions(output, width, |start, part| {
            for (i, chunk) in part.chunks_exact_mut(width).enumerate() {
                calculate(start + i, chunk);
            }
        })
    }

    pub fn partitions(
        &mut self,
        output: &mut [f32],
        width: usize,
        calculate: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<()> {
        assert!(width != 0 && output.len().is_multiple_of(width));
        let count = output.len() / width;
        let threads = self.threads.len() + 1;
        if threads == 1 || count < threads {
            calculate(0, output);
            return Ok(());
        }

        struct Shard<'a, F> {
            start: usize,
            output: &'a mut [f32],
            calculate: &'a F,
        }

        unsafe fn execute<F: Fn(usize, &mut [f32])>(ptr: *mut ()) {
            // SAFETY: The job was made from a live and uniquely assigned Shard<F>.
            let shard = unsafe { &mut *ptr.cast::<Shard<'_, F>>() };
            (shard.calculate)(shard.start, shard.output);
        }

        fn job<F: Fn(usize, &mut [f32])>(shard: &mut Shard<'_, F>) -> Job {
            Job {
                shard: std::ptr::from_mut(shard).cast(),
                run: execute::<F>,
            }
        }

        let mut remaining = output;
        let mut shards: [_; MAX_THREADS] = std::array::from_fn(|index| {
            let start = count * index / threads;
            let end = count * (index + 1).min(threads) / threads;
            let size = if index < threads {
                (end - start) * width
            } else {
                0
            };
            let (output, rest) = std::mem::take(&mut remaining).split_at_mut(size);
            remaining = rest;
            Shard {
                start,
                output,
                calculate: &calculate,
            }
        });

        let (local, remote) = shards.split_first_mut().expect("at least one shard");
        {
            let mut state = self.shared.state.lock().unwrap();
            state.failed = false;
            state.pending = threads - 1;
            for (slot, shard) in state.jobs[1..threads].iter_mut().zip(remote) {
                *slot = Some(job(shard));
            }
        }
        self.shared.ready.notify_all();
        let local = run_job(job(local));
        let state = self
            .shared
            .done
            .wait_while(self.shared.state.lock().unwrap(), |s| s.pending != 0)
            .unwrap();
        if !local || state.failed {
            return Err(Error::new("worker_error", "a native compute shard failed"));
        }
        Ok(())
    }
}

fn run_job(job: Job) -> bool {
    // SAFETY: The submitting call waits for completion, even if a shard panics.
    catch_unwind(AssertUnwindSafe(|| unsafe { (job.run)(job.shard) })).is_ok()
}

fn worker(shared: &Shared, index: usize) {
    let mut state = shared.state.lock().unwrap();
    loop {
        state = shared
            .ready
            .wait_while(state, |s| !s.stop && s.jobs[index].is_none())
            .unwrap();
        if state.stop {
            return;
        }
        let job = state.jobs[index].take().unwrap();
        drop(state);
        let success = run_job(job);
        state = shared.state.lock().unwrap();
        state.failed |= !success;
        state.pending -= 1;
        if state.pending == 0 {
            shared.done.notify_one();
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().stop = true;
        self.shared.ready.notify_all();
        for worker in self.threads.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_shards_cover_each_row_once() {
        for threads in [1, 2, 4, 8, 16] {
            let mut pool = Workers::new(threads).unwrap();
            let mut rows = [0.0; 53 * 3];
            for _ in 0..3 {
                pool.chunks(&mut rows, 3, |i, row| row[0] += (i + 1) as f32)
                    .unwrap();
            }
            for (i, row) in rows.as_chunks::<3>().0.iter().enumerate() {
                assert_eq!(row, &[(i + 1) as f32 * 3.0, 0.0, 0.0]);
            }
        }
    }

    #[test]
    fn workers_are_drained_when_a_shard_panics() {
        let mut pool = Workers::new(4).unwrap();
        let mut rows = [0.0; 16];
        assert_eq!(
            pool.chunks(&mut rows, 1, |i, _| assert_ne!(i, 5))
                .unwrap_err()
                .code,
            "worker_error"
        );
        pool.chunks(&mut rows, 1, |_, row| row[0] = 1.0).unwrap();
        assert_eq!(rows, [1.0; 16]);
    }
}
