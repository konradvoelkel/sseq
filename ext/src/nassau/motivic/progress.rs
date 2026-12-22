//! How far the degrees that are computed at the same time have come.

use std::{
    ops::ControlFlow,
    sync::{Condvar, Mutex},
};

/// Hands out the degrees in order, and lets the thread of each wait for that of the one before.
pub(super) struct Progress {
    state: Mutex<State>,
    changed: Condvar,
}

struct State {
    /// The last `s` finished in each degree; [`usize::MAX`] once the whole degree is.
    finished: Vec<usize>,
    /// The next degree nobody has started.
    next: usize,
    /// Whether a thread failed, so that the others should not wait for it.
    failed: bool,
    /// The number of [`Worker`]s that have not stopped.
    working: usize,
}

/// One of the threads that compute, from [`Progress::worker`].
///
/// When it is dropped without having come to the end, by an error or a panic, the computation has
/// failed. Dropping it waits until every worker has stopped, because the driver of the GPU may hang
/// if a thread that used it ends while others use it.
pub(super) struct Worker<'a> {
    progress: &'a Progress,
    succeeded: bool,
}

impl Worker<'_> {
    /// Call `compute` on one degree after the other until there are none left, it breaks off, or
    /// some worker fails.
    pub(super) fn run(
        mut self,
        compute: impl Fn(i32) -> anyhow::Result<ControlFlow<()>>,
    ) -> anyhow::Result<()> {
        while let Some(degree) = self.progress.next_degree() {
            if compute(degree)?.is_break() {
                break;
            }
        }
        self.succeeded = true;
        Ok(())
    }
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        self.progress.update(|state| {
            state.failed |= !self.succeeded;
            state.working -= 1;
        });
        let state = self.progress.state.lock().unwrap();
        let _state = self
            .progress
            .changed
            .wait_while(state, |state| state.working > 0)
            .unwrap();
    }
}

impl Progress {
    /// The degrees through `done` are finished, and those after it through `max_degree` are to do.
    pub(super) fn new(done: i32, max_degree: i32) -> Self {
        let next = done as usize + 1;
        let mut finished = vec![usize::MAX; next];
        finished.resize(max_degree as usize + 1, 0);
        Self {
            state: Mutex::new(State {
                finished,
                next,
                failed: false,
                working: 0,
            }),
            changed: Condvar::new(),
        }
    }

    /// Register a thread before it starts.
    pub(super) fn worker(&self) -> Worker<'_> {
        self.update(|state| state.working += 1);
        Worker {
            progress: self,
            succeeded: false,
        }
    }

    /// Take the next degree, if there is one and no thread has failed.
    fn next_degree(&self) -> Option<i32> {
        let mut state = self.state.lock().unwrap();
        if state.failed || state.next == state.finished.len() {
            return None;
        }
        state.next += 1;
        Some(state.next as i32 - 1)
    }

    /// Wait until `(s, degree)` is finished. Breaks if some thread failed.
    pub(super) fn wait_for(&self, degree: i32, s: usize) -> ControlFlow<()> {
        let state = self.state.lock().unwrap();
        let state = self
            .changed
            .wait_while(state, |state| {
                !state.failed && state.finished[degree as usize] < s
            })
            .unwrap();
        if state.failed {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    /// Record that `(s, degree)` is finished.
    pub(super) fn finish_step(&self, degree: i32, s: usize) {
        self.update(|state| state.finished[degree as usize] = s);
    }

    /// Record that everything in the degree is finished.
    pub(super) fn finish_degree(&self, degree: i32) {
        self.finish_step(degree, usize::MAX);
    }

    /// Change the state and wake the threads that wait.
    fn update(&self, f: impl FnOnce(&mut State)) {
        f(&mut self.state.lock().unwrap());
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread that fails ends the ones that wait for it, and its error is the result.
    #[test]
    fn failure_ends_the_wait() {
        let progress = Progress::new(0, 3);
        let compute = |degree: i32| {
            anyhow::ensure!(degree != 1, "degree 1 fails");
            Ok(progress.wait_for(degree - 1, 1))
        };
        let results: Vec<_> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..3)
                .map(|_| progress.worker())
                .map(|worker| scope.spawn(|| worker.run(compute)))
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert_eq!(results.iter().filter(|r| r.is_err()).count(), 1);
        assert_eq!(progress.next_degree(), None);
    }

    #[test]
    fn degrees_come_in_order() {
        let progress = Progress::new(2, 5);
        let degrees: Vec<i32> = std::iter::from_fn(|| progress.next_degree()).collect();
        assert_eq!(degrees, vec![3, 4, 5]);
        assert!(progress.wait_for(2, 100).is_continue());
        assert_eq!(Progress::new(5, 5).next_degree(), None);
    }
}
