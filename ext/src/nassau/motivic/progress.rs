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
}

/// Marks the computation as failed when dropped, unless it is defused.
struct FailOnDrop<'a>(Option<&'a Progress>);

impl Drop for FailOnDrop<'_> {
    fn drop(&mut self) {
        if let Some(progress) = self.0 {
            progress.update(|state| state.failed = true);
        }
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
            }),
            changed: Condvar::new(),
        }
    }

    /// Call `compute` on one degree after the other until there are none left, it breaks off, or
    /// some thread fails, by an error or a panic.
    pub(super) fn run(
        &self,
        compute: impl Fn(i32) -> anyhow::Result<ControlFlow<()>>,
    ) -> anyhow::Result<()> {
        let mut guard = FailOnDrop(Some(self));
        while let Some(degree) = self.next_degree() {
            if compute(degree)?.is_break() {
                break;
            }
        }
        // The driver of the GPU may hang if a thread that used it ends while others use it.
        let last = self.state.lock().unwrap().finished.len() - 1;
        let _ = self.wait_for(last as i32, usize::MAX);
        guard.0 = None;
        Ok(())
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
                .map(|_| scope.spawn(|| progress.run(compute)))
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
