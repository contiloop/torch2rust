// SPDX-License-Identifier: BSD-3-Clause

//! A number that is computed on first use.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Like `OnceLock<usize>`, but no thread ever waits for another one. If several need the number at
/// the same time, each computes it. A thread that waits at a `OnceLock` in a forked process may end
/// the process, as `pool` explains.
pub struct OnceNumber(AtomicUsize);

/// Marks a number that is not known yet.
const UNKNOWN: usize = usize::MAX;

impl OnceNumber {
    pub const fn new() -> OnceNumber {
        OnceNumber(AtomicUsize::new(UNKNOWN))
    }

    /// The number. `compute` must return the same one each time.
    pub fn get_or_init(&self, compute: impl FnOnce() -> usize) -> usize {
        match self.0.load(Ordering::Relaxed) {
            UNKNOWN => {
                let number = compute();
                self.0.store(number, Ordering::Relaxed);
                number
            }
            number => number,
        }
    }
}
