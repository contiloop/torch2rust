// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code)]

pub mod boxed;
pub mod calls;
pub mod random;
pub mod reference;

use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

/// Runs `body` on its own thread and fails the test when it takes longer than `limit`. A deadlock
/// thus becomes a failure instead of a test run that never ends.
pub fn within<R: Send + 'static>(limit: Duration, body: impl FnOnce() -> R + Send + 'static) -> R {
    let (sender, receiver) = channel();
    let worker = std::thread::spawn(move || {
        let result = body();
        let _ = sender.send(());
        result
    });
    match receiver.recv_timeout(limit) {
        Err(RecvTimeoutError::Timeout) => panic!("the test did not finish within {limit:?}"),
        // A disconnect without a message means that the body panicked; `join` reports it.
        Ok(()) | Err(RecvTimeoutError::Disconnected) => match worker.join() {
            Ok(result) => result,
            Err(panic) => std::panic::resume_unwind(panic),
        },
    }
}
