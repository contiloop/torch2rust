// SPDX-License-Identifier: BSD-3-Clause

//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;
use torch2rust_c10::ScalarType;
use torch2rust_parity::{Case, Suite, TensorData};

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

pub fn case<'a>(suite: &'a Suite, name: &str) -> &'a Case {
    suite
        .cases
        .iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("the suite has no case {name}"))
}

pub fn int64s(tensor: &TensorData) -> Vec<i64> {
    assert_eq!(tensor.dtype, "int64");
    tensor.bytes.as_chunks::<8>().0.iter().map(|bytes| i64::from_le_bytes(*bytes)).collect()
}

/// The numbers of an `int64` or `bool` table.
pub fn numbers(tensor: &TensorData) -> Vec<i64> {
    match tensor.dtype.as_str() {
        "bool" => tensor.bytes.iter().map(|byte| i64::from(*byte)).collect(),
        _ => int64s(tensor),
    }
}

pub fn dtype(name: &str) -> ScalarType {
    ScalarType::from_name(name).unwrap_or_else(|| panic!("unknown dtype {name}"))
}
