// SPDX-License-Identifier: BSD-3-Clause

//! Compares the gradients of thousands of operator calls with the reference PyTorch, with kernels that
//! are plain loops. See `tests/parity/suites/autograd_ops.py`.

#[macro_use]
mod common;

use common::gradients::Setting;
use serde_json::Value;
use torch2rust_parity::Tolerance;

struct Reference;

impl Setting for Reference {
    fn known_difference(&self, _call: &Value, _expected: &Value) -> Option<&'static str> {
        None
    }

    fn tolerance(&self, _call: &Value, dtype: &str) -> Tolerance {
        Tolerance::cpu(dtype)
    }
}

gradient_tests!(
    "autograd_ops",
    || {
        common::register();
        Some(())
    },
    Reference, families [linear_algebra distances foreach_gradients], others []
);
