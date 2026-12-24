// SPDX-License-Identifier: BSD-3-Clause

//! Makes the calls of `aten_ops` with tensors on the GPU and compares the results with PyTorch. See
//! `tests/parity/suites/gpu_aten_ops.py` for what counts as right.

mod common;

use common::{MPS, has_gpu};
use parking_lot::Mutex;
use serde_json::Value;
use torch2rust_c10::Device;
use torch2rust_parity::Suite;
use torch2rust_parity::calls::{Setting, compare, cpu_tolerance};

struct Gpu;

impl Setting for Gpu {
    fn device(&self, _call: &Value) -> Device {
        MPS
    }

    fn is_known_difference(&self, _family: &str, _call: &Value, _expected: &Value) -> bool {
        false
    }

    /// The tolerance for a GPU in the requirements, 1e-4 for `float32`.
    fn tolerance(&self, _call: &Value, dtype: &str) -> f64 {
        if dtype == "float32" { 1e-4 } else { cpu_tolerance(dtype) }
    }
}

/// One test for each family. They take turns, because an index outside a tensor is reported to
/// whoever waits for the GPU next.
macro_rules! families {
    ($($name:ident)*) => {
        $(#[test]
        fn $name() {
            if !has_gpu() {
                return;
            }
            let _alone = turn();
            let suite = Suite::load("gpu_aten_ops");
            let case = suite.cases.iter().find(|case| case.name == stringify!($name)).unwrap();
            compare(case, &Gpu);
        })*

        #[test]
        fn every_family_has_a_test() {
            let names = [$(stringify!($name)),*];
            let suite = Suite::load("gpu_aten_ops");
            assert!(suite.cases.iter().all(|case| names.contains(&case.name.as_str())));
        }
    };
}

fn turn() -> parking_lot::MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock()
}

families! {
    binary unary clamps ternary reductions matrices einsums views concatenations indexing softmaxes
    losses sorting factories conversions backwards others
    overlaps variants computed
}
