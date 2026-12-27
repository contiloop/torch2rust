// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of gradients with PyTorch, with the kernels of the CPU. See `ops.rs`.

#[macro_use]
mod common;

use common::gradients::Setting;
use serde_json::Value;
use torch2rust_parity::Tolerance;

struct Cpu;

impl Setting for Cpu {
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
        torch2rust_autograd::register();
        torch2rust_cpu::register();
        Some(())
    },
    Cpu, families [linear_algebra distances foreach_gradients], others []
);

#[test]
fn group_norm_of_a_frozen_input() {
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    common::gradients::group_norm_of_a_frozen_input(torch2rust_c10::DeviceType::CPU.into());
}
