// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of gradients with PyTorch, with tensors on the GPU. See
//! `tests/parity/suites/gpu_autograd_ops.py`.

#[macro_use]
mod common;

use common::gradients::Setting;
use parking_lot::{Mutex, MutexGuard};
use serde_json::Value;
use torch2rust_c10::{Device, DeviceType, Error, ErrorKind};
use torch2rust_parity::Tolerance;

/// Operators that the requirements leave to the CPU.
const NOT_ON_GPU: &[&str] = &["cumprod", "cumsum", "multinomial", "prod", "sort", "topk", "unfold"];

struct Gpu;

impl Setting for Gpu {
    fn device(&self) -> Device {
        Device::new(DeviceType::MPS, 0)
    }

    fn known_difference(&self, call: &Value, expected: &Value) -> Option<&'static str> {
        let message = expected["first"]["message"].as_str().unwrap_or("");
        match call["op"].as_str().unwrap().split('.').next().unwrap() {
            "dropout" | "dropout_" => Some("the numbers of a generator depend on the device"),
            // The reference ran on the CPU, where both are different calls.
            "to" if call["op"] == "to.device" => Some("the tensor is on the GPU already"),
            "tensor_split" if call["op"].as_str().unwrap().contains("tensor_indices") => {
                Some("the indices have to be on the CPU")
            }
            // The gradient selects from it at an index that is out of range. PyTorch reports that on
            // the CPU, and on `mps` only if the result has elements.
            "index_add" | "index_add_"
                if message.contains("out of DATA bounds")
                    && call["args"]["self"]["value"].as_array().is_some_and(Vec::is_empty) =>
            {
                Some("the GPU does not look at an index that selects nothing")
            }
            _ => None,
        }
    }

    fn accepts(&self, call: &Value, error: &Error) -> bool {
        let is_missing = error.kind() == ErrorKind::NotImplemented
            && NOT_ON_GPU.iter().any(|name| error.message().contains(&format!("aten::{name}")));
        let is_float64 = error.kind() == ErrorKind::Type && error.message().contains("float64");
        is_missing || (is_float64 && call["args"].to_string().contains("float64"))
    }

    fn tolerance(&self, _call: &Value, dtype: &str) -> Tolerance {
        Tolerance::gpu(dtype)
    }
}

/// The tests take turns, because the GPU reports an error of a command to whoever waits next.
fn turn() -> Option<MutexGuard<'static, ()>> {
    static TURN: Mutex<()> = Mutex::new(());
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    torch2rust_gpu::register();
    if !torch2rust_gpu::mps::is_available() {
        println!("skipped, because this machine has no GPU for torch2rust");
        return None;
    }
    Some(TURN.lock())
}

gradient_tests!("gpu_autograd_ops", turn, Gpu);
