// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of gradients with PyTorch, with tensors on the GPU. See
//! `tests/parity/suites/gpu_autograd_ops.py`.

#[macro_use]
mod common;

use common::gradients::{Setting, compared_arguments, exists, known_difference};
use parking_lot::{Mutex, MutexGuard};
use serde_json::Value;
use std::collections::BTreeSet;
use torch2rust_aten::{BackwardOpts, Tensor, ops};
use torch2rust_c10::{Device, DeviceType, Error, ErrorKind, ScalarType};
use torch2rust_parity::boxed::pattern;
use torch2rust_parity::tensors::assert_close;
use torch2rust_parity::{Suite, Tolerance};

/// Operators that the requirements leave to the CPU.
const NOT_ON_GPU: &[&str] = &["cumprod", "cumsum", "multinomial", "prod", "sort", "topk", "unfold"];

/// Whether the call is one of these, or a gradient that consists of them.
fn is_left_to_cpu(call: &Value) -> bool {
    let name = call["op"].as_str().unwrap().split('.').next().unwrap();
    let name = name.trim_end_matches('_').trim_end_matches("_backward");
    NOT_ON_GPU.contains(&name)
}

/// Whether the call draws random numbers, which depend on the device.
fn is_random(call: &Value) -> bool {
    let is_dropout = call["op"].as_str().unwrap().starts_with("dropout");
    is_dropout
        && call["args"]["train"] == true
        && ![0.0, 1.0].contains(&call["args"]["p"].as_f64().unwrap())
}

struct Gpu;

impl Setting for Gpu {
    fn device(&self) -> Device {
        Device::new(DeviceType::MPS, 0)
    }

    fn known_difference(&self, call: &Value, expected: &Value) -> Option<&'static str> {
        let message = expected["first"]["message"].as_str().unwrap_or("");
        match call["op"].as_str().unwrap().split('.').next().unwrap() {
            _ if is_random(call) => Some("`a_random_mask_applies_to_the_gradient` has these"),
            // The reference ran on the CPU, where nothing had to move.
            "to" if call["op"] == "to.device" => Some("`gradients_move_between_devices` has these"),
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
        let is_missing = error.kind() == ErrorKind::NotImplemented && is_left_to_cpu(call);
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

gradient_tests!("gpu_autograd_ops", turn, Gpu, families[only_here], others["moves"]);

/// Every gradient that the suite has is compared on the GPU for at least one call with elements, unless
/// the operator is left to the CPU. `tests/coverage.rs` checks that the suite has every formula.
#[test]
fn every_gradient_is_compared() {
    let (mut all, mut on_gpu) = (BTreeSet::new(), BTreeSet::new());
    for case in Suite::load("gpu_autograd_ops").cases.iter().filter(|case| case.name != "moves") {
        let records: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
        for (call, expected) in case.args["calls"].as_array().unwrap().iter().zip(&records) {
            if is_left_to_cpu(call) || !exists(call) {
                continue;
            }
            let arguments = compared_arguments(call, expected);
            let is_compared = !call["args"].to_string().contains("float64")
                && Gpu.known_difference(call, expected).is_none()
                && known_difference(call, expected).is_none();
            if is_compared {
                on_gpu.extend(arguments.iter().cloned());
            }
            all.extend(arguments);
        }
    }
    println!("{} gradients", on_gpu.len());
    let missing: Vec<_> = all.difference(&on_gpu).collect();
    assert_eq!(missing, ["to.device: self"], "only this one has a test of its own");
}

/// The gradient goes through the elements that the function kept, with the same factor.
#[test]
fn a_random_mask_applies_to_the_gradient() {
    let Some(_turn) = turn() else { return };
    let mps = Device::new(DeviceType::MPS, 0);
    let values: Vec<f32> = (1..=2000).map(|i| i as f32 / 64.0).collect();
    let weights: Vec<f32> = (1..=2000).map(|i| (i % 13) as f32 - 6.0).collect();
    let weight = Tensor::from_slice(&weights, [40, 50]).to(mps);
    for is_inplace in [false, true] {
        let x = Tensor::from_slice(&values, [40, 50]).to(mps).requires_grad_();
        let y = if is_inplace {
            ops::dropout_::call(&x.clone(), 0.25, true)
        } else {
            ops::dropout::call(&x, 0.25, true)
        };
        let y = y.unwrap();
        y.backward_opts(BackwardOpts { gradient: Some(&weight), ..Default::default() });
        let (y, grad) = (y.detach().to_vec::<f32>(), x.grad().unwrap().to_vec::<f32>());
        let kept = y.iter().filter(|y| **y != 0.0).count();
        assert!((1350..1650).contains(&kept), "{kept} of 2000 are left");
        for i in 0..2000 {
            let expected = if y[i] == 0.0 { 0.0 } else { weights[i] / 0.75 };
            assert!((grad[i] - expected).abs() <= 1e-4, "{}: {} and {expected}", y[i], grad[i]);
        }
    }
}

/// See `moves` in `tests/parity/suites/gpu_autograd_ops.py`.
#[test]
fn gradients_move_between_devices() {
    let Some(_turn) = turn() else { return };
    let suite = Suite::load("gpu_autograd_ops");
    let case = suite.cases.iter().find(|case| case.name == "moves").unwrap();
    let records: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
    if records.is_empty() {
        return println!("skipped, because PyTorch had no GPU");
    }
    let moves = case.args["moves"].as_array().unwrap();
    assert_eq!((records.len(), case.outputs.len()), (moves.len(), moves.len() + 1));
    for ((step, record), expected) in moves.iter().zip(&records).zip(&case.outputs[1..]) {
        let text = |i: usize| step[i].as_str().unwrap();
        let (start, end): (Device, Device) = (text(0).parse().unwrap(), text(1).parse().unwrap());
        let numbers = |period| -> Vec<f32> {
            (0..12).map(|i| pattern(i, ScalarType::Float, period).to::<f32>().unwrap()).collect()
        };
        let x = Tensor::from_vec(numbers(13), [3, 4]).to(start).requires_grad_();
        let kind = if text(2) == "float16" { ScalarType::Half } else { ScalarType::Float };
        let y = ops::to_device::call(&x.t(), end, kind, false, false, None).unwrap();
        let weight = Tensor::from_vec(numbers(19), [4, 3]).to((y.dtype(), y.device()));
        y.backward_opts(BackwardOpts { gradient: Some(&weight), ..Default::default() });
        let grad = x.grad().unwrap();
        assert_eq!(common::grad_fn_name(&y), record[0].as_str(), "{step}");
        assert_eq!(grad.device().device_type(), start.device_type(), "{step}: {record}");
        assert_eq!(grad.dtype(), ScalarType::Float, "{step}: {record}");
        assert_close(&step.to_string(), &grad, expected, Tolerance::gpu("float32"));
    }
}
