// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of gradients with PyTorch, with tensors on the GPU. See
//! `tests/parity/suites/gpu_autograd_ops.py`.

#[macro_use]
mod common;

use common::gradients::{Setting, compared_arguments, exists, known_difference};
use parking_lot::{Mutex, MutexGuard};
use serde_json::Value;
use std::collections::BTreeSet;
use torch2rust_aten::{BackwardOpts, Generator, GeneratorOpts, Tensor, ops};
use torch2rust_c10::{Device, DeviceType, Error, ErrorKind, ScalarType};
use torch2rust_parity::boxed::pattern;
use torch2rust_parity::tensors::assert_close;
use torch2rust_parity::{Suite, Tolerance};

/// Attention has a separate implementation for the CPU.
const NOT_ON_GPU: &[&str] = &["_scaled_dot_product_flash_attention_for_cpu"];

/// Whether the call is one of these, or a gradient that consists of them.
fn is_left_to_cpu(call: &Value) -> bool {
    let name = call["op"].as_str().unwrap().split('.').next().unwrap();
    let name = name.trim_end_matches('_').trim_end_matches("_backward");
    NOT_ON_GPU.contains(&name)
}

/// Whether the call draws random numbers, which depend on the device.
fn is_random(call: &Value) -> bool {
    let is_dropout = call["op"].as_str().unwrap().trim_end_matches('_').ends_with("dropout");
    is_dropout
        && call["args"]["train"] != false
        && ![0.0, 1.0].contains(&call["args"]["p"].as_f64().unwrap())
}

struct Gpu;

impl Setting for Gpu {
    fn device(&self) -> Device {
        if torch2rust_gpu::cuda::is_available() {
            torch2rust_gpu::cuda::CUDA
        } else {
            Device::new(DeviceType::MPS, 0)
        }
    }

    fn known_difference(&self, call: &Value, expected: &Value) -> Option<&'static str> {
        let message = expected["first"]["message"].as_str().unwrap_or("");
        match call["op"].as_str().unwrap().split('.').next().unwrap() {
            "group_norm" | "native_group_norm" | "native_group_norm_backward"
                if expected["message"] == "CUDA error: invalid configuration argument"
                    && call["args"]["input"]["size"]
                        .as_array()
                        .is_some_and(|s| s.iter().any(|n| n == 0)) =>
            {
                Some("PyTorch CUDA launches an empty normalization grid")
            }
            "_standard_gamma" if expected["first"]["self"].is_array() => {
                Some("test_sample_gradients compares the implicit derivative at the GPU sample")
            }
            "rrelu" | "rrelu_" | "rrelu_with_noise" | "rrelu_with_noise_"
                if call["args"]["training"] == true && expected["first"]["self"].is_array() =>
            {
                Some("test_mps_rrelu_gradients replays the GPU slopes with PyTorch")
            }
            _ if is_random(call) => Some("`a_random_mask_applies_to_the_gradient` has these"),
            "scaled_dot_product_attention"
                if call["args"]["dropout_p"].as_f64().is_some_and(|p| p > 0.0 && p < 1.0) =>
            {
                Some("the numbers of a generator depend on the device")
            }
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
            // The same for a table whose rows have no elements.
            "embedding_backward" | "embedding_dense_backward"
                if message.contains("out of DATA bounds")
                    && ["grad", "grad_output"].iter().any(|name| {
                        let size = call["args"][*name]["size"].as_array();
                        size.is_some_and(|size| size.last() == Some(&0.into()))
                    }) =>
            {
                Some("the GPU does not look at an index that selects nothing")
            }
            _ => None,
        }
    }

    fn accepts(&self, call: &Value, error: &Error) -> bool {
        let is_missing = error.kind() == ErrorKind::NotImplemented && is_left_to_cpu(call);
        let is_float64 = self.device().is_mps()
            && error.kind() == ErrorKind::Type
            && error.message().contains("float64");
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
    if !Gpu.device().is_cuda() && !torch2rust_gpu::mps::is_available() {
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
            let is_compared = (Gpu.device().is_cuda()
                || !call["args"].to_string().contains("float64"))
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
    assert_eq!(
        missing,
        ["_standard_gamma: self", "to.device: self"],
        "these have tests of their own"
    );
}

/// Different streams produce different implicit derivatives. Evaluate the CPU kernel
/// checked against PyTorch at exactly the sample saved by the GPU backward node.
#[test]
fn standard_gamma_uses_the_saved_sample() {
    let Some(_turn) = turn() else { return };
    let device = Gpu.device();
    let generator = Generator::new_opts(GeneratorOpts { device }).manual_seed(142);
    let alpha = Tensor::from_slice(&[0.5f32, 2., 3., 10., 3., 1.5], [2, 3]);
    let input = alpha.to(device).requires_grad_();
    let sample = ops::_standard_gamma::call(&input, Some(&generator)).unwrap();
    sample.sum().backward();
    let expected =
        ops::_standard_gamma_grad::call(&alpha, &sample.detach().to(DeviceType::CPU)).unwrap();
    let actual = input.grad().unwrap().to_vec::<f32>();
    for (value, reference) in actual.iter().zip(expected.to_vec::<f32>()) {
        assert!((value - reference).abs() <= 1e-4 + 1e-4 * reference.abs());
    }
}

#[test]
fn fused_dropout_derivative_matches_fixed_seed_differences() {
    let Some(_turn) = turn() else { return };
    let device = Gpu.device();
    let draw = |input: &Tensor| {
        let generator = Generator::new_opts(GeneratorOpts { device }).manual_seed(25);
        ops::_fused_dropout::call(input, 0.5, Some(&generator)).unwrap().0
    };
    let x = Tensor::from_slice(&[1f32; 64], [64]).to(device).requires_grad_();
    draw(&x).sum().backward();
    // With keep probability one half and a binary step, both differences are exact.
    let step = 1.0 / 64.0;
    let high = draw(&x.detach().add_scalar(step));
    let low = draw(&x.detach().sub_scalar(step));
    let differences = (high - low).div_scalar(2. * step);
    assert_eq!(x.grad().unwrap().to_vec::<f32>(), differences.to_vec::<f32>());
}

#[test]
fn group_norm_of_a_frozen_input() {
    let Some(_turn) = turn() else { return };
    common::gradients::group_norm_of_a_frozen_input(Gpu.device());
}

/// The gradient goes through the elements that the function kept, with the same factor.
#[test]
fn a_random_mask_applies_to_the_gradient() {
    let Some(_turn) = turn() else { return };
    let gpu = Gpu.device();
    let values: Vec<f32> = (1..=2000).map(|i| i as f32 / 64.0).collect();
    let weights: Vec<f32> = (1..=2000).map(|i| (i % 13) as f32 - 6.0).collect();
    let weight = Tensor::from_slice(&weights, [40, 50]).to(gpu);
    for is_inplace in [false, true] {
        let x = Tensor::from_slice(&values, [40, 50]).to(gpu).requires_grad_();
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

/// Numbers around zero that do not repeat soon.
fn numbers(sizes: &[i64], seed: usize) -> Tensor {
    let count = sizes.iter().product::<i64>() as usize;
    let number = |i: usize| (((i * 7919 + seed * 104_729) % 10_007) as f32 / 10_007.0 - 0.5) * 2.0;
    Tensor::from_slice(&(0..count).map(number).collect::<Vec<_>>(), sizes)
}

/// The suite has small tensors. Here are more places than the kernels take at once, with widths for each
/// of their variants, and one that they leave to other operators. `cpu_ops` of the CPU compares the
/// reference with PyTorch at such sizes.
#[test]
fn long_attention_agrees_with_the_cpu() {
    let Some(_turn) = turn() else { return };
    let gpu = Gpu.device();
    let shapes = [
        (2, 3, 33, 40, 8),
        (2, 4, 64, 64, 32),
        (1, 2, 65, 63, 5),
        (1, 1, 130, 300, 64),
        (1, 2, 1, 100, 96),
        (2, 1, 31, 32, 128),
        (1, 1, 40, 50, 168),
        (1, 1, 35, 33, 200),
        // Around the 8 and 32 places of the tiles, and the 256 from which on some are wider.
        (1, 2, 7, 40, 16),
        (1, 2, 8, 40, 16),
        (1, 2, 9, 32, 16),
        (1, 2, 40, 7, 16),
        (1, 2, 32, 9, 16),
        (1, 1, 12, 255, 8),
        (1, 1, 260, 256, 8),
        (1, 1, 33, 257, 12),
    ];
    for (batch, heads, length, places, width) in shapes {
        let query = numbers(&[batch, length, heads, width], 1);
        let key = numbers(&[batch, places, heads, width], 2);
        let value = numbers(&[batch, places, heads, width], 3);
        let given = numbers(&[batch, heads, length, width], 4);
        let mut visible = numbers(&[length, places], 5).try_gt_scalar(-0.3).unwrap();
        // One place that sees nothing.
        let rows = Tensor::from_slice(&(0..length).collect::<Vec<_>>(), [length, 1]);
        visible = visible.logical_and(&rows.ne_scalar(length / 2));
        let added = numbers(&[batch, 1, length, places], 6);
        for (mask, is_causal, scale) in [
            (None, false, None),
            (None, true, None),
            (Some(&visible), false, None),
            (Some(&added), false, Some(0.7)),
        ] {
            let grads = |device: Device, dtype: ScalarType| {
                let to = |x: &Tensor| x.to((dtype, device));
                let leaves = [&query, &key, &value].map(|x| to(x).requires_grad_());
                let [q, k, v] = [0, 1, 2].map(|i| leaves[i].transpose(1, 2));
                let mask = mask.map(|mask| match mask.dtype() {
                    ScalarType::Bool => mask.to(device),
                    _ => to(mask),
                });
                let attention = ops::scaled_dot_product_attention::call;
                let y = attention(&q, &k, &v, mask.as_ref(), 0.0, is_causal, scale, false).unwrap();
                y.backward_opts(BackwardOpts { gradient: Some(&to(&given)), ..Default::default() });
                let grads = leaves.iter().map(|leaf| leaf.grad().unwrap());
                let all = std::iter::once(y.detach()).chain(grads);
                all.map(|x| x.to(DeviceType::CPU).to(ScalarType::Double)).collect::<Vec<_>>()
            };
            let actual = grads(gpu, ScalarType::Float);
            let expected = grads(DeviceType::CPU.into(), ScalarType::Double);
            for (what, (actual, expected)) in
                ["output", "query", "key", "value"].iter().zip(actual.iter().zip(&expected))
            {
                let largest = |x: Tensor| x.abs().max().to_vec::<f64>()[0];
                let (difference, size) = (largest(actual - expected), largest(expected.clone()));
                assert!(
                    difference <= 1e-5 + 1e-4 * size,
                    "{what} of {:?}, causal {is_causal}, mask {}: {difference} at a size of {size}",
                    (batch, heads, length, places, width),
                    mask.is_some(),
                );
            }
        }
    }
}

#[test]
fn native_dropout_returns_the_mask_used_in_backward() {
    let Some(_turn) = turn() else { return };
    let x = Tensor::from_slice(&[1f32; 8192], [256, 32]).to(Gpu.device()).requires_grad_();
    let draw = || {
        torch2rust_aten::manual_seed(19);
        ops::native_dropout::call(&x, 0.5, Some(true)).unwrap()
    };
    let (y, mask) = draw();
    let (again, repeated) = draw();
    assert_eq!(mask.to_vec::<bool>(), repeated.to_vec::<bool>());
    assert_eq!(y.detach().to_vec::<f32>(), again.detach().to_vec::<f32>());
    let kept = mask.to_vec::<bool>().into_iter().filter(|&b| b).count() as f64;
    // Hoeffding's inequality, two-sided failure probability at most 1e-12.
    let n = mask.numel() as f64;
    assert!((kept / n - 0.5).abs() <= (2e12_f64.ln() / (2. * n)).sqrt());
    y.sum().backward();
    let expected = mask.to(ScalarType::Float).mul_scalar(2.).to_vec::<f32>();
    assert!(expected.contains(&0.) && expected.contains(&2.));
    assert_eq!(y.detach().to_vec::<f32>(), expected);
    assert_eq!(x.grad().unwrap().to_vec::<f32>(), expected);
}

#[test]
fn cuda_ctc_costs_and_saved_gradients() {
    use torch2rust_parity::tensors::tensor;
    let Some(_turn) = turn() else { return };
    let device = Gpu.device();
    if !device.is_cuda() {
        println!("skipped: CUDA CTC requires an NVIDIA device");
        return;
    }
    let tol = Tolerance::gpu("float32");
    for case in Suite::load("cuda_ctc").cases {
        let times = tensor(&case.inputs["times"]);
        let sizes = tensor(&case.inputs["sizes"]);
        let x = tensor(&case.inputs["x"]).to(device).requires_grad_();
        let y = tensor(&case.inputs["labels"]);
        let g = tensor(&case.inputs["grad"]).to(device);
        let (loss, raw) = if case.name == "tensor" {
            assert!(ops::_use_cudnn_ctc_loss_tensor::call(&x, &y, &times, &sizes, 0).unwrap());
            ops::_cudnn_ctc_loss_tensor::call(&x, &y, &times, &sizes, 0, true, false).unwrap()
        } else {
            assert!(ops::_use_cudnn_ctc_loss::call(&x, &y, &[4, 4], &[2, 2], 0).unwrap());
            ops::_cudnn_ctc_loss::call(&x, &y, &[4, 4], &[2, 2], 0, true, false).unwrap()
        };
        assert!(loss.requires_grad());
        assert!(!raw.requires_grad());
        assert_eq!(loss.strides().as_slice(), &[1]);
        assert_eq!(raw.strides(), x.strides());
        assert_close("costs", &loss, &case.outputs[0], tol);
        assert_close("raw gradient", &raw, &case.outputs[1], tol);
        loss.try_mul(&g).unwrap().sum().backward();
        assert_close("scaled gradient", &x.grad().unwrap(), &case.outputs[2], tol);
        // Only Rust gets unequal length arrays. The original can read past
        // input_lengths when checking eligibility.
        let short = Tensor::from_slice(&[4i32], [1]);
        assert!(!ops::_use_cudnn_ctc_loss_tensor::call(&x, &y, &short, &sizes, 0).unwrap());
        assert!(!ops::_use_cudnn_ctc_loss::call(&x, &y, &[4], &[2, 2], 0).unwrap());
        assert!(ops::_cudnn_ctc_loss_tensor::call(&x, &y, &short, &sizes, 0, true, false).is_err());
        assert!(ops::_cudnn_ctc_loss::call(&x, &y, &[4], &[2, 2], 0, true, false).is_err());
    }
}
