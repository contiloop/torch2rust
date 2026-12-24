// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of gradients with PyTorch, with tensors on the GPU. See
//! `tests/parity/suites/gpu_autograd_ops.py`.

#[macro_use]
mod common;

use common::gradients::Setting;
use parking_lot::{Mutex, MutexGuard};
use serde_json::Value;
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::{BackwardOpts, backward_opts};
use torch2rust_c10::{Device, DeviceType, Error, ErrorKind, ScalarType};
use torch2rust_parity::Tolerance;

/// Operators that the requirements leave to the CPU, and one that is for the CPU by name.
const NOT_ON_GPU: &[&str] = &[
    "cumprod",
    "cumsum",
    "multinomial",
    "prod",
    "sort",
    "topk",
    "unfold",
    "_scaled_dot_product_flash_attention_for_cpu",
];

struct Gpu;

impl Setting for Gpu {
    fn device(&self) -> Device {
        Device::new(DeviceType::MPS, 0)
    }

    fn known_difference(&self, call: &Value, expected: &Value) -> Option<&'static str> {
        let message = expected["first"]["message"].as_str().unwrap_or("");
        match call["op"].as_str().unwrap().split('.').next().unwrap() {
            "dropout" | "dropout_" => Some("the numbers of a generator depend on the device"),
            "scaled_dot_product_attention"
                if call["args"]["dropout_p"].as_f64().is_some_and(|p| p > 0.0 && p < 1.0) =>
            {
                Some("the numbers of a generator depend on the device")
            }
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
    let gpu = Device::new(DeviceType::MPS, 0);
    let shapes = [
        (2, 3, 33, 40, 8),
        (2, 4, 64, 64, 32),
        (1, 2, 65, 63, 5),
        (1, 1, 130, 300, 64),
        (1, 2, 1, 100, 96),
        (2, 1, 31, 32, 128),
        (1, 1, 40, 50, 168),
        (1, 1, 35, 33, 200),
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
                let given = [Some(to(&given))];
                let opts = BackwardOpts { grad_tensors: Some(&given), ..BackwardOpts::default() };
                backward_opts(std::slice::from_ref(&y), opts);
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
