// SPDX-License-Identifier: BSD-3-Clause

//! What autograd and hooks see while the GPU joins commands. `crates/torch2rust-gpu/tests/joining.rs`
//! has the cases without gradients.

mod common;

use common::program;
use parking_lot::{Mutex, MutexGuard};
use serde_json::Value;
use std::sync::Arc;
use torch2rust_aten::{BackwardOpts, Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Device, DeviceType, Scalar};
use torch2rust_gpu::commands::{Joining, set_joining, try_counts};
use torch2rust_gpu::mps;
use torch2rust_parity::Suite;

const MPS: Device = Device::new(DeviceType::MPS, 0);

/// The tests take turns, because the switch and the counters belong to the whole process.
struct Turn(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Drop for Turn {
    fn drop(&mut self) {
        set_joining(Joining::On);
    }
}

fn turn() -> Option<Turn> {
    static TURN: Mutex<()> = Mutex::new(());
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    torch2rust_gpu::register();
    if !mps::is_available() {
        println!("skipped, because this machine has no GPU for torch2rust");
        return None;
    }
    Some(Turn(TURN.lock()))
}

fn leaf() -> Tensor {
    let values: Vec<f32> = (0..500).map(|i| ((i * 37 + 11) % 101 - 50) as f32 / 40.0).collect();
    let leaf = Tensor::from_vec(values, [500]).to(MPS).requires_grad_();
    mps::synchronize();
    leaf
}

fn bits(tensors: &[Tensor]) -> Vec<Vec<u32>> {
    let bits = |x: &Tensor| x.detach().to_vec::<f32>().into_iter().map(f32::to_bits).collect();
    tensors.iter().map(bits).collect()
}

/// Runs a program with and without joined kernels and compares the bits of the tensors that it returns.
/// Returns how many commands were joined.
fn compare(program: impl Fn() -> Vec<Tensor>) -> u64 {
    let run = |joining| {
        set_joining(joining);
        let before = try_counts(MPS).unwrap().joined;
        let results = program();
        let joined = try_counts(MPS).unwrap().joined - before;
        (bits(&results), joined)
    };
    let (separate, none) = run(Joining::Off);
    let (at_once, joined) = run(Joining::AtOnce);
    assert_eq!(at_once, separate);
    assert_eq!(none, 0);
    joined
}

fn add_one(x: &Tensor) -> Tensor {
    ops::add_scalar::call(x, 1.into(), Scalar::Long(1)).unwrap()
}

fn double(x: &Tensor) -> Tensor {
    ops::mul_scalar::call(x, 2.into()).unwrap()
}

/// With a gradient of `z` that is another command.
fn backward(z: &Tensor, x: &Tensor) {
    let gradient = Some(&double(&x.detach()));
    z.backward_opts(BackwardOpts { gradient, ..Default::default() });
}

/// `exp` needs its result for the gradient, and `double` needs nothing.
#[test]
fn a_tensor_that_is_saved_for_the_backward_pass_stays_apart() {
    let Some(_turn) = turn() else { return };
    let x = leaf();
    assert_eq!(compare(|| vec![add_one(&x.exp())]), 0);
    assert_eq!(compare(|| vec![add_one(&double(&x))]), 2);
    let without_graph = || {
        let _guard = no_grad();
        vec![add_one(&x.exp())]
    };
    assert_eq!(compare(without_graph), 2);
    // The gradient is right, whatever was joined.
    let with_gradient = || {
        let x = leaf();
        double(&add_one(&double(&x).exp()).tanh()).sum().backward();
        vec![x.grad().unwrap()]
    };
    compare(with_gradient);
}

#[test]
fn a_tensor_with_a_hook_stays_apart() {
    let Some(_turn) = turn() else { return };
    // Four commands forward and backward, and nothing is saved: the gradient of a sum is a constant.
    let program = |hook: Option<bool>| {
        let x = leaf();
        let y = double(&x);
        if let Some(keeps) = hook {
            let kept = Arc::new(Mutex::new(vec![]));
            let own = kept.clone();
            y.register_hook(Arc::new(move |grad: &Tensor| {
                if keeps {
                    own.lock().push(grad.shallow_clone());
                }
                Ok(None)
            }));
            let z = add_one(&y);
            drop(y);
            let before = try_counts(MPS).unwrap().joined;
            backward(&z, &x);
            let in_backward = try_counts(MPS).unwrap().joined - before;
            assert_eq!(in_backward, 0, "the gradient of `y` goes through the hook");
            let mut results = vec![z, x.grad().unwrap()];
            results.append(&mut kept.lock());
            return results;
        }
        let z = add_one(&y);
        drop(y);
        backward(&z, &x);
        vec![z, x.grad().unwrap()]
    };
    assert_eq!(compare(|| program(None)), 4);
    assert_eq!(compare(|| program(Some(true))), 0);
    // Even if the hook does not look at the gradient.
    assert_eq!(compare(|| program(Some(false))), 0);
}

/// The hook reads the gradient while the commands before and after it wait.
#[test]
fn a_hook_sees_the_right_numbers() {
    let Some(_turn) = turn() else { return };
    let program = || {
        let x = leaf();
        let seen = Arc::new(Mutex::new(vec![]));
        let y = double(&add_one(&x));
        let own = seen.clone();
        y.register_hook(Arc::new(move |grad: &Tensor| {
            own.lock().push(Tensor::from_vec(grad.to_vec::<f32>(), [500]));
            Ok(Some(double(grad)))
        }));
        double(&double(&y).sin()).sum().backward();
        let mut results = vec![x.grad().unwrap()];
        results.append(&mut seen.lock());
        results
    };
    compare(program);
}

#[test]
fn a_tensor_that_retains_its_gradient_stays_apart() {
    let Some(_turn) = turn() else { return };
    let program = |retains: bool| {
        let x = leaf();
        let y = double(&x);
        if retains {
            y.retain_grad();
        }
        let z = add_one(&y);
        // The tensor has the gradient, so it has to live until then.
        backward(&z, &x);
        let mut results = vec![x.grad().unwrap()];
        results.extend(y.grad());
        results
    };
    assert!(compare(|| program(false)) > 0);
    assert_eq!(compare(|| program(true)), 0);
}

/// `float32` in place of `float64`, which the GPU does not have.
fn on_gpu(program: &Value) -> Value {
    serde_json::from_str(&program.to_string().replace("\"float64\"", "\"float32\"")).unwrap()
}

/// The programs of `tests/parity/suites/autograd_programs.py` on the GPU: views, changes in place, hooks
/// and gradients. Nodes, version numbers, errors, what hooks saw and all elements are the same with and
/// without joined kernels, and those of PyTorch.
#[test]
fn programs_do_the_same_as_in_pytorch() {
    let Some(_turn) = turn() else { return };
    let suite = Suite::load("autograd_programs");
    let (mut count, mut without_reference, mut wrong) = (0, 0, Vec::new());
    let before = try_counts(MPS).unwrap().joined;
    for case in &suite.cases {
        let expected: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
        for (original, expected) in case.args["programs"].as_array().unwrap().iter().zip(&expected)
        {
            let program = on_gpu(original);
            let run = |joining| {
                set_joining(joining);
                program::run(&program, MPS)
            };
            let (separate, joined) = (run(Joining::Off), run(Joining::AtOnce));
            count += 1;
            assert_eq!(joined, separate, "{program}");
            let Some(joined) = joined else { continue };
            // Some are about the difference between the two types, which is gone here. And the mean of an
            // inference tensor has the version 2 on the CPU of PyTorch, but 0 on `mps` and here.
            let text = original.to_string();
            let is_about_types = text.contains("float32") || text.contains("other type");
            let has_mean = text.contains("\"mean\"") && text.contains("inference_mode");
            if is_about_types || has_mean {
                without_reference += 1;
                continue;
            }
            // The tolerance for a GPU in the requirements.
            if let Some(why) = program::difference(&joined, expected, 1e-4, String::new()) {
                wrong.push(format!("{}: {why}", original["name"]));
            }
        }
    }
    let joined = try_counts(MPS).unwrap().joined - before;
    println!("{count} programs, {without_reference} without PyTorch, {joined} commands joined");
    assert!(joined > 0);
    assert!(wrong.is_empty(), "{} differ from PyTorch:\n{}", wrong.len(), wrong.join("\n"));
}
