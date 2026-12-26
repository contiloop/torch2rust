// SPDX-License-Identifier: BSD-3-Clause

//! The example `examples/rust/mnist_mlp` next to its Python twin with PyTorch, on the real data. See
//! `tests/parity/suites/mnist_mlp.py`.

#[path = "../../../examples/rust/mnist_mlp/src/main.rs"]
#[allow(dead_code, reason = "the tests have a loop of their own instead of `main`")]
mod example;
#[path = "../../../examples/rust/mnist_mlp/src/mnist.rs"]
#[allow(clippy::duplicate_mod, reason = "the example keeps its modules to itself")]
mod mnist;

use example::Net;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use torch::Device;
use torch::nn::Module;
use torch::optim::{SGD, SGDOpts};
use torch::utils::data::{DataLoader, DataLoaderOpts, List, TensorDataset};
use torch2rust as torch;
use torch2rust_parity::tensors::{assert_close, tensor};
use torch2rust_parity::{Case, Suite, Tolerance};

/// The requirement for the losses of the first 100 steps: a relative error of at most this.
const LOSS_TOLERANCE: f64 = 1e-3;
/// The requirement for the accuracy after each epoch: half a percentage point.
const ACCURACY_TOLERANCE: f64 = 0.005;

fn read(part: &str) -> TensorDataset<2> {
    mnist::read(&folder(), part).unwrap()
}

fn folder() -> PathBuf {
    torch2rust_parity::root().join("data/mnist")
}

/// The suite, or `None` without the data. The tests take turns, because they set the default seed and
/// one that measures the time of an epoch should not wait for others.
fn suite() -> Option<(Suite, MutexGuard<'static, ()>)> {
    static TURN: Mutex<()> = Mutex::new(());
    if !folder().join("train-images-idx3-ubyte").exists() {
        let text = "skipped, because the data is missing; `cargo xtask data` downloads it";
        #[allow(clippy::explicit_write, reason = "`eprintln!` only shows it for tests that fail")]
        writeln!(std::io::stderr(), "{text}").unwrap();
        return None;
    }
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    Some((Suite::load("mnist_mlp"), turn))
}

fn case<'a>(suite: &'a Suite, name: &str) -> &'a Case {
    suite.cases.iter().find(|case| case.name == name).unwrap()
}

/// The CPU, and the GPU if this machine has one. PyTorch computes on the CPU for both.
fn devices() -> Vec<(Device, Tolerance)> {
    if torch::cuda::is_available() {
        return vec![(torch::device("cuda"), Tolerance::gpu("float32"))];
    }
    let mut devices = vec![(torch::device("cpu"), Tolerance::cpu("float32"))];
    if torch::mps::is_available() {
        devices.push((torch::device("mps"), Tolerance::gpu("float32")));
    }
    devices
}

fn optimizer(model: &Net) -> SGD {
    SGD::new(model.parameters(), SGDOpts { lr: 0.1, ..Default::default() })
}

/// With the same parameters and batches, the first gradients and 100 losses are the same.
#[test]
fn the_first_steps_follow_pytorch() {
    let Some((suite, _turn)) = suite() else { return };
    let (params, others) = case(&suite, "steps").outputs.split_at(4);
    let [batches, grads @ .., losses] = others else { panic!("there are no losses") };
    let size = batches.shape[1];
    let batches: Vec<usize> = batches.to_f64().iter().map(|index| *index as usize).collect();
    let batches = List(batches.chunks(size).map(<[usize]>::to_vec).collect());
    let opts = DataLoaderOpts { batch_sampler: Some(Arc::new(batches)), ..Default::default() };
    let loader = DataLoader::new(read("train"), opts);

    for (device, tolerance) in devices() {
        let model = Net::new(128);
        assert_eq!((grads.len(), model.parameters().len()), (4, 4));
        {
            let _guard = torch::no_grad();
            for (param, expected) in model.parameters().iter().zip(params) {
                param.copy_(&tensor(expected));
            }
        }
        model.to(device);
        let mut optimizer = optimizer(&model);
        let mut largest = 0f64;
        for (step, ([images, labels], expected)) in loader.iter().zip(losses.to_f64()).enumerate() {
            let (images, labels) = (images.to(device), labels.to(device));
            let loss = example::train_step(&model, &mut optimizer, &images, &labels);
            let loss = loss.item().to_double();
            if step == 0 {
                for ((name, param), expected) in model.named_parameters().iter().zip(grads) {
                    let name = format!("the gradient of {name} on {device}");
                    assert_close(&name, &param.grad().unwrap(), expected, tolerance);
                }
            }
            largest = largest.max((loss - expected).abs() / expected);
        }
        println!("{device}: the losses differ by {largest:.1e} at most");
        assert_eq!(loader.len(), 100);
        assert!(largest <= LOSS_TOLERANCE, "{device}: the losses differ by {largest}");
    }
}

/// With the same seed, three epochs give the accuracy of PyTorch, however many workers there are.
#[test]
fn three_epochs_reach_the_accuracy_of_pytorch() {
    let Some((suite, _turn)) = suite() else { return };
    let case = case(&suite, "epochs");
    let expected = case.outputs[0].to_f64();
    let (train_data, test_data) = (read("train"), read("t10k"));
    for ((device, _), num_workers) in devices().into_iter().zip([2, 0]) {
        torch::manual_seed(case.args["seed"].as_u64().unwrap());
        let (batch_size, shuffle) = (Some(64), true);
        let opts = DataLoaderOpts { batch_size, shuffle, num_workers, ..Default::default() };
        let train_loader = DataLoader::new(train_data.clone(), opts);
        let opts = DataLoaderOpts { batch_size: Some(1000), num_workers, ..Default::default() };
        let test_loader = DataLoader::new(test_data.clone(), opts);
        let model = Net::new(128);
        model.to(device);
        let mut optimizer = optimizer(&model);
        for (epoch, expected) in expected.chunks(2).enumerate() {
            let loss = example::train(&model, &mut optimizer, &train_loader, device);
            let accuracy = example::test(&model, &test_loader, device);
            println!(
                "{device}: epoch {}: {loss:.4} {accuracy:.4}, PyTorch: {expected:.4?}",
                epoch + 1
            );
            let difference = (accuracy - expected[1]).abs();
            assert!(difference <= ACCURACY_TOLERANCE, "{device}: {accuracy} and {}", expected[1]);
        }
        assert_eq!(expected.len(), 6);
    }
}
