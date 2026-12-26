// SPDX-License-Identifier: BSD-3-Clause

//! The example `examples/rust/mnist_cnn` next to its Python twin with PyTorch, on the real data. See
//! `tests/parity/suites/mnist_cnn.py`.

#[path = "../../../examples/rust/mnist_cnn/src/main.rs"]
#[allow(dead_code, reason = "the tests have a loop of their own instead of `main`")]
mod example;
#[path = "../../../examples/rust/mnist_mlp/src/mnist.rs"]
#[allow(clippy::duplicate_mod, reason = "the example keeps its modules to itself")]
mod mnist;

use example::Net;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;
use torch::Device;
use torch::nn::Module;
use torch::optim::{Adam, AdamOpts};
use torch::utils::data::{DataLoader, DataLoaderOpts, List, TensorDataset};
use torch2rust as torch;
use torch2rust_parity::tensors::{assert_close, data, tensor};
use torch2rust_parity::{Suite, Tolerance};

/// The requirement for the losses of the first 100 steps: a relative error of at most this.
const LOSS_TOLERANCE: f64 = 1e-3;
/// The requirement for the accuracy after each epoch: half a percentage point.
const ACCURACY_TOLERANCE: f64 = 0.005;

/// The default generator belongs to one test at a time.
static TURN: Mutex<()> = Mutex::new(());

fn read(part: &str) -> TensorDataset<2> {
    mnist::read(&folder(), part).unwrap()
}

fn folder() -> PathBuf {
    torch2rust_parity::root().join("data/mnist")
}

fn has_data() -> bool {
    let has_data = folder().join("train-images-idx3-ubyte").exists();
    if !has_data {
        let text = "skipped, because the data is missing; `cargo xtask data` downloads it";
        #[allow(clippy::explicit_write, reason = "`eprintln!` only shows it for tests that fail")]
        writeln!(std::io::stderr(), "{text}").unwrap();
    }
    has_data
}

fn devices() -> Vec<Device> {
    if torch::cuda::is_available() {
        return vec![torch::device("cuda")];
    }
    let mut devices = vec![torch::device("cpu")];
    if torch::mps::is_available() {
        devices.push(torch::device("mps"));
    }
    devices
}

fn optimizer(model: &Net) -> Adam {
    Adam::new(model.parameters(), AdamOpts { lr: 1e-3, ..Default::default() })
}

/// So many losses must be right in `float32`. The suite says why it cannot be all of them: PyTorch's own
/// losses drift apart from about step 70 on, and those of its default for the CPU from step 9 on.
const STEPS_IN_FLOAT32: usize = 50;

/// With the same parameters and batches, the first gradients and the losses are the same: 100 of them in
/// `float64`, and [`STEPS_IN_FLOAT32`] in `float32`.
#[test]
fn the_first_steps_follow_pytorch() {
    if !has_data() {
        return;
    }
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let suite = Suite::load("mnist_cnn");
    let (params, others) = suite.cases[0].outputs.split_at(8);
    let [batches, grads @ .., losses] = others else { panic!("there are no losses") };
    let size = batches.shape[1];
    let batches: Vec<usize> = batches.to_f64().iter().map(|index| *index as usize).collect();
    let batches = List(batches.chunks(size).map(<[usize]>::to_vec).collect());
    let opts = DataLoaderOpts { batch_sampler: Some(Arc::new(batches)), ..Default::default() };
    let loader = DataLoader::new(read("train"), opts);

    let mut runs = vec![(torch::device("cpu"), torch::float64, Tolerance::cpu("float64"))];
    if torch::cuda::is_available() {
        runs.clear();
    }
    for device in devices() {
        let is_cpu = device.is_cpu();
        let tolerance = if is_cpu { Tolerance::cpu } else { Tolerance::gpu };
        runs.push((device, torch::float32, tolerance("float32")));
    }
    for (device, dtype, tolerance) in runs {
        let model = Net::new();
        assert_eq!((grads.len(), model.parameters().len()), (8, 8));
        {
            let _guard = torch::no_grad();
            for (param, expected) in model.parameters().iter().zip(params) {
                param.copy_(&tensor(expected));
            }
        }
        model.to((device, dtype));
        let mut optimizer = optimizer(&model);
        let mut errors = Vec::new();
        for (step, ([images, labels], expected)) in loader.iter().zip(losses.to_f64()).enumerate() {
            let (images, labels) = (images.to((device, dtype)), labels.to(device));
            let loss = example::train_step(&model, &mut optimizer, &images, &labels);
            let loss = loss.item().to_double();
            if step == 0 {
                for ((name, param), expected) in model.named_parameters().iter().zip(grads) {
                    let name = format!("the gradient of {name} on {device}");
                    let expected = tensor(expected).to(dtype);
                    assert_close(&name, &param.grad().unwrap(), &data(&expected), tolerance);
                }
            }
            errors.push((loss - expected).abs() / expected);
        }
        let largest = |errors: &[f64]| errors.iter().copied().fold(0.0, f64::max);
        let steps = if dtype == torch::float64 { 100 } else { STEPS_IN_FLOAT32 };
        println!(
            "{device} {dtype}: the losses differ by {:.1e} in {steps} steps, and by {:.1e} in all",
            largest(&errors[..steps]),
            largest(&errors)
        );
        assert_eq!(errors.len(), 100);
        assert!(largest(&errors[..steps]) <= LOSS_TOLERANCE, "{device} {dtype}: {errors:?}");
    }
}

/// With the same seed, three epochs give the accuracy of PyTorch.
#[test]
#[ignore = "takes minutes; `cargo xtask training` runs it"]
fn three_epochs_reach_the_accuracy_of_pytorch() {
    assert!(has_data(), "`cargo xtask data` downloads the data");
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let suite = Suite::load("mnist_cnn_epochs");
    let expected = suite.cases[0].outputs[0].to_f64();
    let (train_data, test_data) = (read("train"), read("t10k"));
    for device in devices() {
        torch::manual_seed(suite.cases[0].args["seed"].as_u64().unwrap());
        let opts = DataLoaderOpts { batch_size: Some(64), shuffle: true, ..Default::default() };
        let train_loader = DataLoader::new(train_data.clone(), opts);
        let opts = DataLoaderOpts { batch_size: Some(1000), ..Default::default() };
        let test_loader = DataLoader::new(test_data.clone(), opts);
        let model = Net::new();
        model.to(device);
        let mut optimizer = optimizer(&model);
        for (epoch, expected) in expected.chunks(2).enumerate() {
            let start = Instant::now();
            let loss = example::train(&model, &mut optimizer, &train_loader, device);
            let time = start.elapsed().as_secs_f64();
            let accuracy = example::test(&model, &test_loader, device);
            println!(
                "{device}: epoch {} in {time:.1} s: {loss:.4} {accuracy:.4}, PyTorch: {expected:.4?}",
                epoch + 1
            );
            let difference = (accuracy - expected[1]).abs();
            assert!(difference <= ACCURACY_TOLERANCE, "{device}: {accuracy} and {}", expected[1]);
        }
        assert_eq!(expected.len(), 6);
    }
}
