// SPDX-License-Identifier: BSD-3-Clause

//! A whole training of the MNIST network next to PyTorch. See
//! `tests/parity/suites/optim_training.py`.

#[path = "../../torch2rust-nn/tests/support/mod.rs"]
mod support;

use support::{devices, text, tolerance, turn};
use torch2rust_aten::{Tensor, manual_seed};
use torch2rust_c10::Device;
use torch2rust_nn::{CrossEntropyLoss, Flatten, Forward, Linear, Module, ReLU, Sequential};
use torch2rust_optim::{AdamOpts, AdamWOpts, Algorithm, Optimizer, SGDOpts};
use torch2rust_parity::tensors::{assert_close, tensor};
use torch2rust_parity::{Case, Suite};

fn train<A: Algorithm>(case: &Case, data: &Case, device: Device) {
    let mut opts = A::default().to_dict();
    for (name, value) in case.args["options"].as_object().unwrap() {
        opts.insert(name.as_str(), value.as_f64().unwrap());
    }
    let images = tensor(&data.outputs[0]).to(device);
    let labels = tensor(&data.outputs[1]).to(device);

    manual_seed(0).unwrap();
    let model =
        Sequential::new((Flatten::new(), Linear::new(784, 128), ReLU::new(), Linear::new(128, 10)));
    model.to(device);
    let mut optimizer = Optimizer::new(model.parameters(), A::from_dict(&opts).unwrap());
    let criterion = CrossEntropyLoss::new();
    let (losses, grads) = case.outputs.split_last().unwrap();
    let mut actual: Vec<Tensor> = Vec::new();
    for step in 0..losses.shape[0] as i64 {
        optimizer.zero_grad();
        let batch = step % images.size(0);
        let output = model.forward(&images.select(0, batch));
        let loss = criterion.forward((&output, &labels.select(0, batch)));
        loss.backward();
        if step == 0 {
            for ((name, param), expected) in model.named_parameters().iter().zip(grads) {
                let name = format!("gradient of {name} in {} on {device}", case.name);
                let tolerance = tolerance(device, &expected.dtype);
                assert_close(&name, &param.grad().unwrap(), expected, tolerance);
            }
        }
        optimizer.step();
        actual.push(loss.detach());
    }
    let mut largest = 0f64;
    for (loss, expected) in actual.iter().zip(losses.to_f64()) {
        let loss = f64::from(loss.to_vec::<f32>()[0]);
        largest = largest.max((loss - expected).abs() / expected);
    }
    println!("{} on {device}: the losses differ by {largest:.1e} at most", case.name);
    // The requirement for trainings: a relative error of 1e-3 over 100 steps.
    assert!(largest <= 1e-3, "{} on {device}: the losses differ by {largest}", case.name);
}

#[test]
fn a_training_follows_that_of_pytorch() {
    let _turn = turn();
    let suite = Suite::load("optim_training");
    let (data, trainings) = suite.cases.split_first().unwrap();
    for device in devices() {
        for case in trainings {
            match text(&case.args, "name") {
                "SGD" => train::<SGDOpts>(case, data, device),
                "Adam" => train::<AdamOpts>(case, data, device),
                "AdamW" => train::<AdamWOpts>(case, data, device),
                other => panic!("no optimizer {other}"),
            }
        }
        assert_ne!(trainings.len(), 0);
    }
}
