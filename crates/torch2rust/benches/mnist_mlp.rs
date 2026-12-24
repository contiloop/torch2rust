// SPDX-License-Identifier: BSD-3-Clause

//! The training of the example `examples/rust/mnist_mlp` on the CPU, with its own functions.
//! `benches/reference/mnist_mlp.py` does the same with those of its Python twin.

#[path = "../../../examples/rust/mnist_mlp/src/main.rs"]
#[allow(dead_code, reason = "the benchmarks call its functions instead of `main`")]
mod example;
#[path = "../../../benches/harness.rs"]
mod harness;
#[path = "../../../examples/rust/mnist_mlp/src/mnist.rs"]
#[allow(clippy::duplicate_mod, reason = "the example keeps its modules to itself")]
mod mnist;

use example::Net;
use harness::{Benchmark, serve};
use std::path::Path;
use torch::nn::Module;
use torch::optim::{SGD, SGDOpts};
use torch::utils::data::{DataLoader, DataLoaderOpts, TensorDataset};
use torch2rust as torch;

/// So small that thousands of epochs change nothing that matters for the speed.
const LR: f64 = 1e-9;

fn data() -> TensorDataset<2> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/mnist");
    mnist::read(Path::new(folder), "train").expect("`cargo xtask data` has downloaded the data")
}

fn model_and_optimizer() -> (Net, SGD) {
    let model = Net::new(128);
    let optimizer = SGD::new(model.parameters(), SGDOpts { lr: LR, ..Default::default() });
    (model, optimizer)
}

fn step() -> impl FnMut() {
    let (model, mut optimizer) = model_and_optimizer();
    let [images, labels] = data().tensors().each_ref().map(|all| all.narrow(0, 0, 64).clone());
    move || {
        example::train_step(&model, &mut optimizer, &images, &labels);
    }
}

fn epoch(num_workers: usize) -> impl FnMut() {
    let (model, mut optimizer) = model_and_optimizer();
    let (batch_size, shuffle) = (Some(64), true);
    let opts = DataLoaderOpts { batch_size, shuffle, num_workers, ..Default::default() };
    let loader = DataLoader::new(data(), opts);
    move || {
        example::train(&model, &mut optimizer, &loader, torch::device("cpu"));
    }
}

fn main() {
    torch::manual_seed(0);
    serve(&[
        Benchmark::new("step", step),
        Benchmark::new("epoch", || epoch(0)),
        Benchmark::new("epoch_fastest_loader", || epoch(2)),
    ]);
}
