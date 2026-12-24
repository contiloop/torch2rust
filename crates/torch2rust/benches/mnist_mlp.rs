// SPDX-License-Identifier: BSD-3-Clause

//! The training of the example `examples/rust/mnist_mlp`, with its own functions.
//! `benches/reference/mnist_mlp.py` does the same with those of its Python twin. Names with `gpu_` train
//! on `mps` and wait for it at the end of a call.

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
use torch::{Device, Tensor};
use torch2rust as torch;

/// So small that thousands of epochs change nothing that matters for the speed.
const LR: f64 = 1e-9;

fn data() -> TensorDataset<2> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/mnist");
    mnist::read(Path::new(folder), "train").expect("`cargo xtask data` has downloaded the data")
}

fn model_and_optimizer(device: Device) -> (Net, SGD) {
    let model = Net::new(128);
    model.to(device);
    let optimizer = SGD::new(model.parameters(), SGDOpts { lr: LR, ..Default::default() });
    (model, optimizer)
}

fn step(device: Device, count: usize) -> impl FnMut() {
    let (model, mut optimizer) = model_and_optimizer(device);
    let batch = |all: &Tensor| all.narrow(0, 0, 64).clone().to(device);
    let [images, labels] = data().tensors().each_ref().map(batch);
    move || {
        for _ in 0..count {
            example::train_step(&model, &mut optimizer, &images, &labels);
        }
        if !device.is_cpu() {
            torch::mps::synchronize();
        }
    }
}

fn epoch(device: Device, num_workers: usize) -> impl FnMut() {
    let (model, mut optimizer) = model_and_optimizer(device);
    let (batch_size, shuffle) = (Some(64), true);
    let opts = DataLoaderOpts { batch_size, shuffle, num_workers, ..Default::default() };
    let loader = DataLoader::new(data(), opts);
    move || {
        example::train(&model, &mut optimizer, &loader, device);
    }
}

fn benchmarks(prefix: &str, device: Device) -> [Benchmark; 3] {
    [
        Benchmark::new(format!("{prefix}step"), move || step(device, 1)),
        Benchmark::new(format!("{prefix}epoch"), move || epoch(device, 0)),
        Benchmark::new(format!("{prefix}epoch_fastest_loader"), move || epoch(device, 2)),
    ]
}

fn main() {
    torch::manual_seed(0);
    let mut all = Vec::from(benchmarks("", torch::device("cpu")));
    if torch::mps::is_available() {
        let gpu = torch::device("mps");
        all.extend(benchmarks("gpu_", gpu));
        all.push(Benchmark::new("gpu_step_x16", move || step(gpu, 16)));
    }
    serve(&all);
}
