// SPDX-License-Identifier: BSD-3-Clause

//! The training of the example `examples/rust/char_gpt`, with its own functions.
//! `benches/reference/char_gpt.py` does the same with those of its Python twin.

#[path = "../../../examples/rust/char_gpt/src/main.rs"]
#[allow(dead_code, reason = "the benchmarks call its functions instead of `main`")]
mod example;
#[path = "../../../benches/harness.rs"]
mod harness;
#[path = "../../../examples/rust/char_gpt/src/text.rs"]
#[allow(clippy::duplicate_mod, reason = "the example keeps its modules to itself")]
#[allow(dead_code, reason = "nothing is written here")]
mod text;

use example::{Gpt, GptOpts};
use harness::{Benchmark, serve};
use std::path::Path;
use text::Text;
use torch::nn::Module;
use torch::optim::{AdamW, AdamWOpts};
use torch::{Device, Tensor};
use torch2rust as torch;

/// So small that thousands of steps change nothing that matters for the speed.
const LR: f64 = 1e-9;
/// A step on the GPU is short next to the wait for it.
const GPU_STEPS: usize = 8;

fn model_and_batch(device: Device) -> (Gpt, Tensor, Tensor) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/tinyshakespeare.txt");
    let text = Text::read(Path::new(path)).expect("`cargo xtask data` has downloaded the text");
    let starts = torch::arange(example::BATCH_SIZE) * 1000;
    let model = Gpt::new(text.chars.len() as i64, GptOpts::default());
    model.to(device);
    let (chars, targets) = example::windows(&text.train, &starts);
    (model, chars.to(device), targets.to(device))
}

/// Runs the function `count` times, and waits for the GPU if it computes.
fn repeat(device: Device, count: usize, mut call: impl FnMut()) -> impl FnMut() {
    move || {
        (0..count).for_each(|_| call());
        if !device.is_cpu() {
            torch::mps::synchronize();
        }
    }
}

fn forward(device: Device, count: usize) -> impl FnMut() {
    let (model, chars, targets) = model_and_batch(device);
    repeat(device, count, move || {
        let _guard = torch::no_grad();
        example::loss_of(&model, &chars, &targets);
    })
}

fn step(device: Device, count: usize) -> impl FnMut() {
    let (model, chars, targets) = model_and_batch(device);
    let mut optimizer = AdamW::new(model.parameters(), AdamWOpts { lr: LR, ..Default::default() });
    repeat(device, count, move || {
        example::train_step(&model, &mut optimizer, &chars, &targets);
    })
}

fn main() {
    torch::manual_seed(0);
    let (cpu, mps) = (torch::device("cpu"), torch::device("mps"));
    let mut all = vec![
        Benchmark::new("forward", move || forward(cpu, 1)),
        Benchmark::new("step", move || step(cpu, 1)),
    ];
    if torch::mps::is_available() {
        let name = |what: &str| format!("mps_{what}_x{GPU_STEPS}");
        all.push(Benchmark::new(name("forward"), move || forward(mps, GPU_STEPS)));
        all.push(Benchmark::new(name("step"), move || step(mps, GPU_STEPS)));
    }
    serve(&all);
}
