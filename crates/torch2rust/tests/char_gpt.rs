// SPDX-License-Identifier: BSD-3-Clause

//! The example `examples/rust/char_gpt` next to its Python twin with PyTorch, on the real text. See
//! `tests/parity/suites/char_gpt.py`.

#[path = "../../../examples/rust/char_gpt/src/main.rs"]
#[allow(dead_code, reason = "the tests have a loop of their own instead of `main`")]
mod example;
#[path = "../../../examples/rust/char_gpt/src/text.rs"]
#[allow(clippy::duplicate_mod, reason = "the example keeps its modules to itself")]
mod text;

use example::{Gpt, GptOpts};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use text::Text;
use torch::Device;
use torch::nn::Module;
use torch::optim::{AdamW, AdamWOpts};
use torch2rust as torch;
use torch2rust_parity::tensors::{assert_close, tensor};
use torch2rust_parity::{Case, Suite, Tolerance};

/// The requirement for the losses of the first 100 steps: a relative error of at most this.
const LOSS_TOLERANCE: f64 = 1e-3;

/// The suite and the text, or `None` without the data. The tests take turns, because they set the
/// default seed.
fn suite() -> Option<(Suite, Text, MutexGuard<'static, ()>)> {
    static TURN: Mutex<()> = Mutex::new(());
    let path: PathBuf = torch2rust_parity::root().join("data/tinyshakespeare.txt");
    if !path.exists() {
        let text = "skipped, because the data is missing; `cargo xtask data` downloads it";
        #[allow(clippy::explicit_write, reason = "`eprintln!` only shows it for tests that fail")]
        writeln!(std::io::stderr(), "{text}").unwrap();
        return None;
    }
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    Some((Suite::load("char_gpt"), Text::read(&path).unwrap(), turn))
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

fn make(text: &Text) -> Gpt {
    Gpt::new(text.chars.len() as i64, GptOpts::default())
}

fn optimizer(model: &Gpt) -> AdamW {
    AdamW::new(model.parameters(), AdamWOpts { lr: 3e-4, ..Default::default() })
}

#[test]
fn the_text_has_the_same_numbers() {
    let Some((suite, text, _turn)) = suite() else { return };
    let case = case(&suite, "text");
    assert_eq!(text.chars.iter().collect::<String>(), case.args["chars"].as_str().unwrap());
    let parts =
        [text.train.narrow(0, 0, 1000), text.test.narrow(0, text.test.size(0) - 1000, 1000)];
    for (part, expected) in parts.iter().zip(&case.outputs) {
        assert_close("the text", part, expected, Tolerance::EXACT);
    }
    let sizes = [text.train.size(0) as f64, text.test.size(0) as f64];
    assert_eq!(case.outputs[2].to_f64(), sizes);
}

/// With the same parameters and batches, the first gradients and 100 losses are the same.
#[test]
fn the_first_steps_follow_pytorch() {
    let Some((suite, text, _turn)) = suite() else { return };
    let case = case(&suite, "steps");
    let names: Vec<&str> =
        case.args["names"].as_array().unwrap().iter().map(|name| name.as_str().unwrap()).collect();
    let (params, others) = case.outputs.split_at(names.len());
    let [starts, grads @ .., losses] = others else { panic!("there are no losses") };
    let (starts, losses) = (tensor(starts), losses.to_f64());
    assert_eq!((starts.size(0), losses.len(), grads.len()), (100, 100, names.len()));

    for (device, tolerance) in devices() {
        let model = make(&text);
        {
            let _guard = torch::no_grad();
            for ((name, param), (expected_name, expected)) in
                model.named_parameters().iter().zip(names.iter().zip(params))
            {
                assert_eq!(name, expected_name);
                param.copy_(&tensor(expected));
            }
        }
        model.to(device);
        let mut optimizer = optimizer(&model);
        let mut largest = 0f64;
        for (step, expected) in losses.iter().enumerate() {
            let (chars, targets) = example::windows(&text.train, &starts.select(0, step as i64));
            let (chars, targets) = (chars.to(device), targets.to(device));
            let loss = example::train_step(&model, &mut optimizer, &chars, &targets);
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
        assert!(largest <= LOSS_TOLERANCE, "{device}: the losses differ by {largest}");
    }
}

/// With the same seed, the program has the same losses and writes the same text as with PyTorch.
#[test]
fn the_program_writes_what_pytorch_writes() {
    let Some((suite, text, _turn)) = suite() else { return };
    let case = case(&suite, "program");
    let number = |name: &str| case.args[name].as_u64().unwrap();
    let expected = case.outputs[0].to_f64();
    for (device, _) in devices() {
        torch::manual_seed(number("seed"));
        let model = make(&text);
        model.to(device);
        let steps = number("steps") as usize;
        let loss = example::train(&model, &mut optimizer(&model), &text.train, steps, device);
        let held_out = text.test.narrow(0, 0, number("held_out") as i64);
        let losses = [loss, example::test(&model, &held_out, device)];
        for (loss, expected) in losses.iter().zip(&expected) {
            let difference = (loss - expected).abs() / expected;
            assert!(difference <= LOSS_TOLERANCE, "{device}: {loss} and {expected}");
        }
        let start = torch::zeros([1]).to(torch::int64);
        let length = number("length") as usize;
        let written = text.decode(&example::generate(&model, &start, length, device));
        println!("{device}: {losses:?} {written:?}");
        // On other systems, the compiler of PyTorch rounds some first weights differently.
        if cfg!(target_vendor = "apple") {
            assert_eq!(written, case.args["text"].as_str().unwrap(), "{device}");
        }
    }
}
