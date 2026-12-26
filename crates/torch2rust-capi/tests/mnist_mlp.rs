// SPDX-License-Identifier: BSD-3-Clause

//! The example `examples/c/mnist_mlp.c` next to its Python twin with PyTorch, on the real data. See
//! `tests/parity/suites/mnist_mlp.py`.

mod support;

use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use support::program::{check_with, compile};
use support::{CRATE, Folder, run};
use torch2rust::safetensors::{load_file, save_file};
use torch2rust::{Dict, IValue};
use torch2rust_parity::tensors::{assert_close, tensor};
use torch2rust_parity::{Case, Suite, Tolerance};

/// The requirement for the losses of the first 100 steps: a relative error of at most this.
const LOSS_TOLERANCE: f64 = 1e-3;
/// The requirement for the accuracy after each epoch: half a percentage point.
const ACCURACY_TOLERANCE: f64 = 0.5;

/// The parameters in the order in which the suite has them.
const NAMES: [&str; 4] = ["hidden.weight", "hidden.bias", "output.weight", "output.bias"];

fn data() -> Option<String> {
    let folder = torch2rust_parity::root().join("data/mnist").display().to_string();
    if PathBuf::from(&folder).join("train-images-idx3-ubyte").exists() {
        return Some(folder);
    }
    let text = "skipped, because the data is missing; `cargo xtask data` downloads it";
    #[allow(clippy::explicit_write, reason = "`eprintln!` only shows it for tests that fail")]
    writeln!(std::io::stderr(), "{text}").unwrap();
    None
}

/// The CPU, and the GPU if this machine has one. PyTorch computes on the CPU for both.
fn devices() -> Vec<(&'static str, Tolerance)> {
    if torch2rust::cuda::is_available() {
        return vec![("cuda", Tolerance::gpu("float32"))];
    }
    let mut devices = vec![("cpu", Tolerance::cpu("float32"))];
    if torch2rust::mps::is_available() {
        devices.push(("mps", Tolerance::gpu("float32")));
    }
    devices
}

fn case<'a>(suite: &'a Suite, name: &str) -> &'a Case {
    suite.cases.iter().find(|case| case.name == name).unwrap()
}

/// With the same parameters and batches, the first gradients and 100 losses are the same.
#[test]
fn the_first_steps_follow_pytorch() {
    let Some(data) = data() else { return };
    let suite = Suite::load("mnist_mlp");
    let (params, others) = case(&suite, "steps").outputs.split_at(4);
    let [batches, grads @ .., losses] = others else { panic!("there are no losses") };

    let folder = Folder::new("mnist");
    let path = |name: &str| folder.path(name).to_str().unwrap().to_owned();
    let (weights_path, batches_path) = (path("weights.safetensors"), path("batches.safetensors"));
    let weights = NAMES.iter().zip(params).map(|(name, data)| (*name, IValue::from(tensor(data))));
    save_file(&weights.collect::<Dict>(), &weights_path);
    save_file(&Dict::from([("batches", tensor(batches))]), &batches_path);

    for (device, tolerance) in devices() {
        let arguments = [device, &data, &weights_path, &batches_path, "FOLDER/results.safetensors"];
        check_with("mnist_steps", &arguments, |folder| {
            let results = load_file(folder.path("results.safetensors"));
            for (name, expected) in NAMES.iter().zip(grads) {
                let what = format!("the gradient of {name} on {device}");
                assert_close(&what, results[*name].to_tensor(), expected, tolerance);
            }
            let losses = losses.to_f64();
            let actual = results["losses"].to_tensor().to_vec::<f32>();
            assert_eq!((actual.len(), losses.len()), (100, 100));
            let error = |(a, e): (&f32, &f64)| (f64::from(*a) - e).abs() / e;
            let largest = actual.iter().zip(&losses).map(error).fold(0.0, f64::max);
            println!("{device}: the losses differ by {largest:.1e} at most");
            assert!(largest <= LOSS_TOLERANCE, "{device}: the losses differ by {largest}");
        });
    }
}

/// Runs the example as a user does, and returns the loss and the accuracy that it prints for each epoch.
fn run_example(program: &PathBuf, arguments: &[&str]) -> Vec<(f64, f64)> {
    let output = run(Command::new(program).args(arguments));
    let text = String::from_utf8(output.stdout).unwrap();
    println!("{}\n{text}", arguments.join(" "));
    let number = |text: &str| text.trim().parse::<f64>().unwrap();
    let epoch = |(i, line): (usize, &str)| {
        let rest = line.strip_prefix(&format!("epoch {}: loss ", i + 1)).unwrap();
        let (loss, accuracy) = rest.split_once(", accuracy ").unwrap();
        (number(loss), number(accuracy.strip_suffix(" %").unwrap()))
    };
    text.lines().enumerate().map(epoch).collect()
}

/// With the same seed, and so the same weights, three epochs give the accuracy of PyTorch.
#[test]
#[ignore = "`cargo xtask training` runs it"]
fn three_epochs_reach_the_accuracy_of_pytorch() {
    let data = data().expect("the data is there");
    let suite = Suite::load("mnist_mlp");
    let expected = case(&suite, "epochs").outputs[0].to_f64();
    let folder = Folder::new("mnist-epochs");
    let program = folder.path("mnist_mlp");
    let source = PathBuf::from(CRATE).join("../../examples/c/mnist_mlp.c");
    compile("cc", &["-std=c11", "-O2"], &source, &program);
    let weights = folder.path("mnist.safetensors");
    let weights = weights.to_str().unwrap();
    for (device, _) in devices() {
        let epochs =
            run_example(&program, &["--device", device, "--data", &data, "--save", weights]);
        assert_eq!(epochs.len(), 3);
        for ((_, accuracy), expected) in epochs.iter().zip(expected.chunks(2)) {
            let expected = 100.0 * expected[1];
            println!("{device}: {accuracy:.2} %, PyTorch: {expected:.2} %");
            let difference = (accuracy - expected).abs();
            assert!(difference <= ACCURACY_TOLERANCE, "{device}: {accuracy} and {expected}");
        }
        // The training goes on with the file.
        let more = ["--epochs", "1", "--seed", "1", "--device", device, "--data", &data];
        let more = run_example(&program, &[&more[..], &["--load", weights]].concat());
        assert!(more[0].0 < epochs[2].0, "{more:?} after {epochs:?}");
    }
}

/// The command line and files can be wrong. Then the example says what is wrong and ends.
#[test]
fn the_example_explains_mistakes() {
    let folder = Folder::new("mnist-mistakes");
    let program = folder.path("mnist_mlp");
    let source = PathBuf::from(CRATE).join("../../examples/c/mnist_mlp.c");
    compile("cc", &["-std=c11"], &source, &program);
    for (arguments, code, text) in [
        (&["--help"][..], 0, ""),
        (&["--epochs", "many"], 2, "--epochs many: this is no number"),
        (&["--epochs"], 2, "the value is missing"),
        (&["--color", "red"], 2, "there is no such option"),
        (&["--device", "gpu"], 2, "Expected one of cpu"),
        (&["--data", "/no/such/folder"], 1, "run `cargo xtask data`"),
    ] {
        let output = Command::new(&program).args(arguments).output().unwrap();
        let printed = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(code), "{arguments:?}: {printed}");
        assert!(printed.contains(text), "{arguments:?}: {printed}");
    }
}
