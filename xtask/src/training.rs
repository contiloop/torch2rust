// SPDX-License-Identifier: BSD-3-Clause

//! Trains the example `mnist_cnn`, the one in C and both in Python for three epochs on every device of this
//! machine and compares the accuracy with that of PyTorch. PyTorch needs more than a minute for its part, so
//! `verify` leaves this to a job of its own.

use crate::python;
use crate::util::run as sh;

const PARTS: &[&str] = &["rust", "c", "python"];

pub fn run(args: &[&str]) -> Result<(), String> {
    let parts = match args {
        [] => PARTS,
        [name] if PARTS.contains(name) => args,
        _ => return Err("expected training [rust|c|python]".to_owned()),
    };
    for part in parts {
        match *part {
            "rust" => example("torch2rust", "mnist_cnn", "--ignored")?,
            "c" => example("torch2rust-capi", "mnist_mlp", "--include-ignored")?,
            "python" => python_examples()?,
            _ => unreachable!(),
        }
    }
    Ok(())
}

fn example(package: &str, name: &str, which: &str) -> Result<(), String> {
    sh("cargo", &["test", "--release", "-p", package, "--test", name, "--", which, "--nocapture"])
}

fn python_examples() -> Result<(), String> {
    python::run(&[])?;
    let status = python::command(false, &["python/tests/examples.py"]).status();
    match status.map_err(|e| format!("cannot start Python: {e}"))? {
        status if status.success() => Ok(()),
        status => Err(format!("the examples in Python failed ({status})")),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn invalid_training_selection_does_not_launch_the_whole_suite() {
        assert!(super::run(&["unknown"]).is_err());
        assert!(super::run(&["c", "rust"]).is_err());
    }
}
