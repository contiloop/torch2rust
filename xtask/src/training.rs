// SPDX-License-Identifier: BSD-3-Clause

//! Trains the example `mnist_cnn`, the one in C and both in Python for three epochs on every device of this
//! machine and compares the accuracy with that of PyTorch. PyTorch needs more than a minute for its part, so
//! `verify` leaves this to a job of its own.

use crate::python;
use crate::util::run as sh;

pub fn run() -> Result<(), String> {
    // The tests that are ignored are those that take so long.
    for [package, name, which] in [
        ["torch2rust", "mnist_cnn", "--ignored"],
        ["torch2rust-capi", "mnist_mlp", "--include-ignored"],
    ] {
        let test = ["test", "--release", "-p", package, "--test", name];
        sh("cargo", &[&test[..], &["--", which, "--nocapture"]].concat())?;
    }
    python::run(&[])?;
    let status = python::command(false, &["python/tests/examples.py"]).status();
    match status.map_err(|e| format!("cannot start Python: {e}"))? {
        status if status.success() => Ok(()),
        status => Err(format!("the examples in Python failed ({status})")),
    }
}
