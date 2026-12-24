// SPDX-License-Identifier: BSD-3-Clause

//! Trains the example `mnist_cnn` and the one in C for three epochs on every device of this machine and compares
//! the accuracy with that of PyTorch. PyTorch needs more than a minute for its part, so `verify` leaves this to
//! a job of its own.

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
    Ok(())
}
