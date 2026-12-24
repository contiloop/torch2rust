// SPDX-License-Identifier: BSD-3-Clause

//! Trains the example `mnist_cnn` for three epochs on every device of this machine and compares the
//! accuracy with that of PyTorch. PyTorch needs more than a minute for its part, so `verify` leaves this to
//! a job of its own.

use crate::util::run as sh;

pub fn run() -> Result<(), String> {
    // The tests that are ignored are those that take so long.
    let test = ["test", "--release", "-p", "torch2rust", "--test", "mnist_cnn"];
    sh("cargo", &[&test[..], &["--", "--ignored", "--nocapture"]].concat())
}
