// SPDX-License-Identifier: BSD-3-Clause

//! A shared library, which is loaded while the program already runs.

use torch2rust as torch;

/// The derivative of `x^3` at 2.
#[unsafe(no_mangle)]
pub extern "C" fn derivative() -> f64 {
    let x = torch::Tensor::from_slice(&[2f64], [1]).requires_grad_();
    (&x * &x * &x).sum().backward();
    x.grad().map_or(f64::NAN, |grad| grad.item().to_double())
}
