// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Dropout.cpp (missing: feature_dropout, alpha_dropout, feature_alpha_dropout, native_dropout)

//! Sets random elements to zero during training.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, Scalar, torch_check};

/// The factors for the elements: 0 with the probability `p`, and otherwise what keeps the expected
/// value. `None` when nothing changes.
fn factors(input: &Tensor, p: f64, train: bool) -> Result<Option<Tensor>> {
    torch_check!(
        (0.0..=1.0).contains(&p),
        "dropout probability has to be between 0 and 1, but got {p}"
    );
    if p == 0.0 || !train || input.numel() == 0 {
        return Ok(None);
    }
    if p == 1.0 {
        let (dtype, device) = (Some(input.dtype()), Some(input.device()));
        return ops::zeros::call(&[], dtype, None, device, None).map(Some);
    }
    let noise = ops::empty_like::call(input, None, None, None, None, None)?;
    let noise = ops::bernoulli__float::call(&noise, 1.0 - p, None)?;
    ops::div__scalar::call(&noise, Scalar::Double(1.0 - p)).map(Some)
}

pub fn dropout(input: &Tensor, p: f64, train: bool) -> Result<Tensor> {
    if input.device().is_cuda() && train && p > 0.0 && p < 1.0 && input.numel() > 0 {
        torch2rust_c10::torch_check_not_implemented!(
            input.dtype().is_floating_type(),
            "fused_dropout not implemented for {}", input.dtype()
        );
    }
    match factors(input, p, train)? {
        Some(factors) => ops::mul::call(input, &factors),
        None => Ok(input.shallow_clone()),
    }
}

pub fn dropout_(self_: &Tensor, p: f64, train: bool) -> Result<Tensor> {
    match factors(self_, p, train)? {
        Some(factors) => ops::mul_::call(self_, &factors),
        None => Ok(self_.shallow_clone()),
    }
}
