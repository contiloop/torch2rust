// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Dropout.cpp

//! Sets random elements to zero during training.

use crate::{Generator, Tensor, ops};
use torch2rust_c10::{Result, Scalar, ScalarType, torch_check};

/// All variants share the early returns, including returning the original
/// tensor in evaluation mode. Feature masks broadcast over spatial dimensions.
pub fn apply<const FEATURE: bool, const ALPHA: bool, const INPLACE: bool>(
    input: &Tensor,
    p: f64,
    train: bool,
) -> Result<Tensor> {
    torch_check!(
        (0.0..=1.0).contains(&p),
        "dropout probability has to be between 0 and 1, but got {p}"
    );
    if p == 0.0 || !train || input.numel() == 0 {
        return Ok(input.shallow_clone());
    }
    let multiply = if INPLACE { ops::mul_::call } else { ops::mul::call };
    if p == 1.0 {
        let zero = ops::zeros::call(&[], Some(input.dtype()), None, Some(input.device()), None)?;
        return multiply(input, &zero);
    }
    // PyTorch selects fused CUDA dropout only for ordinary out-of-place training.
    if !FEATURE && !ALPHA && !INPLACE && input.device().is_cuda() {
        torch2rust_c10::torch_check_not_implemented!(
            input.dtype().is_floating_type(),
            "fused_dropout not implemented for {}",
            input.dtype()
        );
    }
    let noise = if FEATURE {
        let mut size = input.sizes();
        torch_check!(
            size.len() >= 2,
            "Feature dropout requires at least 2 dimensions in the input"
        );
        size[2..].fill(1);
        ops::empty::call(&size, Some(input.dtype()), None, Some(input.device()), None, None)?
    } else {
        ops::empty_like::call(input, None, None, None, None, None)?
    };
    let noise = ops::bernoulli__float::call(&noise, 1.0 - p, None)?;
    if !ALPHA {
        return multiply(input, &ops::div__scalar::call(&noise, (1.0 - p).into())?);
    }
    // Preserve the original order of rounding for reduced floating types.
    let alpha = 1.7580993408473766;
    let scale = 1.0 / ((alpha * alpha * p + 1.0) * (1.0 - p)).sqrt();
    let shift = ops::add_scalar::call(&noise, Scalar::Long(-1), Scalar::Long(1))?;
    ops::mul__scalar::call(&shift, (alpha * scale).into())?;
    ops::add__scalar::call(&shift, (alpha * scale * p).into(), Scalar::Long(1))?;
    ops::mul__scalar::call(&noise, scale.into())?;
    ops::add_::call(&multiply(input, &noise)?, &shift, Scalar::Long(1))
}

pub fn native_dropout(input: &Tensor, p: f64, train: Option<bool>) -> Result<(Tensor, Tensor)> {
    native_dropout_with(input, p, train, |mask, keep| {
        ops::bernoulli__float::call(mask, keep, None).map(drop)
    })
}

/// The CUDA mask uses the vector width of the input, not the mask's dtype.
pub fn native_dropout_with(
    input: &Tensor,
    p: f64,
    train: Option<bool>,
    draw: impl FnOnce(&Tensor, f64) -> Result<()>,
) -> Result<(Tensor, Tensor)> {
    let boolean = Some(ScalarType::Bool);
    if input.is_cpu() && input.numel() == 0 {
        return Ok((
            input.shallow_clone(),
            ops::empty_like::call(input, None, None, None, None, None)?,
        ));
    }
    if train == Some(false) {
        return Ok((
            ops::clone::call(input, None)?,
            ops::ones_like::call(input, boolean, None, None, None, None)?,
        ));
    }
    if !input.is_cpu() && p == 1.0 {
        return Ok((
            ops::zeros_like::call(input, None, None, None, None, None)?,
            ops::zeros_like::call(input, boolean, None, None, None, None)?,
        ));
    }
    let mask = ops::empty_like::call(input, boolean, None, None, None, None)?;
    draw(&mask, 1. - p)?;
    let scale = if p == 1. { 0. } else { 1. / (1. - p) };
    let output = ops::mul__scalar::call(&ops::mul::call(input, &mask)?, scale.into())?;
    Ok((output, mask))
}

pub fn native_dropout_backward(grad: &Tensor, mask: &Tensor, scale: f64) -> Result<Tensor> {
    torch_check!(
        !grad.device().is_cuda() || mask.dtype() == ScalarType::Bool,
        "Mask should be Bool Scalar Type"
    );
    ops::mul_scalar::call(&ops::mul::call(grad, mask)?, scale.into())
}

/// `_fused_dropout` for GPUs. Here `p` is the probability to keep an element. For 0, the original
/// multiplies the zeros by infinity.
pub fn fused_dropout(
    self_: &Tensor,
    p: f64,
    generator: Option<&Generator>,
) -> Result<(Tensor, Tensor)> {
    fused_dropout_with(self_, p, |mask, keep| {
        ops::bernoulli__float::call(mask, keep, generator).map(drop)
    })
}

pub fn fused_dropout_with(
    self_: &Tensor,
    p: f64,
    draw: impl FnOnce(&Tensor, f64) -> Result<()>,
) -> Result<(Tensor, Tensor)> {
    let mask = ops::empty_like::call(self_, Some(ScalarType::Byte), None, None, None, None)?;
    if self_.numel() == 0 {
        return Ok((ops::clone::call(self_, None)?, mask));
    }
    draw(&mask, p)?;
    let scale = if p == 0.0 { 0.0 } else { 1.0 / p };
    let output = ops::mul__scalar::call(&ops::mul::call(self_, &mask)?, scale.into())?;
    Ok((output, mask))
}
