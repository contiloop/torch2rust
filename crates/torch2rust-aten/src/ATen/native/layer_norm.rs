// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/layer_norm.cpp (missing: rms_norm)
//   partial aten/src/ATen/native/layer_norm.h (missing: _check_rms_norm_inputs_symint, rms_norm)

//! Normalization over the last dimensions. Its kernels are those of [`super::group_norm`], for one group
//! of `N` channels.

use super::group_norm::{
    Groups, NormBackwardInputs, NormGrads, NormInputs, check_mixed_data_type, check_type,
    compute_grads, contiguous, empty, empty_like, normalize, normalize_rows, optional_contiguous,
    scale_and_shift,
};
use crate::{Tensor, ops};
use torch2rust_c10::{DimVector, MemoryFormat, Result, ScalarType, torch_check};

/// Returns how many rows the input has, and the length of each.
fn check_layer_norm_inputs(
    input: &Tensor,
    normalized_shape: &[i64],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
) -> Result<(i64, i64)> {
    torch_check!(
        !normalized_shape.is_empty(),
        "Expected normalized_shape to be at least 1-dimensional, i.e., containing at least one \
         element, but got normalized_shape = {normalized_shape:?}"
    );
    for (name, parameter) in [("weight", weight), ("bias", bias)] {
        let Some(parameter) = parameter else { continue };
        torch_check!(
            *parameter.sizes() == *normalized_shape,
            "Expected {name} to be of same shape as normalized_shape, but got {name} of shape {:?} and \
             normalized_shape = {normalized_shape:?}",
            parameter.sizes()
        );
    }
    let shape = input.sizes();
    if !shape.ends_with(normalized_shape) {
        let expected: String = normalized_shape.iter().map(|size| format!(", {size}")).collect();
        torch_check!(
            false,
            "Given normalized_shape={normalized_shape:?}, expected input with shape [*{expected}], but \
             got input of size{shape:?}"
        );
    }
    let axis = shape.len() - normalized_shape.len();
    Ok((shape[..axis].iter().product(), shape[axis..].iter().product()))
}

fn groups((m, n): (i64, i64)) -> Groups {
    Groups { n: m, c: n, hxw: 1, group: 1 }
}

/// The shape of the mean and the deviation: that of the input, with ones for what is normalized.
fn stat_shape(input: &Tensor, normalized_shape: &[i64]) -> DimVector {
    let mut shape = input.sizes();
    let axis = shape.len() - normalized_shape.len();
    shape[axis..].fill(1);
    shape
}

pub fn layer_norm(
    input: &Tensor,
    normalized_shape: &[i64],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
    _cudnn_enable: bool,
) -> Result<Tensor> {
    Ok(ops::native_layer_norm::call(input, normalized_shape, weight, bias, eps)?.0)
}

/// `native_layer_norm` with the kernel of a backend, which gets the output, the mean and the inverse
/// deviation as well.
pub fn native_layer_norm(
    input: &Tensor,
    normalized_shape: &[i64],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
    kernel: impl FnOnce(&NormInputs, &Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<(Tensor, Tensor, Tensor)> {
    let sizes = check_layer_norm_inputs(input, normalized_shape, weight, bias)?;
    let dtype = if input.device().is_cuda() {
        // CUDA dispatches only when at least one row exists.
        if sizes.0 > 0 {
            check_type(weight, input.dtype())?;
            check_type(bias, input.dtype())?;
        }
        super::normalization::statistics_type(input)
    } else {
        let mixed = check_mixed_data_type(input, [weight, bias])?;
        let dtype = if mixed { ScalarType::Float } else { input.dtype() };
        check_type(weight, dtype)?;
        check_type(bias, dtype)?;
        dtype
    };
    let x = contiguous(input)?;
    let (weight, bias) = (optional_contiguous(weight)?, optional_contiguous(bias)?);
    let (weight, bias) = (weight.as_ref(), bias.as_ref());
    let out = empty_like(&x, MemoryFormat::Contiguous)?;
    let shape = stat_shape(input, normalized_shape);
    let (mean, rstd) = (empty(&shape, dtype, input)?, empty(&shape, dtype, input)?);
    let inputs = NormInputs { input: &x, weight, bias, groups: groups(sizes), eps };
    normalize(&inputs, &out, &mean, &rstd, kernel)?;
    Ok((out, mean, rstd))
}

/// `native_layer_norm_backward` with the kernel of a backend.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn native_layer_norm_backward(
    grad_out: &Tensor,
    input: &Tensor,
    normalized_shape: &[i64],
    mean: &Tensor,
    rstd: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    grad_input_mask: [bool; 3],
    kernel: impl FnOnce(&NormBackwardInputs, &NormGrads) -> Result<()>,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let sizes = check_layer_norm_inputs(input, normalized_shape, weight, bias)?;
    torch_check!(
        grad_out.numel() == input.numel()
            && [mean, rstd].iter().all(|statistic| statistic.numel() == sizes.0),
        "the gradient and the statistics do not fit an input of the size {:?}",
        input.sizes()
    );
    let like = |tensor: Option<&Tensor>, is_needed: bool| {
        let tensor = tensor.filter(|_| is_needed);
        tensor.map(|tensor| empty_like(tensor, MemoryFormat::Contiguous)).transpose()
    };
    let [needs_input, needs_weight, needs_bias] = grad_input_mask;
    let grads = NormGrads {
        input: like(Some(input), needs_input)?,
        weight: like(weight, needs_weight)?,
        bias: like(bias, needs_bias)?,
    };
    // CUDA skips dispatch when the normalized dimension is empty.
    if !grads.is_empty() && !(input.device().is_cuda() && sizes.1 == 0) {
        let stats = super::normalization::statistics_type(input);
        compute_grads([grad_out, input, mean, rstd], weight, groups(sizes), stats, &grads, kernel)?;
    }
    Ok(grads.into_tuple())
}

/// `native_layer_norm` for a backend that has no kernel for it.
pub fn math_native_layer_norm(
    input: &Tensor,
    normalized_shape: &[i64],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (m, n) = check_layer_norm_inputs(input, normalized_shape, weight, bias)?;
    let (out, mean, rstd) = normalize_rows(&ops::reshape::call(input, &[m, n])?, eps)?;
    let out = scale_and_shift(ops::view::call(&out, &input.sizes())?, weight, bias)?;
    let shape = stat_shape(input, normalized_shape);
    let statistic = |x: &Tensor| ops::view::call(x, &shape);
    Ok((out, statistic(&mean)?, statistic(&rstd)?))
}
