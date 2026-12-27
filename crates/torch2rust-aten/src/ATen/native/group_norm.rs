// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/group_norm.cpp
//   merged  aten/src/ATen/native/group_norm.h
//   merged  aten/src/ATen/native/cpu/mixed_data_type.h

//! Normalization of groups of channels, and what its kernels share with those of layer norm.

use crate::{Tensor, ops};
use torch2rust_c10::{
    DimVector, MemoryFormat, Result, Scalar, ScalarType, torch_check, torch_check_not_implemented,
};

/// The elements that are normalized together.
///
/// The input has the shape `(n, c, hxw)` and is contiguous. Each of its `n * group` rows of
/// `c / group * hxw` neighbouring elements gets the mean 0 and the variance 1. The weight and the bias
/// have an element for each of the `c` channels. Layer norm is the case with one group and `hxw = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Groups {
    pub n: i64,
    pub c: i64,
    pub hxw: i64,
    pub group: i64,
}

impl Groups {
    pub fn rows(&self) -> i64 {
        self.n * self.group
    }

    /// The channels of a row.
    pub fn row_channels(&self) -> i64 {
        self.c / self.group
    }

    pub fn row_len(&self) -> i64 {
        self.row_channels() * self.hxw
    }

    fn numel(&self) -> i64 {
        self.n * self.c * self.hxw
    }
}

/// What the kernels of `native_layer_norm` and `native_group_norm` get. All tensors are contiguous and
/// have the same floating point type and at least one element. They write the output, the mean of each
/// row, and the inverse of its standard deviation, `1 / sqrt(variance + eps)`.
#[derive(Debug, Clone, Copy)]
pub struct NormInputs<'a> {
    pub input: &'a Tensor,
    pub weight: Option<&'a Tensor>,
    pub bias: Option<&'a Tensor>,
    pub groups: Groups,
    pub eps: f64,
}

/// What the kernels of the backward operators get, as [`NormInputs`].
#[derive(Debug, Clone, Copy)]
pub struct NormBackwardInputs<'a> {
    pub grad_out: &'a Tensor,
    pub input: &'a Tensor,
    pub mean: &'a Tensor,
    pub rstd: &'a Tensor,
    pub weight: Option<&'a Tensor>,
    pub groups: Groups,
}

/// The gradients that the kernels of the backward operators write. At least one is there.
#[derive(Debug, Clone, Default)]
pub struct NormGrads {
    pub input: Option<Tensor>,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
}

impl NormGrads {
    pub(crate) fn is_empty(&self) -> bool {
        self.input.is_none() && self.weight.is_none() && self.bias.is_none()
    }

    pub(crate) fn into_tuple(self) -> (Option<Tensor>, Option<Tensor>, Option<Tensor>) {
        (self.input, self.weight, self.bias)
    }
}

/// Whether the parameters have another type than the input, which is only allowed for `float32` with an
/// input in half precision. The mean and the deviation then have the type of the parameters.
pub(crate) fn check_mixed_data_type<const N: usize>(
    input: &Tensor,
    parameters: [Option<&Tensor>; N],
) -> Result<bool> {
    let first = parameters.into_iter().flatten().next();
    if first.is_none_or(|first| first.dtype() == input.dtype()) {
        return Ok(false);
    }
    for parameter in parameters.into_iter().flatten() {
        torch_check!(
            parameter.dtype() == ScalarType::Float,
            "mixed dtype (CPU): expect parameter to have scalar type of Float"
        );
    }
    torch_check!(
        matches!(input.dtype(), ScalarType::Half | ScalarType::BFloat16),
        "mixed dtype (CPU): all inputs must share same datatype."
    );
    Ok(true)
}

/// The kernels read all tensors as elements of one type.
pub(crate) fn check_type(tensor: Option<&Tensor>, dtype: ScalarType) -> Result<()> {
    let Some(tensor) = tensor else { return Ok(()) };
    torch_check!(
        tensor.dtype() == dtype,
        "expected scalar type {dtype} but found {}",
        tensor.dtype()
    );
    Ok(())
}

pub(crate) fn contiguous(tensor: &Tensor) -> Result<Tensor> {
    ops::contiguous::call(tensor, MemoryFormat::Contiguous)
}

pub(crate) fn optional_contiguous(tensor: Option<&Tensor>) -> Result<Option<Tensor>> {
    tensor.map(contiguous).transpose()
}

pub(crate) fn empty_like(tensor: &Tensor, format: MemoryFormat) -> Result<Tensor> {
    ops::empty_like::call(tensor, None, None, None, None, Some(format))
}

/// A new tensor with the device of `like`.
pub(crate) fn empty(size: &[i64], dtype: ScalarType, like: &Tensor) -> Result<Tensor> {
    ops::empty::call(size, Some(dtype), None, Some(like.device()), None, None)
}

fn check_group_norm_inputs(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    c: i64,
    num_groups: i64,
) -> Result<()> {
    torch_check!(num_groups > 0, "Expected num groups to be greater than 0, got {num_groups}");
    torch_check!(
        c % num_groups == 0,
        "Expected number of channels in input to be divisible by num_groups, but got input of shape \
         {:?} and num_groups={num_groups}",
        input.sizes()
    );
    for (name, parameter) in [("weight", weight), ("bias", bias)] {
        let Some(parameter) = parameter else { continue };
        torch_check!(
            parameter.dim() == 1 && parameter.numel() == c,
            "Expected {name} to be a vector of size equal to the number of channels in input, but got \
             {name} of shape {:?} and input of shape {:?}",
            parameter.sizes(),
            input.sizes()
        );
    }
    Ok(())
}

pub fn group_norm(
    input: &Tensor,
    num_groups: i64,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
    _cudnn_enabled: bool,
) -> Result<Tensor> {
    let (n, c) = (input.try_size(0)?, input.try_size(1)?);
    check_group_norm_inputs(input, weight, bias, c, num_groups)?;
    let hxw = input.sizes()[2..].iter().product();
    let input = ops::contiguous::call(input, memory_format(input))?;
    let (weight, bias) = (optional_contiguous(weight)?, optional_contiguous(bias)?);
    let (weight, bias) = (weight.as_ref(), bias.as_ref());
    Ok(ops::native_group_norm::call(&input, weight, bias, n, c, hxw, num_groups, eps)?.0)
}

/// The order of the elements in the results.
fn memory_format(input: &Tensor) -> MemoryFormat {
    if input.is_cpu() { input.suggest_memory_format() } else { MemoryFormat::Contiguous }
}

/// `native_group_norm` with the kernel of a backend, which gets the output, the mean and the inverse
/// deviation as well.
///
/// The original has another kernel for images with their channels last. Here they are copied, so that
/// kernels get contiguous tensors in any case.
#[allow(clippy::too_many_arguments)]
pub fn native_group_norm(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    n: i64,
    c: i64,
    hxw: i64,
    group: i64,
    eps: f64,
    kernel: impl FnOnce(&NormInputs, &Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<(Tensor, Tensor, Tensor)> {
    check_group_norm_inputs(input, weight, bias, c, group)?;
    let format = memory_format(input);
    // Only MPS accepts an implicit copy inside the native operator.
    torch_check!(input.device().is_mps() || input.is_contiguous(format));
    let is_mixed = check_mixed_data_type(input, [weight, bias])?;
    let groups = Groups { n, c, hxw, group };
    torch_check!(
        n >= 0 && c >= 0 && hxw >= 0 && input.numel() == groups.numel(),
        "Expected X.numel() == N * C * HxW to be true, but got false."
    );
    let dtype = if is_mixed { ScalarType::Float } else { input.dtype() };
    check_type(weight, dtype)?;
    check_type(bias, dtype)?;
    let mean = empty(&[n, group], dtype, input)?;
    let rstd = empty(&[n, group], dtype, input)?;
    let x = contiguous(input)?;
    let (weight, bias) = (optional_contiguous(weight)?, optional_contiguous(bias)?);
    let (weight, bias) = (weight.as_ref(), bias.as_ref());
    let y = empty_like(&x, MemoryFormat::Contiguous)?;
    let inputs = NormInputs { input: &x, weight, bias, groups, eps };
    normalize(&inputs, &y, &mean, &rstd, kernel)?;
    Ok((with_format(y, format)?, mean, rstd))
}

/// The contiguous tensor in the order of the format.
fn with_format(x: Tensor, format: MemoryFormat) -> Result<Tensor> {
    if format == MemoryFormat::Contiguous {
        return Ok(x);
    }
    ops::copy_::call(&empty_like(&x, format)?, &x, false)
}

/// No backend normalizes integers, and those without elements reach no kernel that says so.
fn check_floating(input: &Tensor) -> Result<()> {
    let dtype = input.dtype();
    torch_check_not_implemented!(
        dtype.is_floating_type(),
        "\"GroupNormKernelImpl\" not implemented for '{dtype}'"
    );
    Ok(())
}

/// Calls the kernel, unless there is nothing to normalize.
pub(crate) fn normalize(
    inputs: &NormInputs,
    out: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
    kernel: impl FnOnce(&NormInputs, &Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    check_floating(inputs.input)?;
    if inputs.input.numel() > 0 {
        return kernel(inputs, out, mean, rstd);
    }
    // What the original computes for rows without elements.
    ops::zero_::call(mean)?;
    ops::fill__scalar::call(rstd, Scalar::Double(f64::NAN)).map(|_| ())
}

/// `native_group_norm_backward` with the kernel of a backend.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn native_group_norm_backward(
    grad_out: &Tensor,
    input: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
    weight: Option<&Tensor>,
    n: i64,
    c: i64,
    hxw: i64,
    group: i64,
    grad_input_mask: [bool; 3],
    kernel: impl FnOnce(&NormBackwardInputs, &NormGrads) -> Result<()>,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    torch_check!(input.dtype() == grad_out.dtype(), "Expected scalar types of X and dY are same.");
    check_mixed_data_type(input, [Some(mean), Some(rstd)])?;
    let groups = Groups { n, c, hxw, group };
    torch_check!(
        n >= 0 && c >= 0 && hxw >= 0 && group > 0 && c % group == 0,
        "Expected number of channels in input to be divisible by num_groups"
    );
    torch_check!(
        [grad_out, input].iter().all(|x| x.numel() == groups.numel())
            && [mean, rstd].iter().all(|x| x.numel() == groups.rows())
            && weight.is_none_or(|weight| weight.numel() == c),
        "the sizes of the tensors do not fit {n} x {c} x {hxw} elements in {group} groups"
    );
    let format = memory_format(input);
    let [needs_input, needs_weight, needs_bias] = grad_input_mask;
    if input.device().is_cuda() && needs_input && hxw > 1 {
        // The CUDA input gradient kernel views the group and batch as one axis.
        let shape = if weight.is_some() {
            vec![n * group, c / group, hxw]
        } else {
            vec![n * group, c / group * hxw]
        };
        for tensor in [input, grad_out] {
            ops::view::call(tensor, &shape)?;
        }
    }
    let like_weight = |is_needed: bool| {
        // The original takes the weight as the model for both, and fails without one.
        let weight = weight.filter(|_| is_needed);
        weight.map(|weight| empty_like(weight, MemoryFormat::Contiguous)).transpose()
    };
    let grads = NormGrads {
        input: needs_input.then(|| empty_like(input, MemoryFormat::Contiguous)).transpose()?,
        weight: like_weight(needs_weight)?,
        bias: match weight {
            None if needs_bias => Some(empty(&[c], input.dtype(), input)?),
            _ => like_weight(needs_bias)?,
        },
    };
    if !grads.is_empty() {
        compute_grads([grad_out, input, mean, rstd], weight, groups, input.dtype(), &grads, kernel)?;
    }
    let NormGrads { input, weight, bias } = grads;
    let input = input.map(|input| with_format(input, format)).transpose()?;
    Ok((input, weight, bias))
}

/// Gives contiguous tensors of one type to the kernel, unless there are no elements.
pub(crate) fn compute_grads(
    [grad_out, input, mean, rstd]: [&Tensor; 4],
    weight: Option<&Tensor>,
    groups: Groups,
    stats: ScalarType,
    grads: &NormGrads,
    kernel: impl FnOnce(&NormBackwardInputs, &NormGrads) -> Result<()>,
) -> Result<()> {
    check_floating(input)?;
    if input.numel() == 0 {
        // The sums of no elements. The original multiplies that for the weight by the inverse deviation,
        // which is NaN for rows without elements.
        if let Some(grad) = &grads.weight {
            let sum = ops::sum::call(&ops::mul_scalar::call(rstd, Scalar::Long(0))?, None)?;
            ops::fill_::call(grad, &sum)?;
        }
        if let Some(grad) = &grads.bias {
            ops::zero_::call(grad)?;
        }
        return Ok(());
    }
    let dtype = input.dtype();
    check_type(Some(mean), stats)?;
    check_type(Some(rstd), stats)?;
    for tensor in [Some(grad_out), weight] {
        check_type(tensor, dtype)?;
    }
    let weight = optional_contiguous(weight)?;
    let inputs = NormBackwardInputs {
        grad_out: &contiguous(grad_out)?,
        input: &contiguous(input)?,
        mean: &contiguous(mean)?,
        rstd: &contiguous(rstd)?,
        weight: weight.as_ref(),
        groups,
    };
    kernel(&inputs, grads)
}

/// The mean of each row of a matrix, the inverse of its deviation, and the normalized rows, with other
/// operators. The original asks `native_batch_norm` for them.
pub(crate) fn normalize_rows(rows: &Tensor, eps: f64) -> Result<(Tensor, Tensor, Tensor)> {
    let mean = ops::mean_dim::call(rows, Some(&[1]), true, None)?;
    let centered = ops::sub::call(rows, &mean, Scalar::Long(1))?;
    let variance = ops::mean_dim::call(&ops::square::call(&centered)?, Some(&[1]), true, None)?;
    let rstd = ops::rsqrt::call(&ops::add_scalar::call(&variance, eps.into(), Scalar::Long(1))?)?;
    Ok((ops::mul::call(&centered, &rstd)?, mean, rstd))
}

/// `out * weight + bias`.
pub(crate) fn scale_and_shift(
    out: Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    match (weight, bias) {
        (Some(weight), Some(bias)) => ops::addcmul::call(bias, &out, weight, Scalar::Long(1)),
        (Some(weight), None) => ops::mul::call(&out, weight),
        (None, Some(bias)) => ops::add::call(&out, bias, Scalar::Long(1)),
        (None, None) => Ok(out),
    }
}

/// `native_group_norm` for a backend that has no kernel for it.
#[allow(clippy::too_many_arguments)]
pub fn math_group_norm(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    n: i64,
    _c: i64,
    _hxw: i64,
    group: i64,
    eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let sizes = input.sizes();
    let rows = ops::reshape::call(input, &[n * group, if n == 0 { 1 } else { -1 }])?;
    let (out, mean, rstd) = normalize_rows(&rows, eps)?;
    // A parameter has one element for each channel.
    let mut shape = DimVector::from_elem(1, sizes.len());
    shape[1] = -1;
    let per_channel = |parameter: Option<&Tensor>| {
        parameter.map(|parameter| ops::view::call(parameter, &shape)).transpose()
    };
    let (weight, bias) = (per_channel(weight)?, per_channel(bias)?);
    let out = scale_and_shift(ops::view::call(&out, &sizes)?, weight.as_ref(), bias.as_ref())?;
    let statistic = |x: &Tensor| ops::view::call(x, &[n, group]);
    Ok((out, statistic(&mean)?, statistic(&rstd)?))
}
