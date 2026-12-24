// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/FunctionsManual.h (missing: every function that no operator of stage 1 calls, forward mode)
//   partial torch/csrc/autograd/FunctionsManual.cpp (missing: every function that no operator of stage 1 calls, forward mode)

//! The formulas that are too long for `derivatives.yaml`.
//!
//! They are in the order of the kinds of operators. The generated code says which functions it needs
//! and with which signature.
//!
//! While the graph of a second derivative is recorded ([`GradMode::is_enabled`]), a formula must not
//! change a tensor in place that another step needs.

use crate::function::{IndexRange, VariableList};
use crate::functions::tensor::to_options;
use torch2rust_aten::expand_utils::is_expandable_to;
use torch2rust_aten::reduction::Reduction;
use torch2rust_aten::wrap_dim_utils::dim_list_to_bitset;
use torch2rust_aten::{Tensor, TensorGeometry, ops};
use torch2rust_c10::{
    DimVector, GradMode, Layout, MemoryFormat, Result, Scalar, ScalarType, TensorOptions,
    maybe_wrap_dim, promote_types, torch_check, torch_error,
};

// ---------------------------------------------------------------------------------------------------
// The places of the gradients

/// Counts the inputs of an operator while the generated code assigns them to its arguments.
#[derive(Debug, Default)]
pub struct IndexRangeGenerator {
    next: usize,
}

impl IndexRangeGenerator {
    pub fn range(&mut self, size: usize) -> IndexRange {
        self.next += size;
        IndexRange { start: self.next - size, end: self.next }
    }

    pub fn size(&self) -> usize {
        self.next
    }
}

pub fn copy_range(out: &mut VariableList, range: IndexRange, tensor: impl Into<Option<Tensor>>) {
    out[range.start] = tensor.into();
}

pub fn copy_range_list(out: &mut VariableList, range: IndexRange, tensors: Vec<Tensor>) {
    for (out, tensor) in out[range.start..range.end].iter_mut().zip(tensors) {
        *out = Some(tensor);
    }
}

// ---------------------------------------------------------------------------------------------------
// Helpers

const ONE: Scalar = Scalar::Long(1);

pub fn not_implemented(name: &str, reason: &str) -> Result<Tensor> {
    let space = if reason.is_empty() { "" } else { " " };
    Err(torch_error!(
        NotImplemented,
        "the derivative for '{name}' is not implemented.{space}{reason}"
    ))
}

/// For real numbers, a tensor is its own conjugate, and asking the operator would only cost time.
fn conj(tensor: &Tensor) -> Result<Tensor> {
    if tensor.is_complex() { ops::conj::call(tensor) } else { Ok(tensor.shallow_clone()) }
}

/// No operator computes with complex numbers yet, so a real input never gets a complex gradient.
pub fn handle_r_to_c(_self_st: ScalarType, gradient_result: &Tensor) -> Result<Tensor> {
    Ok(gradient_result.shallow_clone())
}

pub fn maybe_multiply(t: &Tensor, s: Scalar) -> Result<Tensor> {
    if s.equal(1i64) { Ok(t.shallow_clone()) } else { ops::mul_scalar::call(t, s) }
}

fn scalar_like(value: f64, tensor: &Tensor) -> Result<Tensor> {
    let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = tensor.options();
    ops::scalar_tensor::call(Scalar::Double(value), dtype_opt, layout_opt, device_opt, None)
}

fn zeros(sizes: &[i64], options: TensorOptions) -> Result<Tensor> {
    let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = options;
    ops::zeros::call(sizes, dtype_opt, layout_opt, device_opt, None)
}

fn zeros_like(tensor: &Tensor) -> Result<Tensor> {
    ops::zeros_like::call(tensor, None, None, None, None, Some(MemoryFormat::Contiguous))
}

/// `grad` where the condition holds and 0 elsewhere.
fn grad_where(condition: &Tensor, grad: &Tensor) -> Result<Tensor> {
    ops::where_self::call(condition, grad, &scalar_like(0.0, grad)?)
}

/// `a * b`. Writes to `a` if nobody can notice.
///
/// The original always does so while no gradients are recorded, and fails if `b` has more elements.
fn mul_reusing(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if !GradMode::is_enabled() && is_expandable_to(&b.sizes(), &a.sizes()) {
        ops::mul_::call(a, b)
    } else {
        ops::mul::call(a, b)
    }
}

fn sum_dims(tensor: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
    ops::sum_dim_intlist::call(tensor, Some(dims), keepdim, None)
}

/// The number of elements that a reduction over `dims` puts together.
fn safe_size(sizes: &[i64], dims: &[i64]) -> Result<i64> {
    if sizes.is_empty() {
        return Ok(1);
    }
    let size = |dim: &i64| Ok(sizes[maybe_wrap_dim(*dim, sizes.len() as i64, true)? as usize]);
    dims.iter().map(size).product()
}

pub fn reverse_list(list: &[i64]) -> Result<DimVector> {
    Ok(list.iter().rev().copied().collect())
}

/// Puts back the dimensions that a reduction has removed. `None` stands for all.
fn unsqueeze_multiple(t: &Tensor, dims: Option<&[i64]>, rank: i64) -> Result<Tensor> {
    if let Some([dim]) = dims {
        return ops::unsqueeze::call(t, *dim);
    }
    let mask = dims.map(|dims| dim_list_to_bitset(dims, rank)).transpose()?;
    let mut result = t.shallow_clone();
    for dim in (0..rank).filter(|dim| mask.is_none_or(|mask| mask.has(*dim as usize))) {
        result = ops::unsqueeze::call(&result, dim)?;
    }
    Ok(result)
}

// ---------------------------------------------------------------------------------------------------
// Elementwise operators

pub fn mul_tensor_backward(grad: &Tensor, other: &Tensor, self_st: ScalarType) -> Result<Tensor> {
    handle_r_to_c(self_st, &ops::mul::call(grad, &conj(other)?)?)
}

pub fn mul_tensor_backward_scalar(
    grad: &Tensor,
    other: Scalar,
    self_st: ScalarType,
) -> Result<Tensor> {
    handle_r_to_c(self_st, &ops::mul_scalar::call(grad, other.conj())?)
}

/// The gradient of a quotient that is rounded.
fn rounded(grad: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    ops::zeros_like::call(grad, Some(dtype), None, None, None, None)
}

pub fn div_tensor_self_backward(
    grad: &Tensor,
    other: &Tensor,
    self_st: ScalarType,
    rounding_mode: Option<&str>,
) -> Result<Tensor> {
    if rounding_mode.is_some() {
        return rounded(grad, self_st);
    }
    handle_r_to_c(self_st, &ops::div::call(grad, &conj(other)?)?)
}

pub fn div_tensor_self_backward_scalar(
    grad: &Tensor,
    other: Scalar,
    self_st: ScalarType,
    rounding_mode: Option<&str>,
) -> Result<Tensor> {
    if rounding_mode.is_some() {
        return rounded(grad, self_st);
    }
    handle_r_to_c(self_st, &ops::div_scalar::call(grad, other.conj())?)
}

pub fn div_tensor_other_backward(
    grad: &Tensor,
    self_: &Tensor,
    other: &Tensor,
    rounding_mode: Option<&str>,
) -> Result<Tensor> {
    if rounding_mode.is_some() {
        return rounded(grad, other.dtype());
    }
    let quotient = self_.try_div(other)?.try_div(other)?;
    handle_r_to_c(other.dtype(), &grad.try_neg()?.try_mul(&conj(&quotient)?)?)
}

pub fn pow_backward(grad: &Tensor, self_: &Tensor, exponent: Scalar) -> Result<Tensor> {
    if exponent.equal(0.0) {
        return zeros_like(self_);
    }
    let exponent: f64 = exponent.to()?;
    let slope = self_.try_pow(exponent - 1.0)?.try_mul_scalar(exponent)?;
    handle_r_to_c(self_.dtype(), &grad.try_mul(&conj(&slope)?)?)
}

pub fn pow_backward_self(grad: &Tensor, self_: &Tensor, exponent: &Tensor) -> Result<Tensor> {
    let slope = exponent.try_mul(&self_.try_pow_tensor_tensor(&exponent.try_sub_scalar(1)?)?)?;
    let result = grad.try_mul(&conj(&slope)?)?;
    let is_constant = exponent.try_eq_scalar(0.0)?;
    let result = ops::where_self::call(&is_constant, &scalar_like(0.0, grad)?, &result)?;
    handle_r_to_c(self_.dtype(), &result)
}

/// At a base of 0, the derivative is 0 for exponents from 0 on, and minus infinity below.
pub fn pow_backward_exponent(
    grad: &Tensor,
    self_: &Tensor,
    exponent: &Tensor,
    result: &Tensor,
) -> Result<Tensor> {
    let is_zero = self_.try_eq_scalar(0)?.try_logical_and(&exponent.try_ge_scalar(0)?)?;
    let base = self_.try_to(promote_types(self_.dtype(), exponent.dtype())?)?;
    let slope = conj(&result.try_mul(&base.try_log()?)?)?;
    let slope = ops::where_self::call(&is_zero, &scalar_like(0.0, grad)?, &slope)?;
    handle_r_to_c(exponent.dtype(), &grad.try_mul(&slope)?)
}

pub fn pow_backward_exponent_scalar(
    grad: &Tensor,
    base: Scalar,
    exponent: &Tensor,
    result: &Tensor,
) -> Result<Tensor> {
    let mut slope = conj(&result.try_mul_scalar(base.log()?)?)?;
    if base.equal(0.0) {
        let is_zero = exponent.try_ge_scalar(0)?;
        slope = ops::where_self::call(&is_zero, &scalar_like(0.0, grad)?, &slope)?;
    }
    handle_r_to_c(exponent.dtype(), &grad.try_mul(&slope)?)
}

pub fn sgn_backward(_x: &Tensor, _gx: &Tensor, sgn: &Tensor) -> Result<Tensor> {
    zeros_like(sgn)
}

pub fn log1p_backward(grad: &Tensor, self_: &Tensor) -> Result<Tensor> {
    grad.try_div(&conj(&self_.try_add_scalar(1)?)?)
}

/// At a limit itself, the gradient passes.
pub fn clamp_backward(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<Scalar>,
    max: Option<Scalar>,
) -> Result<Tensor> {
    let is_inside = match (min, max) {
        (Some(min), Some(max)) => {
            self_.try_ge_scalar(min)?.try_logical_and_(&self_.try_le_scalar(max)?)?
        }
        (Some(min), None) => self_.try_ge_scalar(min)?,
        (None, Some(max)) => self_.try_le_scalar(max)?,
        (None, None) => return Ok(grad.shallow_clone()),
    };
    grad_where(&is_inside, grad)
}

pub fn clamp_backward_tensor(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
) -> Result<Tensor> {
    let is_inside = match (min, max) {
        // The original writes to the first condition, which fails if only the second is broadcast.
        (Some(min), Some(max)) => self_.try_ge(min)?.try_logical_and(&self_.try_le(max)?)?,
        (Some(min), None) => self_.try_ge(min)?,
        (None, Some(max)) => self_.try_le(max)?,
        (None, None) => return Ok(grad.shallow_clone()),
    };
    grad_where(&is_inside, grad)
}

/// The gradients of the limits. If the lower one is above the upper one, the latter gets it all.
pub fn clamp_backward_min_max(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
    grad_input_mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let [needs_min, needs_max] = grad_input_mask;
    let min_grad = match min.filter(|_| needs_min) {
        None => None,
        Some(min) => {
            let mut is_below = self_.try_lt(min)?;
            if let Some(max) = max {
                is_below = is_below.try_logical_and(&min.try_lt(max)?)?;
            }
            Some(grad_where(&is_below, grad)?)
        }
    };
    let max_grad = match max.filter(|_| needs_max) {
        None => None,
        Some(max) => {
            let mut is_above = self_.try_gt(max)?;
            if let Some(min) = min {
                is_above = is_above.try_logical_or(&max.try_lt(min)?)?;
            }
            Some(grad_where(&is_above, grad)?)
        }
    };
    Ok((min_grad, max_grad))
}

pub fn masked_fill_backward(grad: &Tensor, mask: &Tensor) -> Result<Tensor> {
    ops::where_scalarother::call(mask, grad, Scalar::Long(0))?.try_sum()
}

pub fn _to_copy_backward(grad: &Tensor, self_options: TensorOptions) -> Result<Tensor> {
    to_options(grad, self_options)
}

// ---------------------------------------------------------------------------------------------------
// Activations

pub fn infinitely_differentiable_silu_backward(
    grad_output: &Tensor,
    input: &Tensor,
) -> Result<Tensor> {
    let sigmoid = input.try_sigmoid()?;
    let rest = input.try_mul(&sigmoid.try_neg()?.try_add_scalar(1.0)?)?.try_add_scalar(1.0)?;
    grad_output.try_mul(&sigmoid)?.try_mul(&rest)
}

pub fn gelu_double_backward(
    ggi: &Tensor,
    go: &Tensor,
    input: &Tensor,
    approximate: &str,
) -> Result<Tensor> {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, SQRT_2};
    let square = input.try_mul(input)?;
    let slope = if approximate == "tanh" {
        const BETA: f64 = SQRT_2 * FRAC_2_SQRT_PI * 0.5;
        const KAPPA: f64 = 0.044715;
        let inner = input.try_pow(3)?.try_mul_scalar(KAPPA)?.try_add(input)?;
        let tanh_inner = inner.try_mul_scalar(BETA)?.try_tanh()?;
        let f = input.try_mul_scalar(0.5)?;
        // The square of `1 / cosh(inner)`, for which there is no operator here.
        let g = tanh_inner.try_mul(&tanh_inner)?.try_neg()?.try_add_scalar(1)?;
        let h = square.try_mul_scalar(3.0 * KAPPA)?.try_add_scalar(1)?.try_mul_scalar(BETA)?;
        let f_prime_gh = g.try_mul(&h)?.try_mul_scalar(0.5)?;
        let g_prime = g.try_mul(&tanh_inner)?.try_mul(&h)?.try_mul_scalar(-2.0)?;
        let g_prime_fh = f.try_mul(&h)?.try_mul(&g_prime)?;
        let h_prime = input.try_mul_scalar(6.0 * KAPPA * BETA)?;
        let h_prime_fg = f.try_mul(&g)?.try_mul(&h_prime)?;
        f_prime_gh.try_mul_scalar(2)?.try_add(&g_prime_fh)?.try_add(&h_prime_fg)?
    } else {
        const BETA: f64 = FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * 0.5;
        let pdf = square.try_mul_scalar(-0.5)?.try_exp()?.try_mul_scalar(BETA)?;
        pdf.try_mul_scalar(2)?.try_sub(&square.try_mul(&pdf)?)?
    };
    ggi.try_mul(go)?.try_mul(&slope)
}

pub fn log_sigmoid_double_backward(grad: &Tensor, input: &Tensor) -> Result<Tensor> {
    let z = input.try_sigmoid()?;
    grad.try_mul(&z.try_sub_scalar(1)?)?.try_mul(&z)
}

pub fn softmax_double_backward(
    grad: &Tensor,
    grad_output: &Tensor,
    dim: i64,
    output: &Tensor,
) -> Result<Tensor> {
    let product = grad_output.try_mul(grad)?;
    let own = sum_dims(&output.try_mul(grad_output)?, &[dim], true)?.try_mul(grad)?;
    let other = grad_output.try_mul(&sum_dims(&output.try_mul(grad)?, &[dim], true)?)?;
    product.try_sub(&own)?.try_sub(&other)
}

// ---------------------------------------------------------------------------------------------------
// Losses

pub fn mse_loss_double_backward(grad: &Tensor, input: &Tensor, reduction: i64) -> Result<Tensor> {
    let grad_input = grad.try_mul_scalar(2)?;
    if Reduction::try_from(reduction)? == Reduction::Mean {
        return grad_input.try_div_scalar(input.numel());
    }
    Ok(grad_input)
}

pub fn binary_cross_entropy_with_logits_backward(
    grad: &Tensor,
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: i64,
) -> Result<Tensor> {
    // -w * [pos * y * (1 - sigmoid(x)) - (1 - y) * sigmoid(x)] * grad
    let sigmoid = input.try_sigmoid()?;
    let mut grad_input = match pos_weight {
        Some(pos_weight) => {
            let t = pos_weight.try_mul(target)?;
            t.try_add_scalar(1)?.try_sub(target)?.try_mul(&sigmoid)?.try_sub(&t)?
        }
        None => sigmoid.try_sub(target)?,
    };
    grad_input = mul_reusing(&grad_input, grad)?;
    if let Some(weight) = weight {
        grad_input = mul_reusing(&grad_input, weight)?;
    }
    if Reduction::try_from(reduction)? == Reduction::Mean {
        return ops::div__scalar::call(&grad_input, Scalar::Long(input.numel()));
    }
    Ok(grad_input)
}

pub fn binary_cross_entropy_with_logits_target_backward(
    grad_output: &Tensor,
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: i64,
) -> Result<Tensor> {
    let negative = self_.try_neg()?;
    let mut grad_target = match pos_weight {
        Some(pos_weight) => {
            let positive = ops::log_sigmoid::call(self_)?.try_mul(pos_weight)?;
            ops::log_sigmoid::call(&negative)?.try_sub(&positive)?.try_mul(grad_output)?
        }
        None => negative.try_mul(grad_output)?,
    };
    if let Some(weight) = weight {
        grad_target = grad_target.try_mul(weight)?;
    }
    if Reduction::try_from(reduction)? == Reduction::Mean {
        return ops::div__scalar::call(&grad_target, Scalar::Long(target.numel()));
    }
    Ok(grad_target)
}

// ---------------------------------------------------------------------------------------------------
// Reductions

pub fn restore_reduced_dims(output: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
    if keepdim {
        return Ok(output.shallow_clone());
    }
    let rank = output.dim() + dims.len() as i64;
    let mut shape = DimVector::from_elem(0, rank as usize);
    for dim in dims {
        shape[maybe_wrap_dim(*dim, rank, false)? as usize] = 1;
    }
    let sizes = output.sizes();
    let mut sizes = sizes.iter();
    for size in shape.iter_mut().filter(|size| **size == 0) {
        *size = *sizes.next().expect("every other dimension is one of the output");
    }
    ops::reshape::call(output, &shape)
}

/// Shares the gradient among the elements of the mask.
pub fn scale_grad_by_count(grad: &Tensor, mask: &Tensor, dims: &[i64]) -> Result<Tensor> {
    grad.try_div(&sum_dims(mask, dims, true)?)?.try_mul(mask)
}

pub fn sum_backward(
    grad: &Tensor,
    sizes: &[i64],
    opt_dims: Option<&[i64]>,
    keepdim: bool,
) -> Result<Tensor> {
    let dims = opt_dims.filter(|dims| !(keepdim || sizes.is_empty() || dims.is_empty()));
    let grad = match dims {
        Some(dims) => &unsqueeze_multiple(grad, Some(dims), sizes.len() as i64)?,
        None => grad,
    };
    ops::expand::call(grad, sizes, false)
}

pub fn mean_backward(
    grad: &Tensor,
    shape: &[i64],
    opt_dim: Option<&[i64]>,
    numel: i64,
    keepdim: bool,
) -> Result<Tensor> {
    let count = match opt_dim.filter(|dims| !dims.is_empty()) {
        Some(dims) => safe_size(shape, dims)?,
        None => numel,
    };
    sum_backward(grad, shape, opt_dim, keepdim)?.try_div_scalar(count)
}

pub fn cumsum_backward(grad: &Tensor, dim: i64) -> Result<Tensor> {
    if grad.numel() <= 1 || grad.try_size(dim)? == 1 {
        return Ok(grad.shallow_clone());
    }
    let reversed = ops::flip::call(grad, &[dim])?;
    ops::flip::call(&ops::cumsum::call(&reversed, dim, None)?, &[dim])
}

/// The product of all other elements along a dimension, which is right for elements that are 0.
fn prod_safe_zeros_backward(grad: &Tensor, input: &Tensor, dim: i64) -> Result<Tensor> {
    if input.numel() == 0 {
        return ops::expand_as::call(grad, input);
    }
    let size = input.try_size(dim)?;
    if size == 1 {
        return Ok(grad.shallow_clone());
    }
    let mut ones_size = input.sizes();
    ones_size[dim as usize] = 1;
    let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = grad.options();
    let ones = ops::ones::call(&ones_size, dtype_opt, layout_opt, device_opt, None)?;
    let before = ops::narrow::call(input, dim, 0, size - 1)?;
    let before = ops::cat::call(&[ones.shallow_clone(), before], dim)?;
    let after = ops::flip::call(&ops::narrow::call(input, dim, 1, size - 1)?, &[dim])?;
    let after = ops::cat::call(&[ones, after], dim)?;
    let after = ops::flip::call(&ops::cumprod::call(&after, dim, None)?, &[dim])?;
    let others = ops::cumprod::call(&before, dim, None)?.try_mul(&after)?;
    grad.try_mul(&conj(&others)?)
}

pub fn prod_backward(grad: &Tensor, input: &Tensor, result: &Tensor) -> Result<Tensor> {
    if input.dim() == 0 {
        return Ok(grad.shallow_clone());
    }
    if !input.is_meta() {
        let num_zeros = ops::nonzero::call(&input.try_eq_scalar(0)?)?.try_size(0)?;
        if num_zeros == 0 {
            return grad.try_mul(&conj(&result.try_div(input)?)?);
        }
        if num_zeros > 1 && !GradMode::is_enabled() {
            return zeros_like(input);
        }
    }
    let flat = ops::contiguous::call(input, MemoryFormat::Contiguous)?.try_view([-1])?;
    prod_safe_zeros_backward(grad, &flat, 0)?.try_view(&input.sizes()[..])
}

pub fn prod_backward_dim(
    grad: &Tensor,
    input: &Tensor,
    result: &Tensor,
    dim: i64,
    keepdim: bool,
) -> Result<Tensor> {
    if input.dim() == 0 {
        return Ok(grad.shallow_clone());
    }
    let dim = maybe_wrap_dim(dim, input.dim(), true)?;
    let (mut grad, mut result) = (grad.shallow_clone(), result.shallow_clone());
    if !keepdim {
        grad = ops::unsqueeze::call(&grad, dim)?;
        result = ops::unsqueeze::call(&result, dim)?;
    }
    if !input.is_meta() {
        let num_zeros: i64 = ops::item::call(&input.try_eq_scalar(0)?.try_sum()?)?.to()?;
        if num_zeros == 0 {
            return grad.try_mul(&conj(&result.try_div(input)?)?);
        }
    }
    prod_safe_zeros_backward(&grad, input, dim)
}

/// The gradient of the largest or smallest element. Several equal ones share it.
pub fn evenly_distribute_backward(grad: &Tensor, input: &Tensor, value: &Tensor) -> Result<Tensor> {
    if !input.is_cpu() {
        // Asking for the value would wait for the device.
        let both_nan = ops::isnan::call(input)?.try_logical_and_(&ops::isnan::call(value)?)?;
        let mask = input.try_eq(value)?.try_logical_or_(&both_nan)?;
        return mask.try_mul(&grad.try_div(&mask.try_sum()?)?);
    }
    let is_nan: bool = ops::item::call(&ops::isnan::call(value)?)?.to()?;
    let mask = if is_nan { ops::isnan::call(input)? } else { input.try_eq(value)? };
    let share = grad.try_div(&mask.try_sum()?)?;
    let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = input.options();
    let sizes = input.sizes();
    let zeros = ops::new_zeros::call(grad, &sizes, dtype_opt, layout_opt, device_opt, None)?;
    ops::masked_fill_::call(&zeros, &mask, &share)
}

pub fn var_backward(
    grad: &Tensor,
    self_: &Tensor,
    dim_opt: Option<&[i64]>,
    correction: Option<Scalar>,
    keepdim: bool,
) -> Result<Tensor> {
    let correction: f64 = correction.unwrap_or(ONE).to()?;
    let Some(dims) = dim_opt.filter(|_| self_.dim() != 0) else {
        let mean = self_.try_mean()?;
        let degrees = self_.numel() as f64 - correction;
        if degrees <= 0.0 {
            // The factor is infinite. Its product with a distance of 0 is no number.
            let (nan, infinity) = (Scalar::Double(f64::NAN), Scalar::Double(f64::INFINITY));
            let is_mean = self_.try_eq(&mean)?;
            return grad.try_mul(&ops::where_scalar::call(&is_mean, nan, infinity)?);
        }
        return grad.try_mul_scalar(2.0 / degrees)?.try_mul(&self_.try_sub(&mean)?);
    };
    let grad = if !keepdim && self_.dim() > 1 {
        &unsqueeze_multiple(grad, Some(dims), self_.dim())?
    } else {
        grad
    };
    let degrees = safe_size(&self_.sizes(), dims)? as f64 - correction;
    let mean = ops::mean_dim::call(self_, Some(dims), true, None)?;
    grad.try_mul_scalar(2.0 / degrees)?.try_mul(&self_.try_sub(&mean)?)
}

pub fn std_backward(
    result: &Tensor,
    grad: &Tensor,
    self_: &Tensor,
    dim: Option<&[i64]>,
    correction: Option<Scalar>,
    keepdim: bool,
) -> Result<Tensor> {
    let grad_var = grad.try_div(&result.try_mul_scalar(2)?)?;
    let grad_var = zero_where_zero(&grad_var, result)?;
    var_backward(&grad_var, self_, dim, correction, keepdim)
}

/// Replaces the elements of a new tensor with 0 where another tensor is 0.
fn zero_where_zero(tensor: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::masked_fill__scalar::call(tensor, &other.try_eq_scalar(0)?, Scalar::Long(0))
}

pub fn norm_backward(
    grad: &Tensor,
    self_: &Tensor,
    p: Option<Scalar>,
    norm: &Tensor,
) -> Result<Option<Tensor>> {
    norm_backward_dim(grad, self_, p, norm, &[], true)
}

pub fn norm_backward_dim(
    grad: &Tensor,
    self_: &Tensor,
    p: Option<Scalar>,
    norm: &Tensor,
    dim: &[i64],
    keepdim: bool,
) -> Result<Option<Tensor>> {
    let p: f64 = p.unwrap_or(Scalar::Double(2.0)).to()?;
    let (mut grad, mut norm) = (grad.shallow_clone(), norm.shallow_clone());
    if !keepdim && self_.dim() != 0 {
        grad = unsqueeze_multiple(&grad, Some(dim), self_.dim())?;
        norm = unsqueeze_multiple(&norm, Some(dim), self_.dim())?;
    }
    if p == 0.0 {
        return Ok(None);
    }
    if p == 1.0 {
        return self_.try_sgn()?.try_mul(&grad).map(Some);
    }
    if p == 2.0 {
        return grad.try_mul(&zero_where_zero(&self_.try_div(&norm)?, &norm)?).map(Some);
    }
    if p.is_infinite() {
        let self_abs = self_.try_abs()?;
        let mask = self_abs.try_eq(&norm)?.try_logical_or(&ops::isnan::call(&self_abs)?)?;
        let share = grad.try_div(&sum_dims(&mask, dim, true)?)?;
        return self_.try_sgn()?.try_mul(&share.try_mul(&mask)?).map(Some);
    }
    if p < 1.0 {
        let power = zero_where_zero(&self_.try_abs()?.try_pow(p - 1.0)?, self_)?;
        let self_scaled = self_.try_sgn()?.try_mul(&power)?;
        return self_scaled.try_mul(&grad)?.try_mul(&norm.try_pow(1.0 - p)?).map(Some);
    }
    let self_scaled = if p < 2.0 {
        self_.try_sgn()?.try_mul(&self_.try_abs()?.try_pow(p - 1.0)?)?
    } else {
        self_.try_mul(&self_.try_abs()?.try_pow(p - 2.0)?)?
    };
    let scale = zero_where_zero(&grad.try_div(&norm.try_pow(p - 1.0)?)?, &norm)?;
    self_scaled.try_mul(&scale).map(Some)
}

pub fn linalg_vector_norm_backward(
    grad: &Tensor,
    self_: &Tensor,
    ord: Scalar,
    norm: &Tensor,
    opt_dim: Option<&[i64]>,
    keepdim: bool,
) -> Result<Option<Tensor>> {
    norm_backward_dim(grad, self_, Some(ord), norm, opt_dim.unwrap_or(&[]), keepdim)
}

// ---------------------------------------------------------------------------------------------------
// Products of matrices

/// Strides are only of interest if there will be a gradient.
pub fn strides_or_error(input: &Tensor, _input_name: &str) -> Result<DimVector> {
    Ok(if input.requires_grad() { input.strides() } else { DimVector::new() })
}

/// Whether the columns of a matrix lie one after the other in memory. Its gradient then gets the same
/// layout.
fn is_column_major(sizes: &[i64], strides: &[i64], layout: Layout) -> bool {
    layout == Layout::Strided && strides[0] == 1 && strides[1] == sizes[0]
}

pub fn mm_mat1_backward(
    grad: &Tensor,
    mat2: &Tensor,
    mat1_sizes: &[i64],
    mat1_strides: &[i64],
    mat1_layout: Layout,
    alpha: Scalar,
) -> Result<Tensor> {
    let mat2 = conj(mat2)?;
    let product = if is_column_major(mat1_sizes, mat1_strides, mat1_layout) {
        ops::t::call(&ops::mm::call(&mat2, &ops::t::call(grad)?)?)?
    } else {
        ops::mm::call(grad, &ops::t::call(&mat2)?)?
    };
    maybe_multiply(&product, alpha.conj())
}

pub fn mm_mat2_backward(
    grad: &Tensor,
    mat1: &Tensor,
    sizes: &[i64],
    strides: &[i64],
    layout: Layout,
    alpha: Scalar,
) -> Result<Tensor> {
    let mat1 = conj(mat1)?;
    let product = if is_column_major(sizes, strides, layout) {
        ops::t::call(&ops::mm::call(&ops::t::call(grad)?, &mat1)?)?
    } else {
        ops::mm::call(&ops::t::call(&mat1)?, grad)?
    };
    maybe_multiply(&product, alpha.conj())
}

// ---------------------------------------------------------------------------------------------------
// Views, and other operators that move elements

pub fn permute_backwards(grad: &Tensor, fwd_dims: &[i64]) -> Result<Tensor> {
    let mut dims = DimVector::from_elem(0, fwd_dims.len());
    for (i, dim) in fwd_dims.iter().enumerate() {
        dims[maybe_wrap_dim(*dim, fwd_dims.len() as i64, true)? as usize] = i as i64;
    }
    ops::permute::call(grad, &dims)
}

/// Puts back the dimensions of size 1 that `is_removed` names.
fn unsqueeze_where(
    self_: &Tensor,
    sizes: &[i64],
    is_removed: impl Fn(usize) -> bool,
) -> Result<Tensor> {
    let mut result = self_.shallow_clone();
    for (dim, size) in sizes.iter().enumerate() {
        if *size == 1 && is_removed(dim) {
            result = ops::unsqueeze::call(&result, dim as i64)?;
        }
    }
    Ok(result)
}

pub fn unsqueeze_to(self_: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    unsqueeze_where(self_, sizes, |_| true)
}

pub fn unsqueeze_to_dim(self_: &Tensor, dim: i64, sizes: &[i64]) -> Result<Tensor> {
    unsqueeze_to_dims(self_, &[dim], sizes)
}

pub fn unsqueeze_to_dims(self_: &Tensor, dims: &[i64], sizes: &[i64]) -> Result<Tensor> {
    let mask = dim_list_to_bitset(dims, sizes.len() as i64)?;
    unsqueeze_where(self_, sizes, |dim| mask.has(dim))
}

pub fn unbind_backward(grads: &[Option<Tensor>], dim: i64) -> Result<Tensor> {
    let Some(first) = grads.iter().flatten().next() else {
        return Err(torch_error!(Runtime, "unbind_backward needs a gradient"));
    };
    let grads: Vec<Tensor> = grads
        .iter()
        .map(|grad| match grad {
            Some(grad) => Ok(grad.shallow_clone()),
            None => ops::expand::call(&zeros(&[], first.options())?, &first.sizes(), false),
        })
        .collect::<Result<_>>()?;
    ops::stack::call(&grads, dim)
}

pub fn stack_tensors_backward(
    grad: &Tensor,
    dim: i64,
    dtypes: &[ScalarType],
) -> Result<Vec<Tensor>> {
    (0..dtypes.len() as i64).map(|i| ops::select::call(grad, dim, i)).collect()
}

pub fn cat_tensors_backward(
    grad: &Tensor,
    sizes: &[DimVector],
    _dtypes: &[ScalarType],
    dim: i64,
) -> Result<Vec<Tensor>> {
    // Tensors with the shape [0] may be mixed with all others.
    let is_skipped = |shape: &DimVector| **shape == [0];
    let dim = match sizes.iter().find(|shape| !is_skipped(shape)) {
        Some(shape) => maybe_wrap_dim(dim, shape.len() as i64, true)?,
        None => dim,
    };
    let mut start = 0;
    sizes
        .iter()
        .map(|shape| {
            if is_skipped(shape) {
                return zeros(&[0], grad.options());
            }
            let length = shape[dim as usize];
            start += length;
            ops::narrow::call(grad, dim, start - length, length)
        })
        .collect()
}

pub fn split_with_sizes_backward(
    grads: &[Option<Tensor>],
    split_sizes: &[i64],
    dim: i64,
    sizes: &[i64],
    options: TensorOptions,
) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, sizes.len() as i64, true)?;
    let grads: Vec<Tensor> = grads
        .iter()
        .zip(split_sizes)
        .map(|(grad, length)| match grad {
            Some(grad) => Ok(grad.shallow_clone()),
            None => {
                let mut sizes = DimVector::from_slice(sizes);
                sizes[dim as usize] = *length;
                zeros(&sizes, options)
            }
        })
        .collect::<Result<_>>()?;
    ops::cat::call(&grads, dim)
}

pub fn split_backward(
    grads: &[Option<Tensor>],
    split_size: i64,
    dim: i64,
    sizes: &[i64],
    options: TensorOptions,
) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, sizes.len() as i64, true)?;
    let mut split_sizes = vec![split_size; grads.len()];
    if let Some(last) = split_sizes.last_mut() {
        *last = sizes[dim as usize] - split_size * (grads.len() as i64 - 1);
    }
    split_with_sizes_backward(grads, &split_sizes, dim, sizes, options)
}

pub fn repeat_backward(grad: &Tensor, repeats: &[i64], input_shape: &[i64]) -> Result<Tensor> {
    if repeats.contains(&0) {
        return zeros(input_shape, grad.options());
    }
    let num_unsqueezed = grad.dim() as usize - input_shape.len();
    let mut grad = grad.shallow_clone();
    for _ in 0..num_unsqueezed {
        grad = sum_dims(&grad, &[0], false)?;
    }
    // Splits each repeated dimension into the repetitions and the original elements, and adds up
    // the former.
    let (mut grad_size, mut dims) = (DimVector::new(), DimVector::new());
    for (repeat, size) in repeats[num_unsqueezed..].iter().zip(input_shape) {
        if *repeat != 1 {
            dims.push(grad_size.len() as i64);
            grad_size.push(*repeat);
        }
        grad_size.push(*size);
    }
    if dims.is_empty() {
        return Ok(grad);
    }
    sum_dims(&ops::reshape::call(&grad, &grad_size)?, &dims, false)
}

pub fn slice_backward_wrapper(
    grad: &Tensor,
    input_sizes: &[i64],
    dim: i64,
    start: Option<i64>,
    end: Option<i64>,
    step: i64,
) -> Result<Tensor> {
    let (start, end) = (start.unwrap_or(0), end.unwrap_or(i64::MAX));
    ops::slice_backward::call(grad, input_sizes, dim, start, end, step)
}

pub fn index_backward(
    zeros_like_self: &Tensor,
    indices: &[Option<Tensor>],
    grad: &Tensor,
) -> Result<Tensor> {
    ops::_index_put_impl_::call(zeros_like_self, indices, grad, true, true)
}

/// Sizes and strides without the dimensions of size 1.
type Places = (DimVector, DimVector);

/// Steps 2 to 4 of the note "Detecting Memory Overlap Within A Strided Tensor" in the original.
fn may_overlap((sizes, strides): &Places) -> bool {
    let mut dims: DimVector = (0..sizes.len() as i64).collect();
    dims.sort_by_key(|dim| strides[*dim as usize]);
    let mut max_index_in_slice = 0;
    dims.iter().any(|dim| {
        let dim = *dim as usize;
        let overlaps = strides[dim] <= max_index_in_slice;
        max_index_in_slice += strides[dim] * (sizes[dim] - 1);
        overlaps
    })
}

fn min_storage_size((sizes, strides): &Places, storage_offset: i64) -> i64 {
    let extent = sizes.iter().zip(strides).map(|(size, stride)| (size - 1) * stride);
    storage_offset + 1 + extent.sum::<i64>()
}

/// Follows the note "as_strided Backward and layout-aware/agnostic autograd" in the original: puts
/// the gradient into a tensor that stands for the storage, and looks at it like the input did.
pub fn as_strided_backward(
    grad: &Tensor,
    input_geometry: &TensorGeometry,
    sizes: &[i64],
    strides: &[i64],
    storage_offset: Option<i64>,
) -> Result<Tensor> {
    let storage_offset = storage_offset.unwrap_or(input_geometry.storage_offset());
    if sizes.contains(&0) || input_geometry.sizes().contains(&0) {
        return zeros(input_geometry.sizes(), grad.options());
    }
    let mut grad = grad.shallow_clone();
    let mut output = Places::default();
    for dim in (0..sizes.len()).rev() {
        if sizes[dim] == 1 {
            grad = ops::squeeze_dim::call(&grad, dim as i64)?;
        } else if strides[dim] == 0 {
            grad = sum_dims(&grad, &[dim as i64], false)?;
        } else {
            output.0.insert(0, sizes[dim]);
            output.1.insert(0, strides[dim]);
        }
    }
    let input: Places = input_geometry
        .sizes()
        .iter()
        .zip(input_geometry.strides())
        .filter(|(size, _)| **size != 1)
        .map(|(size, stride)| (*size, *stride))
        .unzip();

    let shared_offset = storage_offset.min(input_geometry.storage_offset());
    let input_offset = input_geometry.storage_offset() - shared_offset;
    let output_offset = storage_offset - shared_offset;
    let base_size =
        min_storage_size(&input, input_offset).max(min_storage_size(&output, output_offset));
    let storage = ops::new_zeros::call(&grad, &[base_size], None, None, None, None)?;
    // The number of each element, seen with the sizes and strides of a tensor.
    let places_of = |(sizes, strides): &Places, offset| {
        let device = Some(grad.device());
        let dtype = Some(ScalarType::Long);
        let all = ops::arange::call(Scalar::Long(base_size), dtype, None, device, None)?;
        let places = ops::as_strided::call(&all, sizes, strides, Some(offset))?;
        ops::reshape::call(&places, &[-1])
    };

    let storage = if may_overlap(&output) {
        let places = places_of(&output, output_offset)?;
        ops::index_add_::call(&storage, 0, &places, &ops::reshape::call(&grad, &[-1])?, ONE)?
    } else {
        let part = ops::as_strided::call(&storage, &output.0, &output.1, Some(output_offset))?;
        ops::copy_::call(&part, &grad, false)?;
        storage
    };
    // An element that the input shows several times shares its gradient among them.
    if may_overlap(&input) {
        let places = places_of(&input, input_offset)?;
        let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = grad.options();
        let one = ops::ones::call(&[1], dtype_opt, layout_opt, device_opt, None)?;
        let ones = ops::expand_as::call(&one, &places)?;
        let count = ops::index_add_::call(&zeros_like(&storage)?, 0, &places, &ones, ONE)?;
        ops::div_::call(&storage, &count)?;
    }
    let (sizes, strides) = (input_geometry.sizes(), input_geometry.strides());
    ops::as_strided::call(&storage, sizes, strides, Some(input_offset))
}

// ---------------------------------------------------------------------------------------------------
// Pooling

pub fn max_pool_double_backward(grad: &Tensor, indices: &Tensor, dim: i64) -> Result<Tensor> {
    torch_check!(indices.dim() >= dim);
    if indices.numel() == 0 {
        let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = grad.options();
        return ops::empty_like::call(indices, dtype_opt, layout_opt, device_opt, None, None);
    }
    let shape = indices.sizes();
    let mut size = DimVector::from_slice(&shape[..shape.len() - dim as usize]);
    size.push(-1);
    let flat = ops::contiguous::call(grad, indices.suggest_memory_format())?;
    let flat = ops::view::call(&flat, &size)?;
    let picked = ops::gather::call(&flat, -1, &ops::view::call(indices, &size)?, false)?;
    ops::view::call(&picked, &shape)
}

// ---------------------------------------------------------------------------------------------------
// Normalization

/// The sum over all dimensions but that of the channels, with or without the others of length 1.
fn sum_exclude_dim1(tensor: &Tensor, keepdim: bool) -> Result<Tensor> {
    let dims: DimVector = (0..tensor.dim()).filter(|dim| *dim != 1).collect();
    sum_dims(tensor, &dims, keepdim)
}

/// A tensor with one element for each channel, so that it broadcasts with one of `rank` dimensions.
fn along_dim1(tensor: &Tensor, rank: i64) -> Result<Tensor> {
    let mut size = DimVector::from_elem(1, rank as usize);
    size[1] = -1;
    ops::reshape::call(tensor, &size)
}

/// The gradients of `native_batch_norm_backward` for the gradients `gg_i`, `gg_g` and `gg_b` of its three
/// results: those of the input, the weight `gamma` and the gradient `g_o` of the output.
///
/// The original computes in place where it can. Here nothing is, because the terms may be recorded.
#[allow(clippy::too_many_arguments)]
pub fn batchnorm_double_backward(
    input: &Tensor,
    gamma: Option<&Tensor>,
    gg_i: Option<&Tensor>,
    gg_g: Option<&Tensor>,
    gg_b: Option<&Tensor>,
    g_o: &Tensor,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    eps: f64,
    save_mean: Option<&Tensor>,
    save_invstd: Option<&Tensor>,
    _output_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let rank = input.dim();
    let per_channel = |tensor: &Tensor| along_dim1(tensor, rank);
    let sum = |tensor: &Tensor| sum_exclude_dim1(tensor, true);
    let statistic = |tensor: Option<&Tensor>| {
        tensor.map(per_channel).unwrap_or_else(|| {
            Err(torch_error!(Runtime, "the derivative of a batch norm needs its statistics"))
        })
    };
    let add = |total: Option<Tensor>, term: Tensor| match total {
        Some(total) => total.try_add(&term).map(Some),
        None => Ok(Some(term)),
    };

    let m = (input.numel() / input.try_size(1)?.max(1)) as f64;
    let mu = statistic(if training { save_mean } else { running_mean })?;
    let input_sub_mu = input.try_sub(&mu)?;
    // The inverse of the standard deviation, and its powers.
    let invstd = if training {
        statistic(save_invstd)?
    } else {
        statistic(running_var)?.try_add_scalar(eps)?.try_pow(-0.5)?
    };
    let invvar = invstd.try_pow(2)?;
    let gamma_expanded = match gamma {
        Some(gamma) => per_channel(gamma)?,
        None => scalar_like(1.0, input)?,
    };
    // Without `gamma`, nothing depends on it.
    let gg_g = gg_g.filter(|_| gamma.is_some()).map(per_channel).transpose()?;

    // The gradient of the input that the first backward pass computes from a gradient of the output.
    let first_back_grad_input = |g_o: &Tensor| {
        let projection = sum(&g_o.try_mul(&input_sub_mu)?)?;
        let slope = input_sub_mu.try_mul(&invvar)?.try_mul(&projection)?;
        let centered = g_o.try_mul_scalar(m)?.try_sub(&sum(g_o)?)?.try_sub(&slope)?;
        invstd.try_div_scalar(m)?.try_mul(&centered)
    };

    let mut g_i = None;
    if let Some(gg_i) = gg_i.filter(|_| training) {
        let cube = invstd.try_pow(3)?;
        let g_o_inmu_sum = sum(&g_o.try_mul(&input_sub_mu)?)?;
        let g_o_sum = sum(g_o)?;
        let gg_i_sum = sum(gg_i)?;
        let gg_i_inmu_sum = sum(&gg_i.try_mul(&input_sub_mu)?)?;
        let all_sub = gg_i_sum
            .try_mul(&g_o_sum)?
            .try_div_scalar(m)?
            .try_sub(&sum(&g_o.try_mul(gg_i)?)?)?
            .try_add(
                &invvar.try_mul(&g_o_inmu_sum)?.try_mul(&gg_i_inmu_sum)?.try_mul_scalar(3.0 / m)?,
            )?;
        // What an element adds because the mean and the variance depend on it.
        let term = |weight: &Tensor, tensor: &Tensor, sum: &Tensor| {
            let factor = weight.try_mul(&cube)?.try_div_scalar(m)?;
            factor.try_mul(&sum.try_div_scalar(m)?.try_sub(tensor)?)
        };
        let g_i_0t = input_sub_mu.try_mul(&cube)?.try_mul(&all_sub)?.try_div_scalar(m)?;
        let g_i_1t = term(&gg_i_inmu_sum, g_o, &g_o_sum)?;
        let g_i_2t = term(&g_o_inmu_sum, gg_i, &gg_i_sum)?;
        g_i = Some(gamma_expanded.try_mul(&g_i_0t.try_add(&g_i_1t)?.try_add(&g_i_2t)?)?);
    }
    if let Some(gg_g) = &gg_g {
        let slope = if training { first_back_grad_input(g_o)? } else { invstd.try_mul(g_o)? };
        g_i = add(g_i, gg_g.try_mul(&slope)?)?;
    }

    let g_g = match gg_i.filter(|_| gamma.is_some()) {
        Some(gg_i) if training => {
            Some(sum_exclude_dim1(&gg_i.try_mul(&first_back_grad_input(g_o)?)?, false)?)
        }
        Some(gg_i) => Some(sum_exclude_dim1(&gg_i.try_mul(g_o)?.try_mul(&invstd)?, false)?),
        None => None,
    };

    let mut gg_o = None;
    if let Some(gg_i) = gg_i {
        let slope = if training { first_back_grad_input(gg_i)? } else { gg_i.try_mul(&invstd)? };
        gg_o = Some(slope.try_mul(&gamma_expanded)?);
    }
    if let Some(gg_g) = &gg_g {
        gg_o = add(gg_o, gg_g.try_mul(&input_sub_mu)?.try_mul(&invstd)?)?;
    }
    if let Some(gg_b) = gg_b {
        gg_o = add(gg_o, ops::expand::call(&per_channel(gg_b)?, &input.sizes(), false)?)?;
    }
    Ok((g_i, g_g, gg_o))
}

/// Adds two gradients of which either can be missing.
fn add_grads(a: Option<Tensor>, b: Option<Tensor>) -> Result<Option<Tensor>> {
    match (a, b) {
        (Some(a), Some(b)) => a.try_add(&b).map(Some),
        (a, b) => Ok(a.or(b)),
    }
}

/// The gradients of the input, the weight and the gradient of the output, from those of the three
/// results of `native_layer_norm_backward`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_double_backward(
    input: &Tensor,
    gamma: Option<&Tensor>,
    gg_i: Option<&Tensor>,
    gg_g: Option<&Tensor>,
    gg_b: Option<&Tensor>,
    g_o: &Tensor,
    save_mean: &Tensor,
    save_invstd: &Tensor,
    normalized_shape: &[i64],
    _output_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let shape = input.sizes();
    let axis = shape.len() - normalized_shape.len();
    let m: i64 = shape[..axis].iter().product();
    let n: i64 = shape[axis..].iter().product();
    let length = n as f64;
    let rows = |x: &Tensor| ops::reshape::call(x, &[m, n]);
    let statistic = |x: &Tensor| ops::reshape::call(x, &[m, 1])?.try_to(input.dtype());
    let parameter = |x: Option<&Tensor>| x.map(|x| ops::reshape::call(x, &[1, n])).transpose();
    let sum = |x: &Tensor| sum_dims(x, &[1], true);

    let g_o = rows(g_o)?;
    let gg_i = gg_i.map(rows).transpose()?;
    let weight = parameter(gamma)?;
    // Without a weight, there is no gradient of one.
    let (gg_g, gg_b) = (parameter(gg_g.filter(|_| gamma.is_some()))?, parameter(gg_b)?);
    let weighted = |x: &Tensor| match &weight {
        Some(weight) => x.try_mul(weight),
        None => Ok(x.shallow_clone()),
    };
    let centered = rows(input)?.try_sub(&statistic(save_mean)?)?;
    let invstd = statistic(save_invstd)?;
    let normal = centered.try_mul(&invstd)?;

    // The original writes the same sums with `centered` and powers of the inverse deviation.
    let mut g_i = None;
    if let Some(gg_i) = &gg_i {
        let gxhat = weighted(&g_o)?;
        let gxhat_normal = sum(&gxhat.try_mul(&normal)?)?;
        let ggi_normal = sum(&gg_i.try_mul(&normal)?)?;
        let (gxhat_mean, ggi_mean) =
            (sum(&gxhat)?.try_div_scalar(length)?, sum(gg_i)?.try_div_scalar(length)?);
        let both = gxhat_mean
            .try_mul(&ggi_mean)?
            .try_mul_scalar(length)?
            .try_sub(&sum(&gg_i.try_mul(&gxhat)?)?)?
            .try_add(&gxhat_normal.try_mul(&ggi_normal)?.try_mul_scalar(3.0 / length)?)?;
        let first = normal.try_mul(&both)?;
        let second = ggi_normal.try_mul(&gxhat_mean.try_sub(&gxhat)?)?;
        let third = gxhat_normal.try_mul(&ggi_mean.try_sub(gg_i)?)?;
        let scale = invstd.try_mul(&invstd)?.try_div_scalar(length)?;
        g_i = Some(first.try_add(&second)?.try_add(&third)?.try_mul(&scale)?);
    }
    // The first derivative with respect to the input, for a weight of 1.
    let derivative = |g: &Tensor| {
        let along = sum(&g.try_mul(&normal)?)?.try_div_scalar(length)?;
        let rest = g.try_sub(&sum(g)?.try_div_scalar(length)?)?;
        rest.try_sub(&normal.try_mul(&along)?)?.try_mul(&invstd)
    };
    if let Some(gg_g) = &gg_g {
        g_i = add_grads(g_i, Some(derivative(&g_o.try_mul(gg_g)?)?))?;
    }

    let mut g_g = None;
    let mut gg_o = None;
    if let Some(gg_i) = &gg_i {
        let ggi_derivative = derivative(gg_i)?;
        if let Some(gamma) = gamma {
            let sum = sum_dims(&g_o.try_mul(&ggi_derivative)?, &[0], false)?;
            g_g = Some(ops::reshape::call(&sum, &gamma.sizes())?);
        }
        gg_o = Some(weighted(&ggi_derivative)?);
    }
    if let Some(gg_g) = &gg_g {
        gg_o = add_grads(gg_o, Some(gg_g.try_mul(&normal)?))?;
    }
    gg_o = add_grads(gg_o, gg_b)?;
    let gg_o = gg_o.map(|x| ops::reshape::call(&ops::expand::call(&x, &[m, n], false)?, &shape));
    let g_i = g_i.map(|x| ops::reshape::call(&x, &shape));
    Ok((g_i.transpose()?, g_g, gg_o.transpose()?))
}

/// The first derivative in a form that can be differentiated again.
#[allow(clippy::too_many_arguments)]
pub fn infinitely_differentiable_native_group_norm_backward(
    dy: Option<&Tensor>,
    dmean: Option<&Tensor>,
    drstd: Option<&Tensor>,
    x: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
    gamma: Option<&Tensor>,
    n: i64,
    c: i64,
    hxw: i64,
    group: i64,
    _eps: f64,
    grad_input_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let channels = c / group;
    let length = (channels * hxw) as f64;
    let sizes = x.sizes();
    let rows = |x: &Tensor| ops::reshape::call(x, &[n, group, channels, hxw]);
    let statistic = |x: &Tensor| ops::reshape::call(x, &[n, group, 1, 1]);
    let centered = rows(x)?.try_sub(&statistic(mean)?)?;
    let rstd = statistic(rstd)?;
    let normal = centered.try_mul(&rstd)?;
    let dy = dy.map(rows).transpose()?;
    let [needs_input, needs_gamma, needs_beta] = grad_input_mask;

    let mut dx = None;
    if needs_input && let Some(dy) = &dy {
        let slope = match gamma {
            Some(gamma) => dy.try_mul(&ops::reshape::call(gamma, &[1, group, channels, 1])?)?,
            None => dy.shallow_clone(),
        };
        let average = |x: &Tensor| sum_dims(x, &[2, 3], true)?.try_div_scalar(length);
        let along = average(&slope.try_mul(&normal)?)?;
        let rest = slope.try_sub(&average(&slope)?)?.try_sub(&normal.try_mul(&along)?)?;
        dx = Some(rest.try_mul(&rstd)?);
    }
    if needs_input && let (Some(dmean), Some(drstd)) = (dmean, drstd) {
        // The gradient of the inverse deviation, as one of the variance and then of the input.
        let cube = rstd.try_mul(&rstd)?.try_mul(&rstd)?;
        let dvar = cube.try_mul(&statistic(drstd)?)?.try_mul_scalar(-0.5)?;
        let from_variance = dvar.try_mul_scalar(2.0 / length)?.try_mul(&centered)?;
        let from_mean = statistic(dmean)?.try_div_scalar(length)?;
        dx = add_grads(dx, Some(from_variance.try_add(&from_mean)?))?;
    }
    let dx = dx.map(|dx| ops::reshape::call(&dx, &sizes)).transpose()?;

    // Adds the elements of each channel, then multiplies by a factor of its row, and adds the batch.
    let per_channel = |x: &Tensor, factor: Option<&Tensor>| {
        let mut sum = sum_dims(x, &[3], true)?;
        if let Some(factor) = factor {
            sum = sum.try_mul(factor)?;
        }
        let shape = gamma.map_or(DimVector::from_elem(c, 1), |gamma| gamma.sizes());
        ops::reshape::call(&sum_dims(&sum, &[0], false)?, &shape)
    };
    let (mut dgamma, mut dbeta) = (None, None);
    if let Some(dy) = &dy {
        if needs_gamma {
            dgamma = Some(per_channel(&dy.try_mul(&centered)?, Some(&rstd))?);
        }
        if needs_beta {
            dbeta = Some(per_channel(dy, None)?);
        }
    }
    Ok((dx, dgamma, dbeta))
}

// ---------------------------------------------------------------------------------------------------
// Attention

/// `_scaled_dot_product_efficient_attention_backward` in a form that can be differentiated again. The
/// original has none, because it does not use that operator on `mps`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn infinitely_differentiable_attention_backward(
    grad: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_bias: &Tensor,
    grad_input_mask: [bool; 4],
    is_causal: bool,
    scale: Option<f64>,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let transposed = |x: &Tensor| ops::transpose::call(x, -2, -1);
    let scale = scale.unwrap_or(1.0 / (query.try_size(-1)? as f64).sqrt());
    let mask = (attn_bias.numel() > 0).then_some(attn_bias);
    let scores = ops::_scaled_dot_product_attention_math::call(
        query,
        key,
        value,
        mask,
        0.0,
        is_causal,
        None,
        Some(scale),
        false,
    )?
    .1;
    // The gradient of the probabilities, and then of the products of the query and the key.
    let slope = grad.try_matmul(&transposed(value)?)?;
    let mean = sum_dims(&slope.try_mul(&scores)?, &[-1], true)?;
    let slope = slope.try_sub(&mean)?.try_mul(&scores)?;
    let [needs_query, needs_key, needs_value, needs_bias] = grad_input_mask;
    let scaled =
        if needs_query || needs_key { slope.try_mul_scalar(scale)? } else { slope.shallow_clone() };
    let query_grad = needs_query.then(|| scaled.try_matmul(key));
    let key_grad = needs_key.then(|| transposed(&scaled)?.try_matmul(query));
    let value_grad = needs_value.then(|| transposed(&scores)?.try_matmul(grad));
    let bias_grad = needs_bias.then(|| torch2rust_aten::sum_to(&slope, &attn_bias.sizes()));
    Ok((
        query_grad.transpose()?,
        key_grad.transpose()?,
        value_grad.transpose()?,
        bias_grad.transpose()?,
    ))
}

// ---------------------------------------------------------------------------------------------------
// Embedding

pub fn embedding_dense_double_backward(
    grad: &Tensor,
    indices: &Tensor,
    padding_idx: i64,
) -> Result<Tensor> {
    // The first derivative has taken the frequency into account already.
    let gg_weight = ops::index_select::call(grad, 0, &ops::reshape::call(indices, &[-1])?)?;
    if padding_idx >= 0 {
        let is_padding = ops::reshape::call(&indices.try_eq_scalar(padding_idx)?, &[-1, 1])?;
        ops::masked_fill__scalar::call(&gg_weight, &is_padding, Scalar::Long(0))?;
    }
    let mut size = indices.sizes();
    size.push(-1);
    ops::view::call(&gg_weight, &size)
}
