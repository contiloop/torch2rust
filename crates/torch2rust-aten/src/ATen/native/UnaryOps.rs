// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/UnaryOps.h (missing: kernels of unselected operators)
//   partial aten/src/ATen/native/UnaryOps.cpp (missing: operators outside selection.rs)

//! Elementwise operators with one input.

use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{
    Result, Scalar, ScalarType, TensorOptions, torch_check, torch_check_not_implemented,
};

/// The shape function of the operators that compute in floating point, such as `exp`.
pub fn unary_float_op_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
) -> Result<TensorIterator> {
    TensorIteratorConfig::unary_float_op(outputs.maybe_get_output(0), self_)
        .build_structured(outputs)
}

/// The shape function of the operators that keep the type, such as `round`.
pub fn unary_op_shape(outputs: &mut StructuredOutputs, self_: &Tensor) -> Result<TensorIterator> {
    TensorIteratorConfig::unary_op(outputs.maybe_get_output(0), self_).build_structured(outputs)
}

/// Like [`unary_op_shape`], for `ceil`, `floor` and `sign`.
pub fn unary_real_op_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
) -> Result<TensorIterator> {
    torch_check_not_implemented!(
        !self_.is_complex(),
        "ceil, floor and sign are not supported for complex inputs"
    );
    unary_op_shape(outputs, self_)
}

pub fn round_decimals_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _decimals: i64,
) -> Result<TensorIterator> {
    unary_op_shape(outputs, self_)
}

pub fn neg_shape(outputs: &mut StructuredOutputs, self_: &Tensor) -> Result<TensorIterator> {
    torch_check!(
        self_.dtype() != ScalarType::Bool,
        "Negation, the `-` operator, on a bool tensor is not supported. If you are trying to invert \
         a mask, use the `~` or `logical_not()` operator instead."
    );
    unary_op_shape(outputs, self_)
}

/// Runs the kernel of `ceil`, `floor` or `round`, which change no integer.
pub fn integer_no_op_out(
    iter: &mut TensorIterator,
    self_: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    if self_.dtype().is_integral_type(false) {
        ops::copy_::call(out, self_, false)?;
        return Ok(());
    }
    kernel(iter)
}

pub fn abs(self_: &Tensor) -> Result<Tensor> {
    let out = empty_out(TensorOptions {
        dtype_opt: Some(self_.dtype().to_real_value_type()),
        ..self_.options()
    })?;
    ops::abs_out::call(self_, &out)
}

pub fn abs_(self_: &Tensor) -> Result<Tensor> {
    torch_check!(!self_.is_complex(), "In-place abs is not supported for complex tensors.");
    ops::abs_out::call(self_, self_)
}

/// `abs.out` with the kernel of a backend.
pub fn abs_out(
    self_: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    if self_.is_complex() {
        return real_output(self_, out, kernel);
    }
    TensorIteratorConfig::unary_op(Some(out), self_).build()?.run(kernel)?;
    Ok(out.shallow_clone())
}

pub fn square(self_: &Tensor) -> Result<Tensor> {
    ops::pow::call(self_, Scalar::Long(2))
}

pub fn square_(self_: &Tensor) -> Result<Tensor> {
    ops::pow__scalar::call(self_, Scalar::Long(2))
}

pub fn square_out(self_: &Tensor, out: &Tensor) -> Result<Tensor> {
    ops::pow_tensor_scalar_out::call(self_, Scalar::Long(2), out)
}

pub fn logical_not(self_: &Tensor) -> Result<Tensor> {
    let options = TensorOptions { dtype_opt: Some(ScalarType::Bool), ..self_.options() };
    ops::logical_not_out::call(self_, &empty_out(options)?)
}

pub fn logical_not_(self_: &Tensor) -> Result<Tensor> {
    ops::logical_not_out::call(self_, self_)
}

/// `logical_not.out` with the kernel of a backend. Input and output can have different types.
pub fn logical_not_out(
    self_: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    TensorIteratorConfig::new()
        .check_all_same_dtype(false)
        .add_output(out)
        .add_const_input(self_)
        .build()?
        .run(kernel)?;
    Ok(out.shallow_clone())
}

/// Real numbers are their own conjugates.
pub fn conj(self_: &Tensor) -> Result<Tensor> {
    if self_.is_complex() { ops::_conj::call(self_) } else { Ok(self_.shallow_clone()) }
}

pub fn _conj(self_: &Tensor) -> Result<Tensor> {
    let result = ops::alias::call(self_)?;
    result.as_impl().update_meta(|meta| meta.set_conj(!meta.is_conj()))?;
    Ok(result)
}

/// An output without elements, which the `out` variant gives its shape.
pub(crate) fn empty_out(options: TensorOptions) -> Result<Tensor> {
    let TensorOptions { dtype_opt: dtype, layout_opt: layout, device_opt: device, .. } = options;
    ops::empty::call(&[0], dtype, layout, device, None, None)
}

pub fn _neg_view(x: &Tensor) -> Result<Tensor> {
    let view = ops::alias::call(x)?;
    view.as_impl().update_meta(|meta| meta.set_neg(!meta.is_neg()));
    Ok(view)
}

pub fn real(x: &Tensor) -> Result<Tensor> {
    if !x.is_complex() {
        return Ok(x.shallow_clone());
    }
    let physical = if x.is_conj() { ops::_conj::call(x)? } else { x.shallow_clone() };
    ops::select::call(&ops::view_as_real::call(&physical)?, -1, 0)
}

pub fn imag(x: &Tensor) -> Result<Tensor> {
    torch_check!(x.is_complex(), "imag is not implemented for tensors with non-complex dtypes.");
    let components = if x.is_conj() {
        ops::_neg_view::call(&ops::view_as_real::call(&ops::_conj::call(x)?)?)?
    } else {
        ops::view_as_real::call(x)?
    };
    ops::select::call(&components, -1, 1)
}

pub fn resolve_conj(x: &Tensor) -> Result<Tensor> {
    if x.is_conj() { ops::clone::call(x, None) } else { Ok(x.shallow_clone()) }
}

pub fn resolve_neg(x: &Tensor) -> Result<Tensor> {
    if x.is_neg() { ops::clone::call(x, None) } else { Ok(x.shallow_clone()) }
}

pub fn isreal(x: &Tensor) -> Result<Tensor> {
    if x.is_complex() {
        ops::imag::call(x)?.try_eq_scalar(0)
    } else {
        ops::ones_like::call(x, Some(ScalarType::Bool), None, None, None, None)
    }
}

fn real_output(
    x: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let dtype = if x.dtype().is_integral_type(true) {
        torch2rust_c10::get_default_dtype()
    } else {
        x.dtype().to_real_value_type()
    };
    torch_check!(
        torch2rust_c10::can_cast(dtype, out.dtype()),
        "result cannot be cast to the output type"
    );
    let tmp;
    let dest = if out.dtype() == dtype {
        out
    } else {
        tmp = empty_out(TensorOptions { dtype_opt: Some(dtype), ..x.options() })?;
        &tmp
    };
    TensorIteratorConfig::new()
        .check_all_same_dtype(false)
        .add_output(dest)
        .add_const_input(x)
        .build()?
        .run(kernel)?;
    if !dest.is_same(out) {
        crate::native::resize::resize_output(out, &dest.sizes())?;
        ops::copy_::call(out, dest, false)?;
    }
    Ok(out.shallow_clone())
}

pub fn angle(x: &Tensor) -> Result<Tensor> {
    let dtype = if x.dtype().is_integral_type(true) {
        torch2rust_c10::get_default_dtype()
    } else {
        x.dtype().to_real_value_type()
    };
    let out = empty_out(TensorOptions { dtype_opt: Some(dtype), ..x.options() })?;
    ops::angle_out::call(x, &out)
}

pub fn angle_out(
    x: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    if x.dtype().is_integral_type(true) {
        return real_output(&x.try_to(torch2rust_c10::get_default_dtype())?, out, kernel);
    }
    real_output(x, out, kernel)
}

pub fn conj_physical(x: &Tensor) -> Result<Tensor> {
    if x.is_complex() { ops::_conj_physical::call(x) } else { Ok(x.shallow_clone()) }
}

pub fn _conj_physical(x: &Tensor) -> Result<Tensor> {
    let resolved = resolve_neg(x)?;
    ops::clone::call(&conj(&resolved)?, None)
}

pub fn conj_physical_out(x: &Tensor, out: &Tensor) -> Result<Tensor> {
    crate::native::resize::resize_output(out, &x.sizes())?;
    ops::copy_::call(out, &conj(x)?, false)
}

pub fn positive(input: &Tensor) -> Result<Tensor> {
    torch_check!(
        input.dtype() != ScalarType::Bool,
        "The `+` operator, on a bool tensor is not supported."
    );
    Ok(input.shallow_clone())
}

pub fn angle_units(a: &Tensor, out: Option<&Tensor>, factor: f64) -> Result<Tensor> {
    torch_check!(!a.is_complex(), "angle conversion is not supported for complex tensors.");
    let b = crate::scalar_ops::wrapped_scalar_tensor_for(factor.into(), a)?;
    match out {
        Some(out) => ops::mul_out::call(a, &b, out),
        None => ops::mul::call(a, &b),
    }
}

pub fn special_ndtr(a: &Tensor) -> Result<Tensor> {
    a.try_mul_scalar(std::f64::consts::FRAC_1_SQRT_2)?
        .try_erf()?
        .try_add_scalar(1.0)?
        .try_mul_scalar(0.5)
}
pub fn special_ndtr_out(a: &Tensor, out: &Tensor) -> Result<Tensor> {
    torch_check!(a.device() == out.device(), "Expected all tensors to be on the same device");
    let value = special_ndtr(a)?;
    torch_check!(
        torch2rust_c10::can_cast(value.dtype(), out.dtype()),
        "result type {} can't be cast to the desired output type {}",
        value.dtype(),
        out.dtype()
    );
    super::resize::resize_output(out, &value.sizes())?;
    ops::copy_::call(out, &value, false)
}

pub fn nan_to_num(
    a: &Tensor,
    nan: Option<f64>,
    pos: Option<f64>,
    neg: Option<f64>,
) -> Result<Tensor> {
    let out = ops::empty_like::call(a, None, None, None, None, None)?;
    ops::nan_to_num_out::call(a, nan, pos, neg, &out)
}

pub fn nan_to_num_out(
    a: &Tensor,
    nan: Option<f64>,
    pos: Option<f64>,
    neg: Option<f64>,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator, [f64; 3]) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(a.dtype() == out.dtype(), "nan_to_num: dtype of out should be same as input");
    if a.dtype().is_integral_type(true) {
        super::resize::resize_output(out, &a.sizes())?;
        return ops::copy_::call(out, a, false);
    }
    if a.is_complex() {
        torch_check_not_implemented!(!a.device().is_mps(), "nan_to_num for complex on mps");
        super::resize::resize_output(out, &a.sizes())?;
        // Replace each component independently, including through conjugate views.
        ops::nan_to_num_out::call(&a.try_real()?, nan, pos, neg, &out.try_real()?)?;
        ops::nan_to_num_out::call(&a.try_imag()?, nan, pos, neg, &out.try_imag()?)?;
    } else {
        let (_, limit) = a.dtype().float_limits().ok_or_else(|| {
            torch2rust_c10::torch_error!(NotImplemented, "nan_to_num for {}", a.dtype())
        })?;
        let values = [nan.unwrap_or(0.), pos.unwrap_or(limit), neg.unwrap_or(-limit)];
        TensorIteratorConfig::unary_op(Some(out), a).build()?.run(|it| kernel(it, values))?;
    }
    Ok(out.shallow_clone())
}

pub fn logit(a: &Tensor, eps: Option<f64>) -> Result<Tensor> {
    let mut options = a.options();
    if a.dtype().is_integral_type(true) {
        options.dtype_opt = Some(torch2rust_c10::get_default_dtype());
    }
    ops::logit_out::call(a, eps, &empty_out(options)?)
}
pub fn logit_out(
    a: &Tensor,
    eps: Option<f64>,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator, Option<f64>) -> Result<()>,
) -> Result<Tensor> {
    TensorIteratorConfig::unary_float_op(Some(out), a).build()?.run(|it| kernel(it, eps))?;
    Ok(out.shallow_clone())
}

pub fn polygamma_shape(o: &mut StructuredOutputs, n: i64, a: &Tensor) -> Result<TensorIterator> {
    torch_check!(n >= 0, "polygamma(n, x) does not support negative n.");
    unary_float_op_shape(o, a)
}
pub fn mvlgamma_args(a: &Tensor, p: i64) -> Result<Tensor> {
    torch_check!(p >= 1, "p has to be greater than or equal to 1");
    torch_check!(a.dtype() != ScalarType::Bool, "The input tensor may not be a boolean tensor.");
    let dtype = if a.dtype().is_integral_type(true) {
        torch2rust_c10::get_default_dtype()
    } else {
        a.dtype()
    };
    let shifts = ops::arange_start_step::call(
        (0.5 - 0.5 * p as f64).into(),
        0.5.into(),
        0.5.into(),
        Some(dtype),
        None,
        Some(a.device()),
        None,
    )?;
    shifts.try_add(&a.try_unsqueeze(-1)?)
}
pub fn mvlgamma(a: &Tensor, p: i64) -> Result<Tensor> {
    let terms = ops::lgamma::call(&mvlgamma_args(a, p)?)?;
    let sum = ops::sum_dim_intlist::call(&terms, Some(&[-1]), false, None)?;
    sum.try_add_scalar((p as f64) * (p - 1) as f64 * std::f64::consts::PI.ln() * 0.25)
}
pub fn mvlgamma_out(a: &Tensor, p: i64, out: &Tensor) -> Result<Tensor> {
    torch_check!(a.device() == out.device(), "Expected tensors to be on the same device");
    let value = mvlgamma(a, p)?;
    torch_check!(
        torch2rust_c10::can_cast(value.dtype(), out.dtype()),
        "mvlgamma result cannot be cast to {}",
        out.dtype()
    );
    super::resize::resize_output(out, &value.sizes())?;
    ops::copy_::call(out, &value, false)
}

pub fn frexp(x: &Tensor) -> Result<(Tensor, Tensor)> {
    let m = ops::empty_like::call(x, None, None, None, None, None)?;
    let e = ops::empty_like::call(x, Some(ScalarType::Int), None, None, None, None)?;
    ops::frexp_tensor_out::call(x, &m, &e)
}

pub fn frexp_out(x: &Tensor, m: &Tensor, e: &Tensor) -> Result<(Tensor, Tensor)> {
    torch_check!(x.is_floating_point(), "torch.frexp() only supports floating-point dtypes");
    torch_check!(
        m.dtype() == x.dtype(),
        "torch.frexp() expects mantissa to have dtype {}",
        x.dtype()
    );
    torch_check!(e.dtype() == ScalarType::Int, "torch.frexp() expects exponent to have int dtype");
    // A correctly sized output takes precedence over the input when choosing
    // the dimension order for the other output.
    TensorIteratorConfig::new()
        .add_output(m)
        .add_output(e)
        .add_const_input(x)
        .check_all_same_dtype(false)
        .build()?;
    if !x.is_meta() {
        // Normalize subnormals before extracting the binary exponent. Half
        // and bfloat16 inputs widen exactly to float32 on both GPU targets.
        let (real, integer, shift, mask, bias, scale, min) = if x.dtype() == ScalarType::Double {
            (
                ScalarType::Double,
                ScalarType::Long,
                52i64,
                2047i64,
                1022i64,
                54i32,
                f64::MIN_POSITIVE,
            )
        } else {
            (ScalarType::Float, ScalarType::Int, 23, 255, 126, 24, f64::from(f32::MIN_POSITIVE))
        };
        let x = ops::to_dtype::call(&x.try_resolve_neg()?, real, false, false, None)?;
        let sub = x.try_abs()?.try_lt_scalar(min)?;
        let normalized = ops::where_self::call(&sub, &x.try_mul_scalar(2f64.powi(scale))?, &x)?;
        let bits = normalized.try_view_dtype(integer)?;
        let field =
            bits.try_bitwise_right_shift_tensor_scalar(shift)?.try_bitwise_and_scalar(mask)?;
        let finite = field.try_ne_scalar(mask)?.try_logical_and(&field.try_ne_scalar(0)?)?;
        let exp = field.try_sub_scalar(bias)?.try_sub(&sub.try_mul_scalar(scale)?)?;
        let exp = ops::where_scalarother::call(&finite, &exp, 0.into())?;
        let fraction = bits
            .try_bitwise_and_scalar(!(mask << shift))?
            .try_bitwise_or_scalar(bias << shift)?
            .try_view_dtype(real)?;
        let fraction = ops::where_self::call(&finite, &fraction, &x)?;
        ops::copy_::call(m, &fraction, false)?;
        ops::copy_::call(e, &exp, false)?;
    }
    Ok((m.shallow_clone(), e.shallow_clone()))
}
