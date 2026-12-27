// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/BinaryOps.h
//   partial aten/src/ATen/native/BinaryOps.cpp (missing: operators outside selection.rs, zero tensors)

//! Elementwise operators with two inputs: arithmetic, comparison and logic.

use crate::native::unary_ops::empty_out;
use crate::scalar_ops::wrapped_scalar_tensor_for;
use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{Result, Scalar, ScalarType, TensorOptions, torch_check};

pub fn alpha_check(dtype: ScalarType, alpha: Scalar) -> Result<()> {
    torch_check!(
        !alpha.is_boolean() || dtype == ScalarType::Bool,
        "Boolean alpha only supported for Boolean results."
    );
    torch_check!(
        dtype.is_floating_type() || dtype.is_complex_type() || alpha.is_integral(true),
        "For integral input tensors, argument alpha must not be a floating point number."
    );
    torch_check!(
        dtype.is_complex_type() || !alpha.is_complex(),
        "For non-complex input tensors, argument alpha must not be a complex number."
    );
    Ok(())
}

pub fn sub_check(self_: &Tensor, other: &Tensor) -> Result<()> {
    let is_bool = [self_, other].map(|tensor| tensor.dtype() == ScalarType::Bool);
    torch_check!(
        is_bool != [true, true],
        "Subtraction, the `-` operator, with two bool tensors is not supported. Use the `^` or \
         `logical_xor()` operator instead."
    );
    torch_check!(
        is_bool == [false, false],
        "Subtraction, the `-` operator, with a bool tensor is not supported. If you are trying to \
         invert a mask, use the `~` or `logical_not()` operator instead."
    );
    Ok(())
}

/// The shape function of the operators that compute in the common type, such as `mul`.
pub fn binary_op_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
) -> Result<TensorIterator> {
    TensorIteratorConfig::binary_op(outputs.maybe_get_output(0), self_, other)
        .build_structured(outputs)
}

/// The shape function of `div`.
pub fn binary_float_op_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
) -> Result<TensorIterator> {
    TensorIteratorConfig::binary_float_op(outputs.maybe_get_output(0), self_, other)
        .build_structured(outputs)
}

pub fn add_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
    alpha: Scalar,
) -> Result<TensorIterator> {
    let iter = binary_op_shape(outputs, self_, other)?;
    // The type that the kernel writes. Without memory, that is the type of a given output.
    alpha_check(iter.dtype(0), alpha)?;
    Ok(iter)
}

pub fn sub_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
    alpha: Scalar,
) -> Result<TensorIterator> {
    sub_check(self_, other)?;
    add_shape(outputs, self_, other, alpha)
}

/// How `div` rounds. The kernel of `div.out_mode` converts its argument with this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundingMode {
    /// A division of real numbers.
    True,
    Trunc,
    Floor,
}

impl RoundingMode {
    pub fn parse(mode: Option<&str>) -> Result<RoundingMode> {
        Ok(match mode {
            None => RoundingMode::True,
            Some("trunc") => RoundingMode::Trunc,
            Some("floor") => RoundingMode::Floor,
            Some(other) => {
                torch_check!(
                    false,
                    "div expected rounding_mode to be one of None, 'trunc', or 'floor' but found \
                     '{other}'"
                );
                RoundingMode::True
            }
        })
    }
}

pub fn div_true_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
) -> Result<TensorIterator> {
    torch_check!(
        !(self_.device().is_mps()
            && self_.dtype().is_barebones_unsigned_type()
            && self_.dtype() == other.dtype()),
        "div does not support {} on mps",
        self_.dtype()
    );
    binary_float_op_shape(outputs, self_, other)
}

pub fn div_mode_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
    rounding_mode: Option<&str>,
) -> Result<TensorIterator> {
    match RoundingMode::parse(rounding_mode)? {
        RoundingMode::True => div_true_shape(outputs, self_, other),
        RoundingMode::Trunc | RoundingMode::Floor => binary_op_shape(outputs, self_, other),
    }
}

/// The shape function of the comparisons of two tensors.
pub fn comparison_op_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: &Tensor,
) -> Result<TensorIterator> {
    TensorIteratorConfig::comparison_op(outputs.maybe_get_output(0), self_, other)
        .build_structured(outputs)
}

/// The shape function of the comparisons with a number, which is the second input of the iterator.
pub fn comparison_scalar_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    other: Scalar,
) -> Result<TensorIterator> {
    comparison_op_shape(outputs, self_, &wrapped_scalar_tensor_for(other, self_)?)
}

/// Defines the variants whose second input is a number.
macro_rules! with_scalar {
    ($($name:ident($($argument:ident: $ty:ty),*) => $op:ident, $inplace:ident => $op_:ident;)*) => { $(
        pub fn $name(self_: &Tensor, other: Scalar, $($argument: $ty),*) -> Result<Tensor> {
            ops::$op::call(self_, &wrapped_scalar_tensor_for(other, self_)?, $($argument),*)
        }

        pub fn $inplace(self_: &Tensor, other: Scalar, $($argument: $ty),*) -> Result<Tensor> {
            ops::$op_::call(self_, &wrapped_scalar_tensor_for(other, self_)?, $($argument),*)
        }
    )* };
}

with_scalar! {
    add_scalar(alpha: Scalar) => add, add__scalar => add_;
    sub_scalar(alpha: Scalar) => sub, sub__scalar => sub_;
    div_scalar() => div, div__scalar => div_;
    div_scalar_mode(rounding_mode: Option<&str>) => div_tensor_mode, div__scalar_mode => div__tensor_mode;
}

pub fn mul_scalar(self_: &Tensor, other: Scalar) -> Result<Tensor> {
    ops::mul::call(self_, &wrapped_scalar_tensor_for(other, self_)?)
}

pub fn mul__scalar(self_: &Tensor, other: Scalar) -> Result<Tensor> {
    let scalar = wrapped_scalar_tensor_for(other, self_)?;
    // BinaryOps.cpp passes the wrapped number first in mul_.Scalar. Only
    // the second operand can use the unrounded scalar in the CPU kernel.
    if self_.is_cpu() && self_.dtype().is_reduced_floating_type() {
        ops::mul_out::call(&scalar, self_, self_)
    } else {
        ops::mul_::call(self_, &scalar)
    }
}

/// `logical_and.out` or `logical_or.out` with the kernel of a backend. It writes `bool`, or the
/// common type if the output has another one, and reads the common type.
pub fn comparison_op_out(
    self_: &Tensor,
    other: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    TensorIteratorConfig::comparison_op(Some(out), self_, other).build()?.run(kernel)?;
    Ok(out.shallow_clone())
}

fn bool_out(self_: &Tensor) -> Result<Tensor> {
    empty_out(TensorOptions { dtype_opt: Some(ScalarType::Bool), ..self_.options() })
}

pub fn logical_and(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::logical_and_out::call(self_, other, &bool_out(self_)?)
}

pub fn logical_and_(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::logical_and_out::call(self_, other, self_)
}

pub fn logical_or(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::logical_or_out::call(self_, other, &bool_out(self_)?)
}

pub fn logical_or_(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::logical_or_out::call(self_, other, self_)
}

pub fn max_other(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::maximum::call(self_, other)
}

pub fn max_out(self_: &Tensor, other: &Tensor, out: &Tensor) -> Result<Tensor> {
    ops::maximum_out::call(self_, other, out)
}

pub fn min_other(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::minimum::call(self_, other)
}

pub fn min_out(self_: &Tensor, other: &Tensor, out: &Tensor) -> Result<Tensor> {
    ops::minimum_out::call(self_, other, out)
}

pub fn extrema_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    b: &Tensor,
) -> Result<TensorIterator> {
    torch_check!(
        !a.is_complex() && !b.is_complex(),
        "maximum and minimum do not support complex tensors"
    );
    binary_op_shape(outputs, a, b)
}

with_scalar! {
    floor_divide_scalar() => floor_divide, floor_divide__scalar => floor_divide_;
    remainder_scalar() => remainder, remainder__scalar => remainder_;
    fmod_scalar() => fmod, fmod__scalar => fmod_;
}

pub fn remainder_scalar_tensor(a: Scalar, b: &Tensor) -> Result<Tensor> {
    ops::remainder::call(&wrapped_scalar_tensor_for(a, b)?, b)
}

pub fn rsub_scalar(a: &Tensor, b: Scalar, alpha: Scalar) -> Result<Tensor> {
    ops::rsub::call(a, &wrapped_scalar_tensor_for(b, a)?, alpha)
}

pub fn rsub(a: &Tensor, b: &Tensor, alpha: Scalar) -> Result<Tensor> {
    ops::sub::call(b, a, alpha)
}

pub fn floor_divide(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::div_tensor_mode::call(a, b, Some("floor"))
}

pub fn floor_divide_(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::div__tensor_mode::call(a, b, Some("floor"))
}

pub fn floor_divide_out(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<Tensor> {
    ops::div_out_mode::call(a, b, Some("floor"), out)
}

pub fn logical_xor(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::logical_xor_out::call(self_, other, &bool_out(self_)?)
}

pub fn logical_xor_(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::logical_xor_out::call(self_, other, self_)
}

with_scalar! {
    bitwise_and_scalar() => bitwise_and, bitwise_and__scalar => bitwise_and_;
    bitwise_or_scalar() => bitwise_or, bitwise_or__scalar => bitwise_or_;
    bitwise_xor_scalar() => bitwise_xor, bitwise_xor__scalar => bitwise_xor_;
    bitwise_left_shift_tensor_scalar() => bitwise_left_shift, bitwise_left_shift__tensor_scalar => bitwise_left_shift_;
    bitwise_right_shift_tensor_scalar() => bitwise_right_shift, bitwise_right_shift__tensor_scalar => bitwise_right_shift_;
}

pub fn heaviside_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    b: &Tensor,
) -> Result<TensorIterator> {
    let out = outputs.maybe_get_output(0);
    torch_check!(
        !a.is_complex() && !b.is_complex() && out.is_none_or(|x| !x.is_complex()),
        "heaviside is not yet implemented for complex tensors."
    );
    torch_check!(
        a.dtype() == b.dtype() && out.is_none_or(|x| x.dtype() == a.dtype()),
        "heaviside is not yet implemented for tensors with different dtypes."
    );
    binary_op_shape(outputs, a, b)
}

pub fn ldexp(a: &Tensor, b: &Tensor, out: Option<&Tensor>) -> Result<Tensor> {
    if a.is_floating_point() && b.dtype().is_integral_type(true) {
        // A single pow(2, exponent) can overflow even when the scaled
        // mantissa is finite. Three normal factors cover the full range,
        // including the distance between the smallest subnormal and MAX.
        let (ty, integer, bias, shift) = if a.dtype() == ScalarType::Double {
            (ScalarType::Double, ScalarType::Long, 1023i64, 52i64)
        } else {
            (ScalarType::Float, ScalarType::Int, 127, 23)
        };
        let mut x = ops::to_dtype::call(a, ty, false, false, None)?;
        let mut n = ops::to_dtype::call(b, ScalarType::Int, false, false, None)?;
        for _ in 0..3 {
            let part = n.try_clamp_min(1 - bias)?.try_clamp_max(bias)?;
            n = n.try_sub(&part)?;
            let encoded =
                ops::to_dtype::call(&part.try_add_scalar(bias)?, integer, false, false, None)?;
            let factor = encoded.try_bitwise_left_shift_tensor_scalar(shift)?.try_view_dtype(ty)?;
            x = x.try_mul(&factor)?;
        }
        let x = ops::to_dtype::call(&x, a.dtype(), false, false, None)?;
        if let Some(out) = out {
            torch_check!(
                !out.dtype().is_integral_type(true),
                "ldexp can't be cast to the desired output type {}",
                out.dtype()
            );
            super::resize::resize_output(out, &x.sizes())?;
            return ops::copy_::call(out, &x, false);
        }
        return Ok(x);
    }
    let x = if a.dtype().is_integral_type(true) || a.dtype() == ScalarType::Float {
        ops::pow_scalar::call(2.0.into(), b)?
    } else {
        let two = ops::full::call(&[], 2.0.into(), Some(a.dtype()), None, Some(a.device()), None)?;
        ops::pow_tensor_tensor::call(&two, b)?
    };
    match out {
        None => ops::mul::call(a, &x),
        Some(out) => ops::mul_out::call(a, &x, out),
    }
}

pub fn add_relu(x: &Tensor, other: &Tensor, alpha: Scalar) -> Result<Tensor> {
    let max: Scalar = match x.dtype() {
        ScalarType::Char => i64::from(i8::MAX).into(),
        ScalarType::Short => i64::from(i16::MAX).into(),
        ScalarType::Int => i64::from(i32::MAX).into(),
        ScalarType::Long => i64::MAX.into(),
        ScalarType::Float => f64::from(f32::MAX).into(),
        ScalarType::Double => f64::MAX.into(),
        dtype => {
            return Err(torch2rust_c10::torch_error!(
                Runtime,
                "Unsupported datatype for add_relu:{dtype:?}"
            ));
        }
    };
    ops::clamp::call(&ops::add::call(x, other, alpha)?, Some(0.into()), Some(max))
}
pub fn add_relu_out(x: &Tensor, other: &Tensor, alpha: Scalar, out: &Tensor) -> Result<Tensor> {
    let result = add_relu(x, other, alpha)?;
    if result.dtype() == out.dtype() {
        return crate::native::activation::activation_out(&result, out);
    }
    // add_relu_impl returns TensorIterator's temporary when casting to out.
    torch_check!(result.device() == out.device(), "expected output on the input device");
    torch_check!(
        torch2rust_c10::can_cast(result.dtype(), out.dtype()),
        "result type {} can't be cast to the desired output type {}",
        result.dtype(),
        out.dtype()
    );
    crate::native::resize::resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)?;
    Ok(result)
}
pub fn add_relu_scalar(x: &Tensor, other: Scalar, alpha: Scalar, inplace: bool) -> Result<Tensor> {
    let other = wrapped_scalar_tensor_for(other, x)?;
    if inplace { add_relu_inplace(x, &other, alpha) } else { add_relu(x, &other, alpha) }
}

pub fn add_relu_inplace(x: &Tensor, other: &Tensor, alpha: Scalar) -> Result<Tensor> {
    let result = add_relu(x, other, alpha)?;
    torch_check!(
        result.sizes() == x.sizes() && result.dtype() == x.dtype(),
        "output with shape {:?} doesn't match the broadcast shape {:?}",
        x.sizes(),
        result.sizes()
    );
    ops::copy_::call(x, &result, false)
}
