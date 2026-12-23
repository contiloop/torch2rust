// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/UnaryOps.h (missing: kernels of unselected operators)
//   partial aten/src/ATen/native/UnaryOps.cpp (missing: operators outside selection.rs, complex paths)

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
    let out = empty_out(self_.options())?;
    ops::abs_out::call(self_, &out)
}

pub fn abs_(self_: &Tensor) -> Result<Tensor> {
    ops::abs_out::call(self_, self_)
}

/// `abs.out` with the kernel of a backend.
pub fn abs_out(
    self_: &Tensor,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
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
