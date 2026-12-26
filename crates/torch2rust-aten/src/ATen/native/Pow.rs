// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Pow.h
//   ported  aten/src/ATen/native/Pow.cpp

//! Powers. Their kernels, and `powi`, are in `torch2rust-cpu`.

use crate::native::type_properties::{TypeSource, result_type};
use crate::scalar_ops::wrapped_scalar_tensor_on;
use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{Result, Scalar, TensorOptions, torch_check};

fn is_negative(exponent: Scalar) -> bool {
    matches!(exponent, Scalar::Long(..0))
}

pub fn pow_tensor_scalar_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    exponent: Scalar,
) -> Result<TensorIterator> {
    torch_check!(
        !(self_.dtype().is_integral_type(true) && is_negative(exponent)),
        "Integers to negative integer powers are not allowed."
    );
    let dtype = result_type([TypeSource::from(self_), exponent.into()])?;
    let base = ops::to_dtype::call(self_, dtype, false, false, None)?;
    TensorIteratorConfig::unary_op_with_cast(outputs.maybe_get_output(0), &base)
        .build_structured(outputs)
}

pub fn pow_scalar_shape(
    outputs: &mut StructuredOutputs,
    self_: Scalar,
    exponent: &Tensor,
) -> Result<()> {
    let dtype = match outputs.maybe_get_output(0) {
        Some(output) => output.dtype(),
        None => result_type([TypeSource::from(self_), exponent.into()])?,
    };
    let options = TensorOptions { dtype_opt: Some(dtype), ..exponent.options() };
    outputs.set_output_raw_strided(0, &exponent.sizes(), None, options)
}

/// `pow.Tensor_Scalar_out` with the kernel of a backend, which need not know the exponents 0 and 1.
pub fn pow_tensor_scalar_out(
    iter: &mut TensorIterator,
    self_: &Tensor,
    exponent: Scalar,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator, Scalar) -> Result<()>,
) -> Result<()> {
    if exponent.equal(0.0) || exponent.equal(false) {
        ops::fill__scalar::call(out, Scalar::Long(1))?;
    } else if exponent.equal(1.0) || exponent.equal(true) {
        ops::copy_::call(out, self_, false)?;
    } else {
        kernel(iter, exponent)?;
    }
    Ok(())
}

/// The kernel of `pow.Scalar_out` for every backend, which calls `pow` with two tensors.
pub fn pow_scalar_out(self_: Scalar, exponent: &Tensor, out: &Tensor) -> Result<()> {
    if self_.equal(1.0) {
        ops::fill__scalar::call(out, Scalar::Long(1))?;
    } else {
        let base = wrapped_scalar_tensor_on(self_, exponent.device())?;
        ops::pow_tensor_tensor_out::call(&base, exponent, out)?;
    }
    Ok(())
}

fn power_dtype(complex: bool, out: Option<&Tensor>) -> Result<torch2rust_c10::ScalarType> {
    use torch2rust_c10::ScalarType::{ComplexDouble, Double};
    let dtype = if complex { ComplexDouble } else { Double };
    if let Some(out) = out {
        torch_check!(
            out.dtype() == dtype,
            "the output given to float_power has dtype {} but the operation's result requires dtype {dtype}",
            out.dtype()
        );
    }
    Ok(dtype)
}

fn cast_number(value: Scalar, complex: bool) -> Result<Scalar> {
    if complex {
        Ok(value.to::<torch2rust_c10::Complex<f64>>()?.into())
    } else {
        Ok(value.to_double().into())
    }
}

pub fn float_power_tt(a: &Tensor, b: &Tensor, out: Option<&Tensor>) -> Result<Tensor> {
    let dtype = power_dtype(a.is_complex() || b.is_complex(), out)?;
    let a = ops::to_dtype::call(a, dtype, false, false, None)?;
    let b = ops::to_dtype::call(b, dtype, false, false, None)?;
    match out {
        Some(o) => ops::pow_tensor_tensor_out::call(&a, &b, o),
        None => ops::pow_tensor_tensor::call(&a, &b),
    }
}

pub fn float_power_ts(a: &Tensor, b: Scalar, out: Option<&Tensor>) -> Result<Tensor> {
    let dtype = power_dtype(a.is_complex() || b.is_complex(), out)?;
    let a = ops::to_dtype::call(a, dtype, false, false, None)?;
    let b = cast_number(b, dtype.is_complex_type())?;
    match out {
        Some(o) => ops::pow_tensor_scalar_out::call(&a, b, o),
        None => ops::pow::call(&a, b),
    }
}

pub fn float_power_st(a: Scalar, b: &Tensor, out: Option<&Tensor>) -> Result<Tensor> {
    let dtype = power_dtype(a.is_complex() || b.is_complex(), out)?;
    let a = cast_number(a, dtype.is_complex_type())?;
    let b = ops::to_dtype::call(b, dtype, false, false, None)?;
    match out {
        Some(o) => ops::pow_scalar_out::call(a, &b, o),
        None => ops::pow_scalar::call(a, &b),
    }
}

pub fn float_power_inplace(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dtype = power_dtype(a.is_complex() || b.is_complex(), Some(a))?;
    ops::pow_::call(a, &ops::to_dtype::call(b, dtype, false, false, None)?)
}

pub fn float_power_inplace_scalar(a: &Tensor, b: Scalar) -> Result<Tensor> {
    let dtype = power_dtype(a.is_complex() || b.is_complex(), Some(a))?;
    ops::pow__scalar::call(a, cast_number(b, dtype.is_complex_type())?)
}
