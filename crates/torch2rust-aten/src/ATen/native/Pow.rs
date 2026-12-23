// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Pow.h (missing: powi, powi_impl, which belong to the kernels)
//   partial aten/src/ATen/native/Pow.cpp (missing: float_power)

//! Powers.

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
