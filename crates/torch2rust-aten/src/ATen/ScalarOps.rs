// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/ScalarOps.h
//   ported  aten/src/ATen/ScalarOps.cpp

//! Numbers as tensors.

use crate::Tensor;
use crate::at_dispatch_stored_and_complex;
use crate::empty_tensor::empty_cpu;
use crate::native::scalar::local_scalar_dense_cpu;
use crate::operands::KernelOperands;
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{Access, Device, Element, Result, Scalar, ScalarType};

/// A tensor on the CPU without dimensions, made without the dispatcher (`scalar_tensor_static`).
pub fn scalar_tensor_static(value: Scalar, dtype: ScalarType) -> Result<Tensor> {
    let tensor = empty_cpu(&[], Some(dtype), None)?;
    scalar_fill(&tensor, value)?;
    Ok(tensor)
}

/// Writes a number to a tensor with one element on the CPU.
pub fn scalar_fill(tensor: &Tensor, value: Scalar) -> Result<()> {
    let operands = KernelOperands::new([(tensor, Access::Write)]);
    let mut locked = operands.lock()?;
    at_dispatch_stored_and_complex!(operands.meta(0).dtype(), "fill_out", T => {
        // The types with half precision become infinite instead of failing, as in `torch.tensor`.
        let is_half = T::SCALAR_TYPE.is_reduced_floating_type();
        locked.slice_mut::<T>(0)?.fill(if is_half { T::from_scalar(value.try_to_double()?.into()) } else { value.to()? });
        Ok(())
    })
}

/// Converts a tensor with one element on the CPU as `to` does, which lets integers wrap around.
pub(crate) fn convert_number(tensor: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    number_of_type(local_scalar_dense_cpu(tensor)?, dtype)
}

/// A number in another type, which may wrap around or become infinite.
fn number_of_type(value: Scalar, dtype: ScalarType) -> Result<Tensor> {
    let result = empty_cpu(&[], Some(dtype), None)?;
    let operands = KernelOperands::new([(&result, Access::Write)]);
    at_dispatch_stored_and_complex!(dtype, "copy_", T => {
        operands.lock()?.slice_mut::<T>(0)?.fill(T::from_scalar(value));
        Ok(())
    })?;
    Ok(result)
}

/// A number as a tensor that has less say in the type of the result than other tensors
/// (`wrapped_scalar_tensor`). It is on the CPU, also for operators of other devices.
pub fn wrapped_scalar_tensor(value: Scalar) -> Result<Tensor> {
    let tensor = scalar_tensor_static(value, value.scalar_type())?;
    tensor.as_impl().update_meta(|meta| meta.set_wrapped_number(true))?;
    Ok(tensor)
}

/// [`wrapped_scalar_tensor`] for an operator whose other input is `other`.
///
/// `f32` and `f64` decide about the type of the result, so the number gets their type at once. The
/// iterator would convert it to the same value, in a second tensor. A `bool` stays one, because
/// subtraction refuses it.
pub(crate) fn wrapped_scalar_tensor_for(value: Scalar, other: &Tensor) -> Result<Tensor> {
    let dtype = other.dtype();
    let decides = matches!(dtype, ScalarType::Float | ScalarType::Double);
    if !decides || value.is_complex() || matches!(value, Scalar::Bool(_)) {
        return wrapped_scalar_tensor(value);
    }
    let tensor = number_of_type(value, dtype)?;
    tensor.as_impl().update_meta(|meta| meta.set_wrapped_number(true))?;
    Ok(tensor)
}

/// `value - tensor` in the type and with the strides of the tensor, as `operator-` in C++ computes it
/// (`TensorOperators.h`). In Python and in the operators of this crate, a fraction raises the type of
/// an integer tensor instead.
pub(crate) fn number_minus(value: Scalar, tensor: &Tensor) -> Result<Tensor> {
    let filled = crate::ops::empty_like::call(tensor, None, None, None, None, None)?;
    crate::ops::fill__scalar::call(&filled, value)?;
    crate::ops::sub_::call(&filled, tensor, Scalar::Long(1))
}

/// Like [`wrapped_scalar_tensor`], on a device.
pub fn wrapped_scalar_tensor_on(value: Scalar, device: Device) -> Result<Tensor> {
    if device.is_cpu() {
        return wrapped_scalar_tensor(value);
    }
    let dtype = Some(value.scalar_type());
    let tensor = crate::ops::scalar_tensor::call(value, dtype, None, Some(device), None)?;
    tensor.as_impl().update_meta(|meta| meta.set_wrapped_number(true))?;
    Ok(tensor)
}
