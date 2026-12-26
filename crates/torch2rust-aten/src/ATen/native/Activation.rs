// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Activation.h (missing: kernels of unselected operators)
//   partial aten/src/ATen/native/Activation.cpp (missing: operators outside selection.rs, MKLDNN paths)

//! Activation functions and their gradients.

use crate::native::resize::resize_output;
use crate::native::unary_ops::{empty_out, unary_op_shape};
use crate::scalar_ops::number_minus;
use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{MemoryFormat, Result, Scalar, ScalarType, torch_check, torch_error};

/// How `gelu` computes the distribution function. Its kernels convert their argument with this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeluType {
    None,
    Tanh,
}

impl GeluType {
    pub fn parse(approximate: &str) -> Result<GeluType> {
        match approximate {
            "none" => Ok(GeluType::None),
            "tanh" => Ok(GeluType::Tanh),
            _ => Err(torch_error!(Runtime, "approximate argument must be either none or tanh.")),
        }
    }
}

pub fn gelu_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _approximate: &str,
) -> Result<TensorIterator> {
    unary_op_shape(outputs, self_)
}

pub fn leaky_relu_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _negative_slope: Scalar,
) -> Result<TensorIterator> {
    unary_op_shape(outputs, self_)
}

fn binary_shape(
    outputs: &mut StructuredOutputs,
    first: &Tensor,
    second: &Tensor,
) -> Result<TensorIterator> {
    TensorIteratorConfig::binary_op(outputs.maybe_get_output(0), first, second)
        .build_structured(outputs)
}

/// The inputs of the iterator are the gradient of the output and the input.
pub fn gelu_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    self_: &Tensor,
    _approximate: &str,
) -> Result<TensorIterator> {
    binary_shape(outputs, grad_output, self_)
}

/// The inputs of the iterator are the input and the gradient of the output, in this order.
pub fn leaky_relu_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    self_: &Tensor,
    negative_slope: Scalar,
    self_is_result: bool,
) -> Result<TensorIterator> {
    torch_check!(
        !self_is_result || negative_slope.to::<f64>()? >= 0.0,
        "In-place leakyReLu backward calculation is triggered with a negative slope which is not \
         supported. This is caused by calling in-place forward function with a negative slope, \
         please call out-of-place version instead."
    );
    binary_shape(outputs, self_, grad_output)
}

/// The inputs of the iterator are the input and the gradient of the output, in this order.
pub fn threshold_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    self_: &Tensor,
    _threshold: Scalar,
) -> Result<TensorIterator> {
    TensorIteratorConfig::binary_op(outputs.maybe_get_output(0), self_, grad_output)
        .check_mem_overlap(false)
        .build_structured(outputs)
}

fn check_relu(self_: &Tensor) -> Result<()> {
    torch_check!(self_.dtype() != ScalarType::Bool, "Boolean inputs not supported for relu");
    Ok(())
}

/// `relu` for a backend without a kernel of its own.
pub fn relu(self_: &Tensor) -> Result<Tensor> {
    check_relu(self_)?;
    ops::clamp_min::call(self_, Scalar::Long(0))
}

/// `relu_` for a backend without a kernel of its own.
pub fn relu_(self_: &Tensor) -> Result<Tensor> {
    check_relu(self_)?;
    ops::clamp_min_::call(self_, Scalar::Long(0))
}

pub fn silu_backward(grad_output: &Tensor, self_: &Tensor) -> Result<Tensor> {
    let one = Scalar::Long(1);
    let sigmoid = ops::sigmoid::call(self_)?;
    let rest = number_minus(one, &sigmoid)?;
    let factor = ops::add_scalar::call(&ops::mul::call(self_, &rest)?, one, one)?;
    ops::mul::call(grad_output, &ops::mul::call(&sigmoid, &factor)?)
}

pub fn log_sigmoid(self_: &Tensor) -> Result<Tensor> {
    Ok(ops::log_sigmoid_forward::call(self_)?.0)
}

pub fn log_sigmoid_out(self_: &Tensor, out: &Tensor) -> Result<Tensor> {
    let buffer = empty_out(self_.options())?;
    Ok(ops::log_sigmoid_forward_output::call(self_, out, &buffer)?.0)
}

/// `log_sigmoid_forward.output` with the kernel of a backend. The iterator has the output and the
/// buffer, which the backward kernel gets again, and the input. A backend that needs no buffer leaves
/// it as it is.
pub fn log_sigmoid_forward_out(
    self_: &Tensor,
    output: &Tensor,
    buffer: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<(Tensor, Tensor)> {
    if self_.device().is_cuda() {
        TensorIteratorConfig::new()
            .add_output(output)
            .add_const_input(self_)
            .build()?
            .run(kernel)?;
        return Ok((output.shallow_clone(), buffer.shallow_clone()));
    }
    resize_output(output, &self_.sizes())?;
    resize_output(buffer, &self_.sizes())?;
    // Also a buffer that has the right shape becomes contiguous.
    buffer.as_impl().update_meta(|meta| meta.empty_tensor_restride(MemoryFormat::Contiguous))?;
    TensorIteratorConfig::new()
        .add_output(output)
        .add_output(buffer)
        .add_const_input(self_)
        .build()?
        .run(kernel)?;
    Ok((output.shallow_clone(), buffer.shallow_clone()))
}

/// `log_sigmoid_forward` for every backend.
pub fn log_sigmoid_forward(self_: &Tensor) -> Result<(Tensor, Tensor)> {
    if self_.device().is_cuda() {
        let result = ops::empty_like::call(self_, None, None, None, None, None)?;
        return ops::log_sigmoid_forward_output::call(self_, &result, &empty_out(self_.options())?);
    }
    let format = Some(MemoryFormat::Contiguous);
    let empty = || ops::empty_like::call(self_, None, None, None, None, format);
    ops::log_sigmoid_forward_output::call(self_, &empty()?, &empty()?)
}

/// `log_sigmoid_backward.grad_input` with the kernel of a backend. The inputs of the iterator are the
/// input, the buffer, and the gradient of the output.
pub fn log_sigmoid_backward_out(
    grad_output: &Tensor,
    self_: &Tensor,
    buffer: &Tensor,
    grad_input: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let iter = TensorIteratorConfig::new().add_output(grad_input).add_const_input(self_);
    let iter = if self_.device().is_cuda() { iter } else { iter.add_const_input(buffer) };
    iter.add_const_input(grad_output).build()?.run(kernel)?;
    Ok(grad_input.shallow_clone())
}

/// `log_sigmoid_backward` for every backend.
pub fn log_sigmoid_backward(
    grad_output: &Tensor,
    self_: &Tensor,
    buffer: &Tensor,
) -> Result<Tensor> {
    let grad_input = ops::empty_like::call(grad_output, None, None, None, None, None)?;
    ops::log_sigmoid_backward_grad_input::call(grad_output, self_, buffer, &grad_input)
}
