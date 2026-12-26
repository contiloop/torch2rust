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
    TensorIteratorConfig::new()
        .add_output(grad_input)
        .add_const_input(self_)
        .add_const_input(buffer)
        .add_const_input(grad_output)
        .build()?
        .run(kernel)?;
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

pub fn rrelu(
    self_: &Tensor,
    lower: Scalar,
    upper: Scalar,
    training: bool,
    generator: Option<&crate::Generator>,
) -> Result<Tensor> {
    let lo = lower.to::<f64>()?;
    let hi = upper.to::<f64>()?;
    torch_check!(lo.is_finite(), "rrelu: lower bound must be finite, got {lo}");
    torch_check!(hi.is_finite(), "rrelu: upper bound must be finite, got {hi}");
    torch_check!(lo <= hi, "Lower bound should be less than or equal to the upper bound");
    let noise = ops::empty_like::call(self_, None, None, None, None, Some(MemoryFormat::Contiguous))?;
    ops::rrelu_with_noise::call(self_, &noise, lower, upper, training, generator)
}

pub fn rrelu_(
    self_: &Tensor,
    lower: Scalar,
    upper: Scalar,
    training: bool,
    generator: Option<&crate::Generator>,
) -> Result<Tensor> {
    let lo = lower.to::<f64>()?;
    let hi = upper.to::<f64>()?;
    torch_check!(lo <= hi, "Lower bound should be less than or equal to the upper bound");
    let noise = ops::empty_like::call(self_, None, None, None, None, Some(MemoryFormat::Contiguous))?;
    ops::rrelu_with_noise_::call(self_, &noise, lower, upper, training, generator)
}

pub fn rrelu_with_noise_backward(
    grad_output: &Tensor,
    self_or_result: &Tensor,
    noise: &Tensor,
    lower: Scalar,
    upper: Scalar,
    training: bool,
    is_result: bool,
) -> Result<Tensor> {
    if training {
        ops::mul::call(noise, grad_output)
    } else {
        let mid = (lower.to::<f64>()? + upper.to::<f64>()?) / 2.0;
        ops::leaky_relu_backward::call(grad_output, self_or_result, mid.into(), is_result)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rrelu_with_noise_out(
    self_: &Tensor,
    noise: &Tensor,
    lower: Scalar,
    upper: Scalar,
    training: bool,
    generator: Option<&crate::Generator>,
    output: &Tensor,
    allow_half: bool,
    kernel: impl FnOnce(&Tensor, &Tensor, f64, f64, Option<&crate::Generator>, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(
        self_.sizes() == noise.sizes(),
        "noise tensor shape must match self tensor shape. Got self.shape = {:?} noise.shape = {:?}",
        self_.sizes(),
        noise.sizes()
    );
    resize_output(output, &self_.sizes())?;
    if !training {
        let mid = (lower.to::<f64>()? + upper.to::<f64>()?) / 2.0;
        return ops::leaky_relu_out::call(self_, mid.into(), output);
    }
    let dtype = self_.dtype();
    torch2rust_c10::torch_check_not_implemented!(
        matches!(dtype, ScalarType::Float | ScalarType::Double | ScalarType::BFloat16)
            || (allow_half && dtype == ScalarType::Half),
        "\"rrelu_with_noise\" not implemented for '{dtype}'"
    );
    if self_.numel() != 0 {
        let lo = lower.to::<f64>()?;
        let hi = upper.to::<f64>()?;
        torch_check!(lo <= hi, "uniform expects from <= to, but found {lo} > {hi}");
        kernel(self_, noise, lo, hi, generator, output)?;
    }
    Ok(output.shallow_clone())
}

pub fn rrelu_with_noise(
    self_: &Tensor,
    noise: &Tensor,
    lower: Scalar,
    upper: Scalar,
    training: bool,
    generator: Option<&crate::Generator>,
    allow_half: bool,
    kernel: impl FnOnce(&Tensor, &Tensor, f64, f64, Option<&crate::Generator>, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    let output = ops::empty_like::call(self_, None, None, None, None, Some(MemoryFormat::Contiguous))?;
    rrelu_with_noise_out(self_, noise, lower, upper, training, generator, &output, allow_half, kernel)
}

pub fn rrelu_with_noise_(
    self_: &Tensor,
    noise: &Tensor,
    lower: Scalar,
    upper: Scalar,
    training: bool,
    generator: Option<&crate::Generator>,
    allow_half: bool,
    kernel: impl FnOnce(&Tensor, &Tensor, f64, f64, Option<&crate::Generator>, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    rrelu_with_noise_out(self_, noise, lower, upper, training, generator, self_, allow_half, kernel)
}
