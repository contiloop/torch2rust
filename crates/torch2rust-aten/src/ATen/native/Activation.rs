// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Activation.h (missing: kernels of unselected operators)
//   partial aten/src/ATen/native/Activation.cpp (missing: operators outside selection.rs, MKLDNN paths)

//! Activation functions and their gradients.

use crate::memory_overlap::assert_no_overlap;
use crate::native::resize::resize_output;
use crate::native::unary_ops::{empty_out, unary_op_shape};
use crate::scalar_ops::number_minus;
use crate::{Generator, StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{
    MemoryFormat, Result, Scalar, ScalarType, torch_check, torch_check_not_implemented, torch_error,
};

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

/// Both operands of the upstream threshold iterator are the same input.
/// Read it once while retaining the safe output cast for threshold.out.
pub fn threshold_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    _threshold: Scalar,
    _value: Scalar,
) -> Result<TensorIterator> {
    TensorIteratorConfig::unary_op_with_cast(outputs.maybe_get_output(0), input)
        .build_structured(outputs)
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

fn check_rrelu_bounds(lower: Scalar, upper: Scalar) -> Result<(f64, f64)> {
    let (lower, upper) = (lower.to::<f64>()?, upper.to::<f64>()?);
    torch_check!(lower <= upper, "Lower bound should be less than or equal to the upper bound");
    Ok((lower, upper))
}

fn noise_like(self_: &Tensor) -> Result<Tensor> {
    ops::empty_like::call(self_, None, None, None, None, Some(MemoryFormat::Contiguous))
}

pub fn rrelu(
    self_: &Tensor,
    lower: Scalar,
    upper: Scalar,
    training: bool,
    generator: Option<&Generator>,
) -> Result<Tensor> {
    for (name, bound) in [("lower", lower), ("upper", upper)] {
        let bound: f64 = bound.to()?;
        torch_check!(bound.is_finite(), "rrelu: {name} bound must be finite, got {bound}");
    }
    check_rrelu_bounds(lower, upper)?;
    ops::rrelu_with_noise::call(self_, &noise_like(self_)?, lower, upper, training, generator)
}

pub fn rrelu_(
    self_: &Tensor,
    lower: Scalar,
    upper: Scalar,
    training: bool,
    generator: Option<&Generator>,
) -> Result<Tensor> {
    check_rrelu_bounds(lower, upper)?;
    ops::rrelu_with_noise_::call(self_, &noise_like(self_)?, lower, upper, training, generator)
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
        return ops::mul::call(noise, grad_output);
    }
    let slope = (lower.to::<f64>()? + upper.to::<f64>()?) / 2.0;
    ops::leaky_relu_backward::call(grad_output, self_or_result, slope.into(), is_result)
}

type RreluTrain = fn(&Tensor, &Tensor, (f64, f64), Option<&Generator>, &Tensor) -> Result<()>;

/// Fills `noise` with the factors of the elements: random ones for those that are not positive, and
/// otherwise 1. `out` becomes the product. The numbers go to the elements in the order of the dimensions.
#[derive(Clone, Copy)]
pub struct RreluKernel {
    pub allow_half: bool,
    /// Gets the input, the noise, the bounds, the generator and the output.
    pub train: RreluTrain,
}

impl RreluKernel {
    /// `rrelu_with_noise.out`. The original writes outside of an output that is too small on the CPU. Here
    /// it gets the shape of the input, as in the original on CUDA.
    #[allow(clippy::too_many_arguments)]
    pub fn out(
        self,
        self_: &Tensor,
        noise: &Tensor,
        lower: Scalar,
        upper: Scalar,
        training: bool,
        generator: Option<&Generator>,
        output: &Tensor,
    ) -> Result<Tensor> {
        // RreluWithNoise.cu resizes and returns before any checks on an empty input.
        if self_.device().is_cuda() && self_.numel() == 0 {
            resize_output(output, &self_.sizes())?;
            return Ok(output.shallow_clone());
        }
        torch_check!(
            self_.sizes() == noise.sizes(),
            "noise tensor shape must match self tensor shape. Got self.shape = {:?} noise.shape = {:?}",
            self_.sizes(),
            noise.sizes()
        );
        let (lower, upper) = (lower.to::<f64>()?, upper.to::<f64>()?);
        if !training {
            return ops::leaky_relu_out::call(self_, ((lower + upper) / 2.0).into(), output);
        }
        let dtype = self_.dtype();
        torch_check_not_implemented!(
            matches!(dtype, ScalarType::Float | ScalarType::Double | ScalarType::BFloat16)
                || (self.allow_half && dtype == ScalarType::Half),
            "\"rrelu_with_noise\" not implemented for '{dtype}'"
        );
        // PyTorch checks both typed pointers even when the training loop is empty.
        for tensor in [output, noise] {
            torch_check!(
                tensor.dtype() == dtype,
                "expected scalar type {dtype} but found {}",
                tensor.dtype()
            );
        }
        resize_output(output, &self_.sizes())?;
        if self_.numel() != 0 {
            (self.train)(self_, noise, (lower, upper), generator, output)?;
        }
        Ok(output.shallow_clone())
    }

    /// `rrelu_with_noise`.
    pub fn functional(
        self,
        self_: &Tensor,
        noise: &Tensor,
        lower: Scalar,
        upper: Scalar,
        training: bool,
        generator: Option<&Generator>,
    ) -> Result<Tensor> {
        let output = noise_like(self_)?;
        self.out(self_, noise, lower, upper, training, generator, &output)
    }
}

/// Trains [`RreluKernel`] with other operators, where each element can take a number of its own.
pub fn rrelu_train(
    self_: &Tensor,
    noise: &Tensor,
    (lower, upper): (f64, f64),
    generator: Option<&Generator>,
    output: &Tensor,
) -> Result<()> {
    assert_no_overlap(noise, self_)?;
    assert_no_overlap(noise, output)?;
    // NaN counts as positive.
    let positive = ops::logical_not::call(&ops::le_scalar::call(self_, Scalar::Long(0))?)?;
    ops::uniform_::call(noise, lower, upper, generator)?;
    ops::masked_fill__scalar::call(noise, &positive, Scalar::Long(1))?;
    ops::mul_out::call(self_, noise, output)?;
    Ok(())
}

pub fn prelu(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    torch_check!(
        input.dtype() == weight.dtype(),
        "prelu: Type promoting not supported. Got {:?} and {:?}",
        input.dtype(),
        weight.dtype()
    );
    let rank = input.dim();
    let count = weight.numel();
    if count != 1 {
        torch_check!(rank > 0, "Not allow zero-dim input tensor.");
        let channels = if rank > 1 { input.try_size(1)? } else { 1 };
        torch_check!(
            count == channels,
            "Mismatch of parameter numbers and input channel size. Found parameter numbers = {count} and channel size = {channels}."
        );
    }
    torch_check!(
        weight.dim() <= 1,
        "prelu: Expected `weight` to be a scalar or 1D tensor, but got: ndim = {}",
        weight.dim()
    );
    let mut dims = vec![1; rank as usize];
    if rank > 1 {
        dims[1] = count;
    }
    let weight = ops::reshape::call(weight, &dims)?;
    ops::_prelu_kernel::call(input, &weight)
}

// The projection into channel dimensions is done by prelu. Both gradients are
// elementwise here and autograd sums the broadcast weight gradient.
pub fn prelu_kernel(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    check_prelu(input, weight)?;
    let positive = ops::gt_scalar::call(input, 0.into())?;
    ops::where_self::call(&positive, input, &input.try_mul(weight)?)
}

fn check_prelu(input: &Tensor, weight: &Tensor) -> Result<()> {
    torch_check!(
        input.dtype() == weight.dtype(),
        "prelu: expected input and weight to have the same dtype"
    );
    torch_check_not_implemented!(
        input.dtype().is_floating_type(),
        "prelu_cpu not implemented for '{:?}'",
        input.dtype()
    );
    Ok(())
}

pub fn prelu_kernel_backward(
    grad: &Tensor,
    input: &Tensor,
    weight: &Tensor,
) -> Result<(Tensor, Tensor)> {
    check_prelu(input, weight)?;
    torch_check!(
        grad.dtype() == input.dtype(),
        "prelu: expected input and grad_output to have the same dtype"
    );
    let positive = ops::gt_scalar::call(input, 0.into())?;
    let dx = ops::where_self::call(&positive, grad, &grad.try_mul(weight)?)?;
    let dw = ops::where_scalarself::call(&positive, 0.into(), &grad.try_mul(input)?)?;
    Ok((dx, dw))
}

pub fn elu_backward_shape(
    outputs: &mut StructuredOutputs,
    grad: &Tensor,
    alpha: Scalar,
    _scale: Scalar,
    _input_scale: Scalar,
    is_result: bool,
    x: &Tensor,
) -> Result<TensorIterator> {
    torch_check!(
        !is_result || alpha.to::<f64>()? >= 0.0,
        "In-place elu backward calculation is triggered with a negative slope which is not supported. This is caused by calling in-place forward function with a negative slope, please call out-of-place version instead."
    );
    binary_shape(outputs, grad, x)
}

pub fn celu(x: &Tensor, alpha: Scalar, inplace: bool) -> Result<Tensor> {
    let a = alpha.to::<f64>()?;
    torch_check!(a != 0.0, "ZeroDivisionError: alpha cannot be 0 for CELU");
    let call = if inplace { ops::elu_::call } else { ops::elu::call };
    call(x, alpha, 1.into(), (1.0 / a).into())
}

pub fn selu(x: &Tensor, inplace: bool) -> Result<Tensor> {
    let call = if inplace { ops::elu_::call } else { ops::elu::call };
    call(x, 1.6732632423543772.into(), 1.0507009873554805.into(), 1.into())
}
