// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/SoftMax.cpp (missing: softmax_kernel and the other stubs, half to float on CUDA, special_softmax, _sparse_softmax)

//! `softmax` and its logarithm.

use crate::native::reduce_ops_utils::with_dtype;
use crate::tensor_utils::check_same_size;
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{
    MemoryFormat, Result, ScalarType, TensorOptions, maybe_wrap_dim, torch_check,
};

fn set_contiguous_output(
    outputs: &mut StructuredOutputs,
    like: &Tensor,
    dtype: ScalarType,
) -> Result<()> {
    let format = Some(MemoryFormat::Contiguous);
    let options = TensorOptions { memory_format_opt: format, ..with_dtype(like, dtype) };
    outputs.set_output_raw_strided(0, &like.sizes(), None, options)
}

/// The shape function of `_softmax` and `_log_softmax`.
pub fn softmax_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dim: i64,
    half_to_float: bool,
) -> Result<()> {
    maybe_wrap_dim(dim, self_.dim(), true)?;
    let dtype = if half_to_float { ScalarType::Float } else { self_.dtype() };
    set_contiguous_output(outputs, self_, dtype)
}

fn backward_shape(
    outputs: &mut StructuredOutputs,
    grad: &Tensor,
    dim: i64,
    input_dtype: ScalarType,
) -> Result<()> {
    maybe_wrap_dim(dim, grad.dim(), true)?;
    let was_half = grad.dtype() == ScalarType::Float && input_dtype == ScalarType::Half;
    torch_check!(
        !grad.device().is_cuda() || grad.dtype() == input_dtype || was_half,
        "expected input and grad types to match, or input to be at::Half and grad to be at::Float"
    );
    set_contiguous_output(outputs, grad, if was_half { ScalarType::Half } else { grad.dtype() })
}

pub fn softmax_backward_data_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    output: &Tensor,
    dim: i64,
    input_dtype: ScalarType,
) -> Result<()> {
    check_same_size("softmax_backward", (grad_output, "grad"), (output, "output"))?;
    backward_shape(outputs, grad_output, dim, input_dtype)
}

pub fn log_softmax_backward_data_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    _output: &Tensor,
    dim: i64,
    input_dtype: ScalarType,
) -> Result<()> {
    backward_shape(outputs, grad_output, dim, input_dtype)
}

/// A tensor without dimensions as one with a single one.
fn with_dim(tensor: &Tensor) -> Result<Tensor> {
    if tensor.dim() == 0 { ops::view::call(tensor, &[1]) } else { Ok(tensor.shallow_clone()) }
}

fn contiguous_with_dim(tensor: &Tensor) -> Result<Tensor> {
    with_dim(&ops::contiguous::call(tensor, MemoryFormat::Contiguous)?)
}

/// `_softmax.out` or `_log_softmax.out` with the kernel of a backend, which gets a contiguous input
/// with at least one dimension and one element, the dimension, and the output of the same shape.
pub fn softmax_out(
    self_: &Tensor,
    dim: i64,
    half_to_float: bool,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, &Tensor) -> Result<()>,
) -> Result<()> {
    torch_check!(!half_to_float, "softmax with half to float conversion is not supported");
    if self_.numel() == 0 {
        return Ok(());
    }
    let input = contiguous_with_dim(self_)?;
    kernel(&input, maybe_wrap_dim(dim, input.dim(), true)?, &with_dim(out)?)
}

/// `_softmax_backward_data.out` or `_log_softmax_backward_data.out` with the kernel of a backend. It
/// gets the gradient of the output and the output, both contiguous, the dimension, and the gradient
/// of the input. All have the same shape, with at least one dimension and one element.
pub fn softmax_backward_out(
    grad_output: &Tensor,
    output: &Tensor,
    dim: i64,
    grad_input: &Tensor,
    kernel: impl FnOnce(&Tensor, &Tensor, i64, &Tensor) -> Result<()>,
) -> Result<()> {
    let dim = maybe_wrap_dim(dim, grad_output.dim(), true)?;
    if output.numel() == 0 {
        return Ok(());
    }
    let (grad_output, output) = (contiguous_with_dim(grad_output)?, contiguous_with_dim(output)?);
    kernel(&grad_output, &output, dim, &with_dim(grad_input)?)
}

fn converted(self_: &Tensor, dtype: Option<ScalarType>) -> Result<Tensor> {
    match dtype {
        Some(dtype) => ops::to_dtype::call(self_, dtype, false, false, None),
        None => Ok(self_.shallow_clone()),
    }
}

/// Defines the operators for users on top of those for backends.
macro_rules! softmax_ops {
    ($($name:ident, $out_name:ident => $op:ident, $op_out:ident;)*) => { $(
        pub fn $name(self_: &Tensor, dim: i64, dtype: Option<ScalarType>) -> Result<Tensor> {
            ops::$op::call(&converted(self_, dtype)?, dim, false)
        }

        pub fn $out_name(
            self_: &Tensor,
            dim: i64,
            dtype: Option<ScalarType>,
            out: &Tensor,
        ) -> Result<Tensor> {
            let input = converted(self_, dtype)?;
            if out.is_contiguous(MemoryFormat::Contiguous) {
                return ops::$op_out::call(&input, dim, false, out);
            }
            let (dtype, device) = (Some(out.dtype()), Some(out.device()));
            let temporary = ops::empty::call(&out.sizes(), dtype, None, device, None, None)?;
            ops::$op_out::call(&input, dim, false, &temporary)?;
            ops::resize_::call(out, &temporary.sizes(), None)?;
            ops::copy_::call(out, &temporary, false)
        }
    )* };
}

softmax_ops! {
    softmax, softmax_int_out => _softmax, _softmax_out;
    log_softmax, log_softmax_int_out => _log_softmax, _log_softmax_out;
}
