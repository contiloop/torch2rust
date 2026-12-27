// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/SoftMax.cpp (missing: softmax_kernel and the other stubs, half to float on CUDA, _sparse_softmax)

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

/// Expand the two compact attention masks only for square attention scores.
fn attention_mask(x: &Tensor, mask: &Tensor, kind: Option<i64>) -> Result<Tensor> {
    torch_check!(mask.dtype() == ScalarType::Bool, "Mask should be a boolean tensor");
    if x.device().is_cuda() {
        torch_check!(kind.is_some(), "Mask Type should be defined");
        torch_check!(
            matches!(kind, Some(0..=2)),
            "Mask Type should be 0 (src_mask), 1 (src_key_padding_mask), or 2 (default_mask)"
        );
    }
    if x.dim() == 4 && mask.dim() == 2 {
        let batch = x.try_size(0)?;
        let len = x.try_size(2)?;
        match kind {
            Some(0) => {
                torch_check!(
                    mask.sizes()[..] == [len, len] && x.try_size(3)? == len,
                    "For mask_type == 0 mask shape should be (L, L)"
                );
                return ops::expand::call(mask, &x.sizes(), false);
            }
            Some(1) => {
                torch_check!(
                    mask.sizes()[..] == [batch, len] && x.try_size(3)? == len,
                    "For mask_type == 1 mask shape should be (B, L)"
                );
                let padding = ops::reshape::call(mask, &[batch, 1, 1, len])?;
                return ops::expand::call(&padding, &x.sizes(), false);
            }
            _ => {}
        }
    }
    torch_check!(
        mask.sizes() == x.sizes(),
        "For mask_type == 2 mask shape should match input shape"
    );
    Ok(mask.shallow_clone())
}

pub fn masked_softmax(
    x: &Tensor,
    mask: &Tensor,
    dim: Option<i64>,
    kind: Option<i64>,
) -> Result<Tensor> {
    let mask = attention_mask(x, mask, kind)?;
    let dim = maybe_wrap_dim(dim.unwrap_or(x.dim() - 1), x.dim(), true)?;
    torch2rust_c10::torch_check_not_implemented!(
        x.dtype().is_floating_type(),
        "masked_softmax not implemented for '{:?}'",
        x.dtype()
    );
    // A fully hidden row has no normalizing sum and returns NaNs.
    let hidden = ops::masked_fill_scalar::call(x, &mask, f64::NEG_INFINITY.into())?;
    ops::_softmax::call(&hidden, dim, false)
}

pub fn masked_softmax_backward(
    grad: &Tensor,
    output: &Tensor,
    mask: &Tensor,
    dim: Option<i64>,
) -> Result<Tensor> {
    torch_check!(grad.sizes() == mask.sizes(), "Mask shape should match grad shape");
    torch_check!(mask.dtype() == ScalarType::Bool, "Mask should be a boolean tensor");
    check_same_size("masked_softmax_backward", (grad, "grad"), (output, "output"))?;
    torch_check!(grad.dtype() == output.dtype(), "grad and output must have the same dtype");
    let dim = maybe_wrap_dim(dim.unwrap_or(output.dim() - 1), grad.dim(), true)?;
    // Remove masked values from both factors before reduction, including NaNs.
    let zero = |x: &Tensor| ops::masked_fill_scalar::call(x, mask, 0.into());
    let out = ops::_softmax_backward_data::call(&zero(grad)?, &zero(output)?, dim, grad.dtype())?;
    zero(&out)
}
