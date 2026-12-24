// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/DilatedMaxPool2d.cpp

//! The largest element in each window of an image, and its place.

use crate::native::pool::{Pool2dParams, check_output_size, with_contiguous};
use crate::{StructuredOutputs, Tensor};
use torch2rust_c10::{Result, ScalarType, TensorOptions, torch_check};

const NAME: &str = "max_pool2d";

pub fn max_pool2d_with_indices_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    ceil_mode: bool,
) -> Result<()> {
    let params = Pool2dParams::new(NAME, kernel_size, stride, padding, dilation)?;
    let size = params.output_size(input, ceil_mode)?;
    let format = Some(input.suggest_memory_format());
    let options = TensorOptions { memory_format_opt: format, ..input.options() };
    outputs.set_output_raw_strided(0, &size, None, options)?;
    let options = TensorOptions { dtype_opt: Some(ScalarType::Long), ..options };
    outputs.set_output_raw_strided(1, &size, None, options)
}

#[allow(clippy::too_many_arguments)]
pub fn max_pool2d_with_indices_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    input: &Tensor,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    ceil_mode: bool,
    indices: &Tensor,
) -> Result<()> {
    let params = Pool2dParams::new(NAME, kernel_size, stride, padding, dilation)?;
    torch_check!(
        input.dtype() == grad_output.dtype(),
        "expected dtype {} for `gradOutput` but got dtype {}",
        input.dtype(),
        grad_output.dtype()
    );
    let size = params.output_size(input, ceil_mode)?;
    check_output_size(grad_output, &size)?;
    check_output_size(indices, &size)?;
    let format = Some(input.suggest_memory_format());
    let options = TensorOptions { memory_format_opt: format, ..input.options() };
    outputs.set_output_raw_strided(0, &input.sizes(), None, options)
}

/// `max_pool2d_with_indices.out` with the kernel of a backend. It gets the settings, the input, the
/// output, and the indices as `int64`, which count the elements of an image row by row. All are
/// contiguous, the last two dimensions are those of the images, and there is at least one element.
#[allow(clippy::too_many_arguments)]
pub fn max_pool2d_with_indices_out(
    input: &Tensor,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    output: &Tensor,
    indices: &Tensor,
    kernel: impl FnOnce(&Pool2dParams, &Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    let params = Pool2dParams::new(NAME, kernel_size, stride, padding, dilation)?;
    if output.numel() == 0 {
        return Ok(());
    }
    with_contiguous([input], &[output, indices], |[input], outputs| {
        kernel(&params, input, outputs[0], outputs[1])
    })
}

/// `max_pool2d_with_indices_backward.grad_input` with the kernel of a backend. It gets the gradient of
/// the output, the indices and the gradient of the input, like the kernel of
/// [`max_pool2d_with_indices_out`]. It adds each element to the place that its index names, checks that
/// this place is in the image, and leaves 0 everywhere else.
pub fn max_pool2d_with_indices_backward_out(
    grad_output: &Tensor,
    indices: &Tensor,
    grad_input: &Tensor,
    kernel: impl FnOnce(&Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    torch_check!(
        indices.dtype() == ScalarType::Long,
        "expected scalar type Long for the indices but found {}",
        indices.dtype()
    );
    torch_check!(
        grad_input.device() == indices.device() && grad_input.device() == grad_output.device(),
        "expected all tensors to be on the same device, but found {}, {} and {}",
        grad_input.device(),
        indices.device(),
        grad_output.device()
    );
    if grad_input.numel() == 0 {
        return Ok(());
    }
    with_contiguous([grad_output, indices], &[grad_input], |[grad_output, indices], outputs| {
        kernel(grad_output, indices, outputs[0])
    })
}
