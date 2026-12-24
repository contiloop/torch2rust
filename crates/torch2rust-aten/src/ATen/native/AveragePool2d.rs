// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/AveragePool2d.cpp

//! The mean of each window of an image.

use crate::native::pool::{Averages, Pool2dParams, check_output_size, with_contiguous};
use crate::ops::avg_pool2d_out::Precomputed;
use crate::{StructuredOutputs, Tensor};
use torch2rust_c10::{Result, TensorOptions, torch_check};

const NAME: &str = "avg_pool2d";

fn read_params(
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    divisor_override: Option<i64>,
) -> Result<Pool2dParams> {
    let params = Pool2dParams::new(NAME, kernel_size, stride, padding, &[1])?;
    torch_check!(params.kernel.iter().all(|size| *size > 0), "integer out of range");
    torch_check!(params.stride.iter().all(|stride| *stride >= 0), "integer out of range");
    torch_check!(divisor_override != Some(0), "divisor must be not zero");
    Ok(params)
}

fn options(input: &Tensor) -> TensorOptions {
    let format = Some(input.suggest_memory_format());
    TensorOptions { memory_format_opt: format, ..input.options() }
}

#[allow(clippy::too_many_arguments)]
pub fn avg_pool2d_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    ceil_mode: bool,
    _count_include_pad: bool,
    divisor_override: Option<i64>,
) -> Result<Precomputed> {
    let params = read_params(kernel_size, stride, padding, divisor_override)?;
    input.try_size(-3)?;
    let size = params.output_size(input, ceil_mode)?;
    outputs.set_output_raw_strided(0, &size, None, options(input))?;
    let ([kh, kw], [dh, dw], [padh, padw]) = (params.kernel, params.stride, params.padding);
    Ok(Precomputed { kh, kw, dh, dw, padh, padw })
}

#[allow(clippy::too_many_arguments)]
pub fn avg_pool2d_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    input: &Tensor,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    ceil_mode: bool,
    _count_include_pad: bool,
    divisor_override: Option<i64>,
) -> Result<()> {
    let params = read_params(kernel_size, stride, padding, divisor_override)?;
    input.try_size(-3)?;
    let size = params.output_size(input, ceil_mode)?;
    check_output_size(grad_output, &size)?;
    outputs.set_output_raw_strided(0, &input.sizes(), None, options(input))
}

/// `avg_pool2d.out` with the kernel of a backend, which gets the windows, the input and the output. Both
/// are contiguous, their last two dimensions are those of the images, and there is at least one element.
/// A window without elements has the mean 0.
#[allow(clippy::too_many_arguments)]
pub fn avg_pool2d_out(
    input: &Tensor,
    kernel: [i64; 2],
    stride: [i64; 2],
    padding: [i64; 2],
    count_include_pad: bool,
    divisor: Option<i64>,
    output: &Tensor,
    kernel_fn: impl FnOnce(&Averages, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    if output.numel() == 0 {
        return Ok(());
    }
    let params = Pool2dParams { kernel, stride, padding, dilation: [1, 1] };
    let averages = Averages::Fixed { params, count_include_pad, divisor };
    with_contiguous([input], &[output], |[input], outputs| kernel_fn(&averages, input, outputs[0]))
}

/// `avg_pool2d_backward.grad_input` with the kernel of a backend, which gets the windows, the gradient of
/// the output and that of the input, like the kernel of [`avg_pool2d_out`].
#[allow(clippy::too_many_arguments)]
pub fn avg_pool2d_backward_out(
    grad_output: &Tensor,
    input: &Tensor,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    count_include_pad: bool,
    divisor: Option<i64>,
    grad_input: &Tensor,
    kernel: impl FnOnce(&Averages, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    let params = read_params(kernel_size, stride, padding, divisor)?;
    torch_check!(
        input.dtype() == grad_output.dtype(),
        "expected dtype {} for `gradOutput` but got dtype {}",
        input.dtype(),
        grad_output.dtype()
    );
    if grad_input.numel() == 0 {
        return Ok(());
    }
    let averages = Averages::Fixed { params, count_include_pad, divisor };
    with_contiguous([grad_output], &[grad_input], |[grad_output], outputs| {
        kernel(&averages, grad_output, outputs[0])
    })
}
