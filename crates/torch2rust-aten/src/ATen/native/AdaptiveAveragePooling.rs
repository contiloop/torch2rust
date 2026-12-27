// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/AdaptiveAveragePooling.cpp
//   merged  aten/src/ATen/native/AdaptiveAveragePooling3d.cpp

//! The means of as many windows as the output shall have elements.

use crate::native::pool::{Averages, with_contiguous};
use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, torch_check};

pub fn adaptive_avg_pool2d(input: &Tensor, output_size: &[i64]) -> Result<Tensor> {
    torch_check!(output_size.len() == 2, "adaptive_avg_pool2d: output_size must be 2");
    torch_check!(
        output_size.iter().all(|size| *size >= 0),
        "adaptive_avg_pool2d: elements of output_size must be greater than or equal to 0 but \
         received {output_size:?}"
    );
    if *output_size != [1, 1] {
        return ops::_adaptive_avg_pool2d::call(input, output_size);
    }
    // A single window is the whole image.
    let output = ops::mean_dim::call(input, Some(&[-1, -2]), true, None)?;
    if input.suggest_memory_format() == MemoryFormat::ChannelsLast {
        let (n, c) = (input.try_size(0)?, input.try_size(1)?);
        ops::as_strided_::call(&output, &[n, c, 1, 1], &[c, 1, c, c], None)?;
    }
    Ok(output)
}

/// `_adaptive_avg_pool2d` with the kernel of a backend, which is that of `avg_pool2d`.
pub fn _adaptive_avg_pool2d(
    input: &Tensor,
    output_size: &[i64],
    kernel: impl FnOnce(&Averages, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    let options = input.options();
    let (dtype, device) = (options.dtype_opt, options.device_opt);
    let output = ops::empty::call(&[0], dtype, None, device, None, None)?;
    adaptive_avg_pool2d_out(input, output_size, &output, kernel)
}

/// `adaptive_avg_pool2d.out` with the kernel of a backend, which is that of `avg_pool2d`.
pub fn adaptive_avg_pool2d_out(
    input: &Tensor,
    output_size: &[i64],
    output: &Tensor,
    kernel: impl FnOnce(&Averages, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(output_size.len() == 2, "adaptive_avg_pool2d: output_size must be 2");
    let mut size = input.sizes();
    let rank = size.len();
    torch_check!(
        matches!(rank, 3 | 4),
        "adaptive_avg_pool2d(): Expected 3D or 4D tensor, but got {size:?}"
    );
    torch_check!(
        size[rank - 2..].iter().all(|length| *length > 0),
        "adaptive_avg_pool2d(): Expected input to have non-zero size for non-batch dimensions, but \
         input has sizes {size:?}"
    );
    size[rank - 2..].copy_from_slice(output_size);
    let is_cuda = input.device().is_cuda();
    let is_empty = size.contains(&0);
    torch_check!(
        input.dtype() == output.dtype() || (is_cuda && is_empty),
        "expected dtype {} for `output` but got dtype {}",
        input.dtype(),
        output.dtype()
    );
    let format = (rank == 4).then(|| input.suggest_memory_format());
    // On CUDA, an output of the right size keeps its strides, except that images with their channels
    // last get one like them.
    let keeps_strides = is_cuda
        && *output.sizes() == *size
        && (format != Some(MemoryFormat::ChannelsLast)
            || output.is_contiguous(MemoryFormat::ChannelsLast));
    if !keeps_strides {
        ops::resize_::call(output, &size, format)?;
    }
    if output.numel() > 0 {
        with_contiguous([input], &[output], |[input], outputs| {
            kernel(&Averages::Adaptive, input, outputs[0])
        })?;
    }
    Ok(output.shallow_clone())
}

/// `_adaptive_avg_pool2d_backward` with the kernel of a backend, which is that of
/// `avg_pool2d_backward`.
pub fn _adaptive_avg_pool2d_backward(
    grad_output: &Tensor,
    input: &Tensor,
    kernel: impl FnOnce(&Averages, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    const NAME: &str = "adaptive_avg_pool2d_backward";
    let (grad_size, size) = (grad_output.sizes(), input.sizes());
    let rank = grad_size.len();
    torch_check!(
        grad_size.iter().skip(1).all(|length| *length > 0),
        "{NAME}(): Expected grad_output to have non-zero size for non-batch dimensions, but \
         grad_output has sizes {grad_size:?}"
    );
    torch_check!(
        size.len() == rank,
        "{NAME}: Expected dimensions {} for `grad_output` but got dimensions {rank}",
        size.len()
    );
    torch_check!(matches!(rank, 3 | 4), "{NAME}: Expected 3D or 4D tensor, but got {size:?}");
    torch_check!(
        input.dtype() == grad_output.dtype(),
        "{NAME}: Expected dtype {} for `grad_output` but got dtype {}",
        input.dtype(),
        grad_output.dtype()
    );
    // The original trusts the caller.
    torch_check!(
        size[..rank - 2] == grad_size[..rank - 2],
        "{NAME}: Expected the same images in the input and `grad_output`, but got {size:?} and \
         {grad_size:?}"
    );
    let options = input.options();
    let format = input.suggest_memory_format();
    let (dtype, device) = (options.dtype_opt, options.device_opt);
    let grad_input = ops::empty::call(&size, dtype, None, device, None, None)?;
    // On CUDA, a gradient that has both layouts at once stays as it is.
    if !(input.device().is_cuda() && grad_input.is_contiguous(format)) {
        grad_input.as_impl().update_meta(|meta| meta.empty_tensor_restride(format))?;
    }
    if grad_input.numel() > 0 {
        with_contiguous([grad_output], &[&grad_input], |[grad_output], outputs| {
            kernel(&Averages::Adaptive, grad_output, outputs[0])
        })?;
    }
    Ok(grad_input)
}

pub fn adaptive_avg_pool3d(input: &Tensor, output_size: &[i64]) -> Result<Tensor> {
    torch_check!(output_size.len() == 3, "adaptive_avg_pool3d: output_size must be 3");
    torch_check!(
        output_size.iter().all(|size| *size >= 0),
        "adaptive_avg_pool3d: elements of output_size must be greater than or equal to 0 but \
         received {output_size:?}"
    );
    if *output_size == [1, 1, 1] {
        let output = ops::mean_dim::call(input, Some(&[-1, -2, -3]), true, None)?;
        if input.suggest_memory_format() == MemoryFormat::ChannelsLast3d {
            let (n, c) = (input.try_size(0)?, input.try_size(1)?);
            ops::as_strided_::call(&output, &[n, c, 1, 1, 1], &[c, 1, c, c, c], None)?;
        }
        return Ok(output);
    }
    ops::_adaptive_avg_pool3d::call(input, output_size)
}

pub fn _adaptive_avg_pool3d(
    input: &Tensor,
    output_size: &[i64],
    kernel: impl FnOnce(&Averages<3>, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    let options = input.options();
    let (dtype, device) = (options.dtype_opt, options.device_opt);
    let output = ops::empty::call(&[0], dtype, None, device, None, None)?;
    adaptive_avg_pool3d_out(input, output_size, &output, kernel)
}

pub fn adaptive_avg_pool3d_out(
    input: &Tensor,
    output_size: &[i64],
    output: &Tensor,
    kernel: impl FnOnce(&Averages<3>, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(output_size.len() == 3, "adaptive_avg_pool3d: output_size must be 3");
    let mut size = input.sizes();
    let rank = size.len();
    for (i, &len) in size.iter().enumerate().skip(1) {
        torch_check!(
            len > 0,
            "adaptive_avg_pool3d(): Expected input to have non-zero size for non-batch \
             dimensions, but input has sizes {size:?} with dimension {i} being empty"
        );
    }
    torch_check!(
        matches!(rank, 4 | 5),
        "adaptive_avg_pool3d(): Expected 4D or 5D tensor, but got {size:?}"
    );
    torch_check!(
        input.dtype() == output.dtype(),
        "expected dtype {} for `output` but got dtype {}",
        input.dtype(),
        output.dtype()
    );
    torch_check!(
        output_size.iter().all(|s| *s >= 0),
        "adaptive_avg_pool3d: elements of output_size must be greater than or equal to 0"
    );
    size[rank - 3..].copy_from_slice(output_size);
    ops::resize_::call(output, &size, None)?;
    if output.numel() > 0 {
        with_contiguous([input], &[output], |[input], outputs| {
            kernel(&Averages::Adaptive, input, outputs[0])
        })?;
    }
    Ok(output.shallow_clone())
}

pub fn adaptive_avg_pool3d_backward_out(
    grad_output: &Tensor,
    input: &Tensor,
    grad_input: &Tensor,
    kernel: impl FnOnce(&Averages<3>, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    const NAME: &str = "adaptive_avg_pool3d_backward";
    let (grad_size, size) = (grad_output.sizes(), input.sizes());
    let rank = grad_size.len();
    torch_check!(
        grad_size.iter().skip(1).all(|length| *length > 0),
        "{NAME}(): Expected grad_output to have non-zero size for non-batch dimensions, but \
         grad_output has sizes {grad_size:?}"
    );
    torch_check!(
        size.len() == rank,
        "{NAME}: Expected dimensions {} for `grad_output` but got dimensions {rank}",
        size.len()
    );
    torch_check!(matches!(rank, 4 | 5), "{NAME}: Expected 4D or 5D tensor, but got {size:?}");
    torch_check!(
        input.dtype() == grad_output.dtype(),
        "{NAME}: Expected dtype {} for `grad_output` but got dtype {}",
        input.dtype(),
        grad_output.dtype()
    );
    torch_check!(
        size[..rank - 3] == grad_size[..rank - 3],
        "{NAME}: Expected the same volumes in the input and `grad_output`, but got {size:?} and \
         {grad_size:?}"
    );
    ops::resize_::call(grad_input, &size, None)?;
    if grad_input.numel() > 0
        && grad_input.device().is_cpu()
        && !grad_input.is_contiguous(MemoryFormat::Contiguous)
    {
        // AdaptiveAveragePooling3d.cpp zeroes the view, then indexes the gradient
        // from its first element with contiguous strides. Do this in private
        // storage so holes belonging to another view are never overwritten.
        let opts = grad_input.options();
        let scratch = ops::empty_strided::call(
            &size,
            &grad_input.strides(),
            opts.dtype_opt,
            None,
            opts.device_opt,
            None,
        )?;
        ops::zero_::call(&scratch)?;
        let strides = torch2rust_c10::strides::contiguous_strides(&size)?;
        let dense = ops::as_strided::call(&scratch, &size, &strides, None)?;
        let grad = ops::contiguous::call(grad_output, MemoryFormat::Contiguous)?;
        kernel(&Averages::Adaptive, &grad, &dense)?;
        ops::copy_::call(grad_input, &scratch, false)?;
    } else if grad_input.numel() > 0 {
        with_contiguous([grad_output], &[grad_input], |[grad_output], outputs| {
            kernel(&Averages::Adaptive, grad_output, outputs[0])
        })?;
    }
    Ok(grad_input.shallow_clone())
}

pub fn _adaptive_avg_pool3d_backward(
    grad_output: &Tensor,
    input: &Tensor,
    kernel: impl FnOnce(&Averages<3>, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    let options = input.options();
    let (dtype, device) = (options.dtype_opt, options.device_opt);
    let grad_input = ops::empty::call(&input.sizes(), dtype, None, device, None, None)?;
    adaptive_avg_pool3d_backward_out(grad_output, input, &grad_input, kernel)
}
