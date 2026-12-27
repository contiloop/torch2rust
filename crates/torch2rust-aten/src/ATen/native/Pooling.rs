// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Pooling.cpp

//! Poolings that consist of others.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, torch_check};

pub fn adaptive_avg_pool1d(self_: &Tensor, output_size: &[i64]) -> Result<Tensor> {
    let dim = self_.dim();
    torch_check!((2..4).contains(&dim), "Expected 2D or 3D tensor, but got {dim}D tensor");
    torch_check!(
        output_size.len() == 1,
        "adaptive_avg_pool1d(): argument 'output_size' must be a single int, got length {}",
        output_size.len()
    );
    let unsqueezed = ops::unsqueeze::call(self_, -2)?;
    let output = ops::adaptive_avg_pool2d::call(&unsqueezed, &[1, output_size[0]])?;
    ops::squeeze_dim::call(&output, -2)
}

pub fn max_pool2d(
    self_: &Tensor,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    ceil_mode: bool,
) -> Result<Tensor> {
    ops::max_pool2d_with_indices::call(self_, kernel_size, stride, padding, dilation, ceil_mode)
        .map(|(output, _)| output)
}

fn pool1d_args(
    input: &Tensor,
    kernel: &[i64],
    stride: &[i64],
    padding: &[i64],
) -> Result<(i64, i64, i64)> {
    let dim = input.dim();
    torch_check!((2..4).contains(&dim), "Expected 2D or 3D tensor, but got {dim}D tensor");
    let stride = if stride.is_empty() { kernel } else { stride };
    torch_check!(
        kernel.len() == 1 && stride.len() == 1 && padding.len() == 1,
        "pool1d: kernel_size, stride and padding must each contain one integer"
    );
    Ok((kernel[0], stride[0], padding[0]))
}

pub fn avg_pool1d(
    input: &Tensor,
    kernel: &[i64],
    stride: &[i64],
    padding: &[i64],
    ceil_mode: bool,
    count_include_pad: bool,
) -> Result<Tensor> {
    let (k, s, p) = pool1d_args(input, kernel, stride, padding)?;
    let x = ops::unsqueeze::call(input, -2)?;
    let y =
        ops::avg_pool2d::call(&x, &[1, k], &[1, s], &[0, p], ceil_mode, count_include_pad, None)?;
    ops::squeeze_dim::call(&y, -2)
}

pub fn max_pool1d_with_indices(
    input: &Tensor,
    kernel: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    ceil_mode: bool,
) -> Result<(Tensor, Tensor)> {
    let (k, s, p) = pool1d_args(input, kernel, stride, padding)?;
    torch_check!(dilation.len() == 1, "max_pool1d: dilation must contain one integer");
    let x = ops::unsqueeze::call(input, -2)?;
    let (y, i) = ops::max_pool2d_with_indices::call(
        &x,
        &[1, k],
        &[1, s],
        &[0, p],
        &[1, dilation[0]],
        ceil_mode,
    )?;
    Ok((ops::squeeze_dim::call(&y, -2)?, ops::squeeze_dim::call(&i, -2)?))
}

pub fn max_pool1d(
    input: &Tensor,
    kernel: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    ceil_mode: bool,
) -> Result<Tensor> {
    if input.device().is_cpu() && !input.is_floating_point() {
        return Err(crate::dispatch_macros::dtype_not_implemented(
            "max_pool1d_impl",
            input.dtype(),
        ));
    }
    max_pool1d_with_indices(input, kernel, stride, padding, dilation, ceil_mode).map(|pair| pair.0)
}

pub fn adaptive_max_pool1d(input: &Tensor, size: &[i64]) -> Result<(Tensor, Tensor)> {
    torch_check!(
        (2..4).contains(&input.dim()) && size.len() == 1,
        "adaptive_max_pool1d: expected 2D or 3D input and one output size"
    );
    let x = ops::unsqueeze::call(input, -2)?;
    let (y, i) = ops::adaptive_max_pool2d::call(&x, &[1, size[0]])?;
    Ok((ops::squeeze_dim::call(&y, -2)?, ops::squeeze_dim::call(&i, -2)?))
}

/// The MPS operator does not save indices. Recompute them on the input
/// device and let the indexed backward distribute the incoming gradient.
pub fn max_pool2d_backward(
    grad: &Tensor,
    input: &Tensor,
    kernel: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    ceil: bool,
) -> Result<Tensor> {
    let (_, indices) =
        ops::max_pool2d_with_indices::call(input, kernel, stride, padding, dilation, ceil)?;
    ops::max_pool2d_with_indices_backward::call(
        grad, input, kernel, stride, padding, dilation, ceil, &indices,
    )
}
