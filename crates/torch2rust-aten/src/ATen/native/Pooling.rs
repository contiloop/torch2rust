// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Pooling.cpp (missing: pooling over one and three dimensions)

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
