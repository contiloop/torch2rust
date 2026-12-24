// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Pooling.cpp (missing: pooling over one and three dimensions)

//! Poolings that consist of others.

use crate::{Tensor, ops};
use torch2rust_c10::Result;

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
