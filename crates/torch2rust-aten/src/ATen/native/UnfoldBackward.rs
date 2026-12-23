// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/UnfoldBackward.cpp
//   replaced aten/src/ATen/native/UnfoldBackward.h

//! The gradient of `unfold`.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, Scalar, ScalarType, maybe_wrap_dim};

/// `unfold_backward` for every backend. An element of the input lies in several windows, so the
/// gradients of the windows are added at its place. The original has a kernel of its own for that.
pub fn unfold_backward(
    grad_in: &Tensor,
    input_sizes: &[i64],
    dim: i64,
    size: i64,
    step: i64,
) -> Result<Tensor> {
    let (dtype, device) = (Some(grad_in.dtype()), Some(grad_in.device()));
    let result = ops::zeros::call(input_sizes, dtype, None, device, None)?;
    if input_sizes.is_empty() {
        return ops::add_::call(&result, &ops::sum::call(grad_in, None)?, Scalar::Long(1));
    }
    let dim = maybe_wrap_dim(dim, input_sizes.len() as i64, true)?;
    let length = Scalar::Long(input_sizes[dim as usize]);
    let places = ops::arange::call(length, Some(ScalarType::Long), None, device, None)?;
    let places = ops::reshape::call(&ops::unfold::call(&places, 0, size, step)?, &[-1])?;
    // The windows and the places in them become one dimension.
    let windows = ops::movedim_int::call(grad_in, -1, dim + 1)?;
    let windows = ops::flatten::call(&windows, dim, dim + 1)?;
    ops::index_add_::call(&result, dim, &places, &windows, Scalar::Long(1))
}
