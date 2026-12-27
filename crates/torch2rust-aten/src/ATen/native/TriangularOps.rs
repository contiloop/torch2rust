// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/TriangularOps.cpp

//! The upper and lower triangle of matrices.

use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{Result, torch_check};

/// The gradient of the sum of the diagonal.
pub fn trace_backward(grad: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    torch_check!(sizes.len() == 2, "expected matrix input");
    let (dtype, device) = (Some(grad.dtype()), Some(grad.device()));
    let result = ops::zeros::call(sizes, dtype, None, device, None)?;
    ops::copy_::call(&ops::diagonal::call(&result, 0, 0, 1)?, grad, false)?;
    Ok(result)
}

pub fn triangle_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _diagonal: i64,
) -> Result<()> {
    torch_check!(self_.dim() >= 2, "tril and triu: input tensor must have at least 2 dimensions");
    outputs.set_output_raw_strided(0, &self_.sizes(), None, self_.options())
}
