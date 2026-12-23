// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/TriangularOps.cpp (missing: compute_triu_tril, trace_backward, which belong to the kernels and to later stages)

//! The upper and lower triangle of matrices.

use crate::{StructuredOutputs, Tensor};
use torch2rust_c10::{Result, torch_check};

pub fn triangle_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _diagonal: i64,
) -> Result<()> {
    torch_check!(self_.dim() >= 2, "tril and triu: input tensor must have at least 2 dimensions");
    outputs.set_output_raw_strided(0, &self_.sizes(), None, self_.options())
}
