// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/Cross.cpp
//   merged aten/src/ATen/native/Cross.h

//! The vector product in three dimensions.

use crate::dispatch_macros::dtype_not_implemented;
use crate::expand_utils::infer_size;
use crate::memory_overlap::{assert_no_internal_overlap, assert_no_overlap};
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::maybe_wrap_dim;
use torch2rust_c10::{Result, Scalar, ScalarType, torch_check, torch_error, torch_warn_once};

pub fn linalg_cross_shape(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    other: &Tensor,
    dim: i64,
) -> Result<()> {
    torch_check!(
        input.dim() == other.dim(),
        "linalg.cross: inputs must have the same number of dimensions."
    );
    let (length, other_length) = (input.try_size(dim)?, other.try_size(dim)?);
    torch_check!(
        length == 3 && other_length == 3,
        "linalg.cross: inputs dimension {dim} must have length 3. Got {length} and {other_length}"
    );
    outputs.set_output_raw_strided(
        0,
        &infer_size(&input.sizes(), &other.sizes())?,
        None,
        input.options(),
    )
}

/// `linalg_cross.out` for every backend, as two products and a difference for each component.
pub fn linalg_cross_out(input: &Tensor, other: &Tensor, dim: i64, out: &Tensor) -> Result<()> {
    assert_no_internal_overlap(&out.meta())?;
    assert_no_overlap(out, input)?;
    assert_no_overlap(out, other)?;
    let dim = maybe_wrap_dim(dim, input.dim(), true)?;
    if out.numel() == 0 {
        return Ok(());
    }
    if matches!(out.dtype(), ScalarType::Bool | ScalarType::ComplexHalf) {
        return Err(dtype_not_implemented("cross", out.dtype()));
    }
    let part = |tensor: &Tensor, index: i64| tensor.try_select(dim, index);
    for (index, next, last) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        let first = ops::mul::call(&part(input, next)?, &part(other, last)?)?;
        let second = ops::mul::call(&part(input, last)?, &part(other, next)?)?;
        ops::sub_out::call(&first, &second, Scalar::Long(1), &part(out, index)?)?;
    }
    Ok(())
}

/// Without a dimension, it is the first one with three elements.
fn default_cross_dim(dim: Option<i64>, sizes: &[i64]) -> Result<i64> {
    dim.or_else(|| sizes.iter().position(|size| *size == 3).map(|dim| dim as i64))
        .ok_or_else(|| torch_error!(Runtime, "no dimension of size 3 in input"))
}

pub fn cross(input: &Tensor, other: &Tensor, dim: Option<i64>) -> Result<Tensor> {
    if dim.is_none() {
        torch_warn_once!(
            "Using torch.cross without specifying the dim arg is deprecated.\nPlease either pass the \
             dim explicitly or simply use torch.linalg.cross.\nThe default value of dim will change to \
             agree with that of linalg.cross in a future release."
        );
    }
    ops::linalg_cross::call(input, other, default_cross_dim(dim, &input.sizes())?)
}

pub fn cross_out(input: &Tensor, other: &Tensor, dim: Option<i64>, out: &Tensor) -> Result<Tensor> {
    ops::linalg_cross_out::call(input, other, default_cross_dim(dim, &input.sizes())?, out)
}
