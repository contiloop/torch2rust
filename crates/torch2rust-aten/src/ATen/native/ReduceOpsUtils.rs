// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/ReduceOpsUtils.h (missing: upper_bound, lower_bound, restride_dim, _dimreduce_setup, _dimreduce_return_trivial, integer_upcast, zero_numel_tensor_resize)

//! What reductions share: the shape of the result, and the iterator for the kernel.

use crate::native::resize::resize_output;
use crate::wrap_dim_utils::{DimMask, dim_list_to_bitset, maybe_wrap_dims};
use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{
    DimVector, Result, ScalarType, TensorOptions, torch_check, torch_check_index,
};

/// The dimensions to reduce. No list means all of them, and so does an empty one unless
/// `allow_empty_dims` is set.
pub fn make_dim_mask(dims: Option<&[i64]>, rank: i64, allow_empty_dims: bool) -> Result<DimMask> {
    match dims {
        Some(dims) if !dims.is_empty() || allow_empty_dims => dim_list_to_bitset(dims, rank),
        _ => Ok(DimMask::ALL),
    }
}

pub fn shape_from_dim_mask(self_: &Tensor, mask: DimMask, keepdim: bool) -> DimVector {
    let sizes = self_.sizes();
    let length = |(dim, size): (usize, &i64)| match (mask.has(dim), keepdim) {
        (false, _) => Some(*size),
        (true, true) => Some(1),
        (true, false) => None,
    };
    sizes.iter().enumerate().filter_map(length).collect()
}

pub fn get_reduction_shape(
    self_: &Tensor,
    dims: &[i64],
    keepdim: bool,
    allow_empty_dims: bool,
) -> Result<DimVector> {
    let mask = make_dim_mask(Some(dims), self_.dim(), allow_empty_dims)?;
    Ok(shape_from_dim_mask(self_, mask, keepdim))
}

pub(crate) fn with_dtype(self_: &Tensor, dtype: ScalarType) -> TensorOptions {
    TensorOptions { dtype_opt: Some(dtype), ..self_.options() }
}

/// Sets the output of a reduction (`resize_reduction`).
pub fn resize_reduction(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dims: Option<&[i64]>,
    keepdim: bool,
    out_dtype: ScalarType,
    allow_empty_dims: bool,
) -> Result<()> {
    let mut dims: DimVector = match dims {
        Some(dims) => dims.into(),
        None => (0..self_.dim()).collect(),
    };
    maybe_wrap_dims(&mut dims, self_.dim())?;
    let shape = get_reduction_shape(self_, &dims, keepdim, allow_empty_dims)?;
    outputs.set_output_raw_strided(0, &shape, None, with_dtype(self_, out_dtype))
}

/// Sets the values and the indices of `max.dim` and the like.
pub fn resize_reduction_with_indices(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    dims: &[i64],
    keepdim: bool,
    out_dtype: ScalarType,
) -> Result<()> {
    let shape = get_reduction_shape(self_, dims, keepdim, false)?;
    outputs.set_output_raw_strided(0, &shape, None, with_dtype(self_, out_dtype))?;
    outputs.set_output_raw_strided(1, &shape, None, with_dtype(self_, ScalarType::Long))
}

/// The result with a dimension of length one and stride zero for every one that it lost
/// (`review_reduce_result`).
pub fn review_reduce_result(
    result: &Tensor,
    rank: i64,
    mask: DimMask,
    keepdim: bool,
) -> Result<Tensor> {
    if keepdim {
        return Ok(result.shallow_clone());
    }
    let (mut sizes, mut strides) = (result.sizes(), result.strides());
    for dim in (0..rank as usize).filter(|dim| mask.has(*dim)) {
        sizes.insert(dim, 1);
        strides.insert(dim, 0);
    }
    ops::as_strided::call(result, &sizes, &strides, None)
}

/// The iterator for a reduction to `result`, which has the right shape. The input is converted to
/// `in_dtype` first. The reduced dimensions are the innermost loops, and the strides of the output are
/// 0 there.
pub fn make_reduction(
    self_: &Tensor,
    result: &Tensor,
    dims: Option<&[i64]>,
    keepdim: bool,
    in_dtype: ScalarType,
) -> Result<TensorIterator> {
    let mask = make_dim_mask(dims, self_.dim(), false)?;
    let viewed = review_reduce_result(result, self_.dim(), mask, keepdim)?;
    let input = ops::to_dtype::call(self_, in_dtype, false, false, None)?;
    TensorIteratorConfig::reduce_op(&[&viewed], &input).build()
}

/// Like [`make_reduction`], for a result that may still have another shape.
pub fn make_reduction_resizing(
    self_: &Tensor,
    result: &Tensor,
    dims: Option<&[i64]>,
    keepdim: bool,
    dtype: ScalarType,
) -> Result<TensorIterator> {
    let mask = make_dim_mask(dims, self_.dim(), false)?;
    resize_output(result, &shape_from_dim_mask(self_, mask, keepdim))?;
    make_reduction(self_, result, dims, keepdim, dtype)
}

/// Fails for a dimension without elements, for operators that need at least one.
pub fn zero_numel_check_dims(self_: &Tensor, dim: i64, name: &str) -> Result<()> {
    if self_.dim() == 0 {
        torch_check_index!(
            dim == 0 || dim == -1,
            "{name}: Expected reduction dim -1 or 0 for scalar but got {dim}"
        );
        return Ok(());
    }
    torch_check_index!(
        self_.try_size(dim)? != 0,
        "{name}: Expected reduction dim {dim} to have non-zero size."
    );
    Ok(())
}

pub fn zero_numel_check_dim_list(self_: &Tensor, dims: &[i64], name: &str) -> Result<()> {
    torch_check!(
        !dims.is_empty(),
        "{name}: Expected reduction dim to be specified for input.numel() == 0. Specify the \
         reduction dim with the 'dim' argument."
    );
    dims.iter().try_for_each(|dim| zero_numel_check_dims(self_, *dim, name))
}

/// The type of a sum: that of the input, or `int64` for integers.
pub fn get_dtype_from_self(self_: &Tensor, dtype: Option<ScalarType>) -> ScalarType {
    let own = self_.dtype();
    dtype.unwrap_or(if own.is_integral_type(true) { ScalarType::Long } else { own })
}
