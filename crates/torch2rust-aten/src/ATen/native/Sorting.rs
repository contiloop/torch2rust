// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Sorting.cpp (missing: operators outside selection.rs)

//! `sort` and `topk`.

use crate::expand_utils::infer_dense_strides;
use crate::native::reduce_ops_utils::with_dtype;
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{DimVector, Result, ScalarType, maybe_wrap_dim, torch_check};

pub fn topk_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    k: i64,
    dim: i64,
    _largest: bool,
    _sorted: bool,
) -> Result<()> {
    let dim = maybe_wrap_dim(dim, self_.dim(), true)? as usize;
    let mut sizes = self_.sizes();
    torch_check!(
        k >= 0 && k <= sizes.get(dim).copied().unwrap_or(1),
        "selected index k out of range"
    );
    torch_check!(!self_.is_complex(), "topk does not support complex dtypes");
    torch_check!(self_.dtype() != ScalarType::Bool, "topk does not support bool dtypes");
    if let Some(size) = sizes.get_mut(dim) {
        *size = k;
    }
    outputs.set_output_raw_strided(0, &sizes, None, self_.options())?;
    outputs.set_output_raw_strided(1, &sizes, None, with_dtype(self_, ScalarType::Long))
}

pub fn sort_stable_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _stable: Option<bool>,
    dim: i64,
    _descending: bool,
) -> Result<()> {
    maybe_wrap_dim(dim, self_.dim(), true)?;
    torch_check!(!self_.is_complex(), "Sort does not support complex dtypes");
    let meta = self_.meta();
    let strides = if meta.is_non_overlapping_and_dense() {
        DimVector::from_slice(meta.strides())
    } else {
        infer_dense_strides(meta.sizes(), meta.strides())
    };
    let options = [self_.options(), with_dtype(self_, ScalarType::Long)];
    for (index, options) in options.into_iter().enumerate() {
        outputs.set_output_raw_strided(index, meta.sizes(), Some(&strides), options)?;
    }
    Ok(())
}

/// `topk.values` with the kernel of a backend, which gets the input, `k`, the dimension, `largest`,
/// `sorted`, the values and the indices. The input has a dimension, and there is a value to find.
#[allow(clippy::too_many_arguments)]
pub fn topk_out(
    self_: &Tensor,
    k: i64,
    dim: i64,
    largest: bool,
    sorted: bool,
    values: &Tensor,
    indices: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, i64, bool, bool, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    if self_.dim() == 0 {
        ops::copy_::call(values, self_, false)?;
        ops::zero_::call(indices)?;
        return Ok(());
    }
    if values.numel() == 0 {
        return Ok(());
    }
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    kernel(self_, k, dim, largest, sorted, values, indices)
}

/// `sort.values_stable` with the kernel of a backend, which gets the input, the dimension and
/// whether to sort in descending order, whether the order of equal elements must stay, the values
/// and the indices. The values are a copy of the input already.
pub fn sort_stable_out(
    self_: &Tensor,
    stable: Option<bool>,
    dim: i64,
    descending: bool,
    values: &Tensor,
    indices: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, bool, bool, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    ops::copy_::call(values, self_, false)?;
    if self_.dim() == 0 {
        ops::zero_::call(indices)?;
        return Ok(());
    }
    if self_.numel() == 0 {
        return Ok(());
    }
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    kernel(self_, dim, descending, stable.unwrap_or(false), values, indices)
}

pub fn sort(self_: &Tensor, dim: i64, descending: bool) -> Result<(Tensor, Tensor)> {
    ops::sort_stable::call(self_, Some(false), dim, descending)
}

pub fn sort_values(
    self_: &Tensor,
    dim: i64,
    descending: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<(Tensor, Tensor)> {
    ops::sort_values_stable::call(self_, Some(false), dim, descending, values, indices)
}

pub fn argsort_out(
    x: &Tensor,
    stable: bool,
    dim: i64,
    descending: bool,
    out: &Tensor,
) -> Result<Tensor> {
    let values = ops::empty::call(&[0], Some(x.dtype()), None, Some(x.device()), None, None)?;
    Ok(ops::sort_values_stable::call(x, Some(stable), dim, descending, &values, out)?.1)
}

pub fn msort_out(x: &Tensor, out: &Tensor) -> Result<Tensor> {
    let indices =
        ops::empty::call(&[0], Some(ScalarType::Long), None, Some(x.device()), None, None)?;
    Ok(sort_values(x, 0, false, out, &indices)?.0)
}
