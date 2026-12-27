// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/TensorShape.h (missing: checks for _chunk_cat)
//   partial aten/src/ATen/native/TensorShape.cpp (missing: operators outside selection.rs, sparse and quantized paths, names)
//   partial aten/src/ATen/native/AutogradComposite.cpp (missing: _fw_primal, _make_dual, _unpack_dual, _new_zeros_with_same_feature_meta, _has_same_storage_numel)

//! Other views of the same memory, and tensors that are joined.
//!
//! A view shares the storage and the version counter of its base, so a change through one is visible
//! through the other and is counted for both.

use crate::expand_utils::infer_expand_geometry;
use crate::infer_size::infer_size;
use crate::memory_overlap::{assert_no_internal_overlap, assert_no_overlap};
use crate::native::reduce_ops_utils::with_dtype;
use crate::native::resize::{check_strided, resize_output};
use crate::native::type_properties::result_type;
use crate::operands::KernelOperands;
use crate::tensor_utils::compute_stride;
use crate::wrap_dim_utils::{DimMask, dim_list_to_bitset, legacy_cat_wrap_dim};
use crate::{StructuredOutputs, Tensor, ops};
use std::sync::Arc;
use torch2rust_c10::{
    Access, DimVector, MemoryFormat, Result, ScalarType, TensorImpl, TensorMeta, TensorOptions,
    can_cast, maybe_wrap_dim, torch_check, torch_check_index, torch_check_type, torch_check_value,
};

/// A tensor with the memory of `base`, whose metadata `meta` is. The caller has checked the bounds.
pub(crate) fn new_view(
    base: &Tensor,
    meta: &TensorMeta,
    dtype: ScalarType,
    sizes: &[i64],
    strides: &[i64],
    storage_offset: i64,
) -> Result<Tensor> {
    let mut view = TensorImpl::new_view(meta.storage()?.clone(), meta.key_set(), dtype);
    view.get_mut().set_sizes_and_strides(sizes, strides, Some(storage_offset))?;
    view.set_version_counter(base.as_impl().version_counter())?;
    Ok(Tensor::from_impl(Arc::new(view)))
}

/// The kernel of `as_strided` for every device.
pub fn as_strided(
    self_: &Tensor,
    size: &[i64],
    stride: &[i64],
    storage_offset: Option<i64>,
) -> Result<Tensor> {
    let meta = self_.meta();
    let storage_offset = storage_offset.unwrap_or(meta.storage_offset());
    check_strided(&meta, size, stride, storage_offset)?;
    new_view(self_, &meta, meta.dtype(), size, stride, storage_offset)
}

/// The kernel of `view` for every device.
pub fn view(self_: &Tensor, size: &[i64]) -> Result<Tensor> {
    let view = _unsafe_view(self_, size)?;
    view.as_impl().set_version_counter(self_.as_impl().version_counter())?;
    Ok(view)
}

/// Like `view`, for an argument that nobody uses afterwards. The result is no view for autograd, and
/// it has a version of its own.
pub fn _unsafe_view(self_: &Tensor, size: &[i64]) -> Result<Tensor> {
    let meta = self_.meta();
    let size = infer_size(size, meta.numel())?;
    let strides = compute_stride(meta.sizes(), meta.strides(), &size);
    let strides = strides.ok_or_else(|| {
        torch2rust_c10::torch_error!(
            Runtime,
            "view size is not compatible with input tensor's size and stride (at least one dimension \
             spans across two contiguous subspaces). Use .reshape(...) instead."
        )
    })?;
    let mut view = TensorImpl::new_view(meta.storage()?.clone(), meta.key_set(), meta.dtype());
    view.get_mut().set_sizes_and_strides(&size, &strides, Some(meta.storage_offset()))?;
    Ok(Tensor::from_impl(Arc::new(view)))
}

/// The kernel of `_reshape_alias` for every device.
pub fn _reshape_alias(self_: &Tensor, size: &[i64], stride: &[i64]) -> Result<Tensor> {
    let meta = self_.meta();
    new_view(self_, &meta, meta.dtype(), size, stride, meta.storage_offset())
}

pub fn alias(self_: &Tensor) -> Result<Tensor> {
    let meta = self_.meta();
    let (sizes, strides) = (meta.sizes(), meta.strides());
    new_view(self_, &meta, meta.dtype(), sizes, strides, meta.storage_offset())
}

pub fn detach(self_: &Tensor) -> Result<Tensor> {
    let own = self_.as_impl();
    Ok(Tensor::from_impl(Arc::new(own.shallow_copy_and_detach(own.version_counter()))))
}

/// Without a history there is nothing to detach from. The autograd crate wraps this.
pub fn detach_(self_: &Tensor) -> Result<Tensor> {
    Ok(self_.shallow_clone())
}

pub fn reshape(self_: &Tensor, shape: &[i64]) -> Result<Tensor> {
    let meta = self_.meta();
    if meta.is_contiguous(MemoryFormat::Contiguous) {
        return ops::view::call(self_, shape);
    }
    let shape = infer_size(shape, meta.numel())?;
    if let Some(strides) = compute_stride(meta.sizes(), meta.strides(), &shape) {
        return ops::_reshape_alias::call(self_, &shape, &strides);
    }
    let copy = ops::clone::call(self_, Some(MemoryFormat::Contiguous))?;
    ops::_unsafe_view::call(&copy, &shape)
}

pub fn flatten(self_: &Tensor, start_dim: i64, end_dim: i64) -> Result<Tensor> {
    let start = maybe_wrap_dim(start_dim, self_.dim(), true)? as usize;
    let end = maybe_wrap_dim(end_dim, self_.dim(), true)? as usize;
    torch_check!(start <= end, "flatten() has invalid args: start_dim cannot come after end_dim");
    if self_.dim() == 0 {
        return ops::reshape::call(self_, &[1]);
    }
    if start == end {
        return Ok(self_.shallow_clone());
    }
    let sizes = self_.sizes();
    let mut shape = DimVector::from_slice(&sizes[..start]);
    shape.push(sizes[start..=end].iter().product());
    shape.extend_from_slice(&sizes[end + 1..]);
    ops::reshape::call(self_, &shape)
}

fn exchanged(self_: &Tensor, dim0: i64, dim1: i64) -> Result<Option<(DimVector, DimVector)>> {
    let dim0 = maybe_wrap_dim(dim0, self_.dim(), true)? as usize;
    let dim1 = maybe_wrap_dim(dim1, self_.dim(), true)? as usize;
    if dim0 == dim1 {
        return Ok(None);
    }
    let (mut sizes, mut strides) = (self_.sizes(), self_.strides());
    sizes.swap(dim0, dim1);
    strides.swap(dim0, dim1);
    Ok(Some((sizes, strides)))
}

pub fn transpose(self_: &Tensor, dim0: i64, dim1: i64) -> Result<Tensor> {
    match exchanged(self_, dim0, dim1)? {
        Some((sizes, strides)) => ops::as_strided::call(self_, &sizes, &strides, None),
        None => ops::alias::call(self_),
    }
}

pub fn transpose_(self_: &Tensor, dim0: i64, dim1: i64) -> Result<Tensor> {
    match exchanged(self_, dim0, dim1)? {
        Some((sizes, strides)) => ops::as_strided_::call(self_, &sizes, &strides, None),
        None => Ok(self_.shallow_clone()),
    }
}

/// The second dimension for `t`, which leaves tensors with less than two as they are.
fn t_dim(self_: &Tensor) -> Result<i64> {
    let rank = self_.dim();
    torch_check!(rank <= 2, "t() expects a tensor with <= 2 dimensions, but self is {rank}D");
    Ok(if rank < 2 { 0 } else { 1 })
}

pub fn t(self_: &Tensor) -> Result<Tensor> {
    ops::transpose::call(self_, 0, t_dim(self_)?)
}

pub fn t_(self_: &Tensor) -> Result<Tensor> {
    ops::transpose_::call(self_, 0, t_dim(self_)?)
}

pub fn matrix_h(self_: &Tensor) -> Result<Tensor> {
    let ndim = self_.dim();
    torch_check!(
        ndim == 2 || ndim == 0,
        "tensor.H is only supported on matrices (2-D tensors). Got {ndim}-D tensor.{}",
        if ndim > 2 { " For batches of matrices, consider using tensor.mH" } else { "" }
    );
    if ndim == 0 {
        torch2rust_c10::torch_warn_once!(
            "Tensor.H is deprecated on 0-D tensors. Consider using x.conj()."
        );
        return self_.try_conj();
    }
    adjoint(self_, "H")
}

pub fn permute(self_: &Tensor, dims: &[i64]) -> Result<Tensor> {
    let meta = self_.meta();
    let rank = meta.dim() as i64;
    torch_check!(
        dims.len() == meta.dim(),
        "permute(): number of dimensions in the tensor input does not match the length of the \
         desired ordering of dimensions i.e. input.dim() = {rank} is not equal to len(dims) = {}",
        dims.len()
    );
    let (mut sizes, mut strides) = (DimVector::new(), DimVector::new());
    let mut seen = DimVector::new();
    for dim in dims {
        let dim = maybe_wrap_dim(*dim, rank, true)?;
        torch_check!(!seen.contains(&dim), "permute(): duplicate dims are not allowed.");
        seen.push(dim);
        let dim = dim as usize;
        sizes.push(meta.sizes()[dim]);
        strides.push(meta.strides()[dim]);
    }
    ops::as_strided::call(self_, &sizes, &strides, None)
}

pub fn movedim(self_: &Tensor, source: &[i64], destination: &[i64]) -> Result<Tensor> {
    torch_check!(
        source.len() == destination.len(),
        "movedim: Invalid source or destination dims: source ({source:?} dims) should contain the \
         same number of dims as destination ({destination:?} dims)"
    );
    let rank = self_.dim();
    let wrap = |dims: &[i64]| -> Result<DimVector> {
        dims.iter().map(|dim| maybe_wrap_dim(*dim, rank, true)).collect()
    };
    let (source, destination) = (wrap(source)?, wrap(destination)?);
    for (dims, name) in [(&source, "source"), (&destination, "destination")] {
        let is_repeated = (1..dims.len()).any(|i| dims[..i].contains(&dims[i]));
        torch_check!(!is_repeated, "movedim: repeated dim in `{name}` ({dims:?})");
    }
    if rank == 0 {
        return ops::alias::call(self_);
    }
    // The dimensions that do not move keep their order.
    let mut rest = (0..rank).filter(|dim| !source.contains(dim));
    let order: Option<DimVector> = (0..rank)
        .map(|place| match destination.iter().position(|dim| *dim == place) {
            Some(i) => Some(source[i]),
            None => rest.next(),
        })
        .collect();
    ops::permute::call(self_, &order.unwrap_or_default())
}

pub fn movedim_int(self_: &Tensor, source: i64, destination: i64) -> Result<Tensor> {
    ops::movedim::call(self_, &[source], &[destination])
}

pub fn expand(self_: &Tensor, size: &[i64], _implicit: bool) -> Result<Tensor> {
    let meta = self_.meta();
    torch_check!(
        size.len() >= meta.dim(),
        "expand({}{{{:?}}}, size={size:?}): the number of sizes provided ({}) must be greater or \
         equal to the number of dimensions in the tensor ({})",
        meta.dtype(),
        meta.sizes(),
        size.len(),
        meta.dim()
    );
    let (sizes, strides) = infer_expand_geometry(meta.sizes(), meta.strides(), size)?;
    ops::as_strided::call(self_, &sizes, &strides, None)
}

pub fn expand_as(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::expand::call(self_, &other.sizes(), false)
}

/// The geometry without the dimensions of length one in the set.
fn squeezed(self_: &Tensor, mask: DimMask) -> (DimVector, DimVector) {
    self_.as_impl().with_meta(|meta| {
        let dims = meta.sizes().iter().zip(meta.strides()).enumerate();
        dims.filter(|(dim, (size, _))| **size != 1 || !mask.has(*dim))
            .map(|(_, (size, stride))| (*size, *stride))
            .unzip()
    })
}

macro_rules! squeeze_ops {
    ($($name:ident, $name_:ident($self_:ident $(, $argument:ident: $ty:ty)?) => $mask:expr;)*) => { $(
        pub fn $name($self_: &Tensor $(, $argument: $ty)?) -> Result<Tensor> {
            let (sizes, strides) = squeezed($self_, $mask?);
            ops::as_strided::call($self_, &sizes, &strides, None)
        }

        pub fn $name_($self_: &Tensor $(, $argument: $ty)?) -> Result<Tensor> {
            let (sizes, strides) = squeezed($self_, $mask?);
            ops::as_strided_::call($self_, &sizes, &strides, None)
        }
    )* };
}

squeeze_ops! {
    squeeze, squeeze_(self_) => Ok::<_, torch2rust_c10::Error>(DimMask::ALL);
    squeeze_dim, squeeze__dim(self_, dim: i64) => dim_list_to_bitset(&[dim], self_.dim());
    squeeze_dims, squeeze__dims(self_, dim: &[i64]) => dim_list_to_bitset(dim, self_.dim());
}

/// The geometry with a dimension of length one at a place (`inferUnsqueezeGeometry`).
fn unsqueezed(self_: &Tensor, dim: i64) -> Result<(DimVector, DimVector)> {
    let dim = maybe_wrap_dim(dim, self_.dim() + 1, true)? as usize;
    let (mut sizes, mut strides) = (self_.sizes(), self_.strides());
    let stride = if dim < sizes.len() { sizes[dim] * strides[dim] } else { 1 };
    sizes.insert(dim, 1);
    strides.insert(dim, stride);
    Ok((sizes, strides))
}

pub fn unsqueeze(self_: &Tensor, dim: i64) -> Result<Tensor> {
    let (sizes, strides) = unsqueezed(self_, dim)?;
    ops::as_strided::call(self_, &sizes, &strides, None)
}

pub fn unsqueeze_(self_: &Tensor, dim: i64) -> Result<Tensor> {
    let (sizes, strides) = unsqueezed(self_, dim)?;
    ops::as_strided_::call(self_, &sizes, &strides, None)
}

pub fn diagonal(self_: &Tensor, offset: i64, dim1: i64, dim2: i64) -> Result<Tensor> {
    let first = maybe_wrap_dim(dim1, self_.dim(), true)? as usize;
    let second = maybe_wrap_dim(dim2, self_.dim(), true)? as usize;
    torch_check!(first != second, "diagonal dimensions cannot be identical {dim1}, {dim2}");
    let (mut sizes, mut strides) = (self_.sizes(), self_.strides());
    let mut storage_offset = self_.storage_offset();
    let length = if offset >= 0 {
        sizes[first].min(sizes[second].saturating_sub(offset))
    } else {
        sizes[first].saturating_add(offset).min(sizes[second])
    };
    let length = length.max(0);
    if length > 0 {
        let (dim, steps) = if offset >= 0 { (second, offset) } else { (first, -offset) };
        storage_offset += steps * strides[dim];
    }
    let stride = strides[first] + strides[second];
    for dim in [first.max(second), first.min(second)] {
        sizes.remove(dim);
        strides.remove(dim);
    }
    sizes.push(length);
    strides.push(stride);
    ops::as_strided::call(self_, &sizes, &strides, Some(storage_offset))
}

pub fn diagonal_backward(
    grad_output: &Tensor,
    input_sizes: &[i64],
    offset: i64,
    dim1: i64,
    dim2: i64,
) -> Result<Tensor> {
    let result = zeros_as(grad_output, input_sizes)?;
    ops::copy_::call(&ops::diagonal::call(&result, offset, dim1, dim2)?, grad_output, false)?;
    Ok(result)
}

/// Zeros of the type and device of a gradient.
fn zeros_as(grad: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    ops::zeros::call(sizes, Some(grad.dtype()), None, Some(grad.device()), None)
}

pub fn select(self_: &Tensor, dim: i64, index: i64) -> Result<Tensor> {
    torch_check_index!(self_.dim() != 0, "select() cannot be applied to a 0-dim tensor.");
    let dim = maybe_wrap_dim(dim, self_.dim(), true)? as usize;
    let (mut sizes, mut strides) = (self_.sizes(), self_.strides());
    let size = sizes[dim];
    torch_check_index!(
        -size <= index && index < size,
        "select(): index {index} out of range for tensor of size {sizes:?} at dimension {dim}"
    );
    let index = if index < 0 { index + size } else { index };
    sizes.remove(dim);
    let offset = self_.storage_offset() + index * strides.remove(dim);
    ops::as_strided::call(self_, &sizes, &strides, Some(offset))
}

pub fn select_backward(
    grad_output: &Tensor,
    input_sizes: &[i64],
    dim: i64,
    index: i64,
) -> Result<Tensor> {
    let result = zeros_as(grad_output, input_sizes)?;
    ops::copy_::call(&ops::select::call(&result, dim, index)?, grad_output, false)?;
    Ok(result)
}

pub fn slice(
    self_: &Tensor,
    dim: i64,
    start: Option<i64>,
    end: Option<i64>,
    step: i64,
) -> Result<Tensor> {
    torch_check_index!(self_.dim() != 0, "slice() cannot be applied to a 0-dim tensor.");
    let dim = maybe_wrap_dim(dim, self_.dim(), true)? as usize;
    torch_check!(step > 0, "slice step must be positive");
    let (mut sizes, mut strides) = (self_.sizes(), self_.strides());
    let size = sizes[dim];
    // Bounds outside the tensor are moved to its ends.
    let wrap = |bound: i64| if bound < 0 { bound.saturating_add(size) } else { bound };
    let start = wrap(start.unwrap_or(0)).clamp(0, size);
    let end = wrap(end.unwrap_or(i64::MAX)).clamp(start, size);
    let offset = self_.storage_offset() + start * strides[dim];
    let length = end - start;
    sizes[dim] = length / step + i64::from(length % step != 0);
    strides[dim] = strides[dim].wrapping_mul(step);
    ops::as_strided::call(self_, &sizes, &strides, Some(offset))
}

pub fn slice_backward(
    grad_output: &Tensor,
    input_sizes: &[i64],
    dim: i64,
    start: i64,
    end: i64,
    step: i64,
) -> Result<Tensor> {
    let result = zeros_as(grad_output, input_sizes)?;
    let part = ops::slice::call(&result, dim, Some(start), Some(end), step)?;
    ops::copy_::call(&part, grad_output, false)?;
    Ok(result)
}

pub fn narrow(self_: &Tensor, dim: i64, start: i64, length: i64) -> Result<Tensor> {
    torch_check!(self_.dim() > 0, "narrow() cannot be applied to a 0-dim tensor.");
    torch_check!(length >= 0, "narrow(): length must be non-negative.");
    let size = self_.try_size(dim)?;
    torch_check_index!(
        -size <= start && start <= size,
        "start out of range (expected to be in range of [{}, {size}], but got {start})",
        -size
    );
    let start = if start < 0 { start + size } else { start };
    torch_check!(
        start <= size - length,
        "start ({start}) + length ({length}) exceeds dimension size ({size})."
    );
    ops::slice::call(self_, dim, Some(start), Some(start + length), 1)
}

pub fn narrow_tensor(self_: &Tensor, dim: i64, start: &Tensor, length: i64) -> Result<Tensor> {
    torch_check!(
        start.dim() == 0 && start.dtype().is_integral_type(false),
        "start must be an 0-dim integral Tensor."
    );
    ops::narrow::call(self_, dim, ops::item::call(start)?.to()?, length)
}

pub fn split(self_: &Tensor, split_size: i64, dim: i64) -> Result<Vec<Tensor>> {
    torch_check!(self_.dim() != 0, "split expects at least a 1-dimensional tensor");
    torch_check!(
        split_size >= 0,
        "split expects split_size be non-negative, but got split_size={split_size}"
    );
    let size = self_.try_size(dim)?;
    torch_check!(
        split_size > 0 || size == 0,
        "split_size can only be 0 if dimension size is 0, but got dimension size of {size}"
    );
    let count = if split_size == 0 { 1 } else { (size as u64).div_ceil(split_size as u64).max(1) };
    let part = |i: u64| {
        let start = i as i64 * split_size;
        ops::narrow::call(self_, dim, start, split_size.min(size - start))
    };
    (0..count).map(part).collect()
}

pub fn split_with_sizes(self_: &Tensor, split_sizes: &[i64], dim: i64) -> Result<Vec<Tensor>> {
    torch_check!(self_.dim() != 0, "split expects at least a 1-dimensional tensor");
    let size = self_.try_size(dim)?;
    torch_check!(
        split_sizes.iter().all(|size| *size >= 0),
        "split_with_sizes expects split_sizes have only non-negative entries, but got \
         split_sizes={split_sizes:?}"
    );
    let total = split_sizes.iter().try_fold(0i64, |sum, size| sum.checked_add(*size));
    torch_check!(
        total == Some(size),
        "split_with_sizes expects split_sizes to sum exactly to {size} (input tensor's size at \
         dimension {dim}), but got split_sizes={split_sizes:?}"
    );
    let mut start = 0;
    let mut part = |length: &i64| {
        let end = start + length;
        let part = ops::slice::call(self_, dim, Some(start), Some(end), 1);
        start = end;
        part
    };
    split_sizes.iter().map(&mut part).collect()
}

pub fn split_sizes(self_: &Tensor, split_size: &[i64], dim: i64) -> Result<Vec<Tensor>> {
    ops::split_with_sizes::call(self_, split_size, dim)
}

pub fn chunk(self_: &Tensor, chunks: i64, dim: i64) -> Result<Vec<Tensor>> {
    torch_check!(self_.dim() > 0, "chunk expects at least a 1-dimensional tensor");
    torch_check!(chunks > 0, "chunk expects `chunks` to be greater than 0, got: {chunks}");
    let size = self_.try_size(dim)?;
    if size == 0 {
        // Every other size gives at most `chunks` parts, but nothing can be divided in any number.
        return ops::split_with_sizes::call(self_, &vec![0; chunks as usize], dim);
    }
    ops::split::call(self_, (size as u64).div_ceil(chunks as u64) as i64, dim)
}

fn check_tensor_split(self_: &Tensor) -> Result<()> {
    torch_check!(
        self_.dim() > 0,
        "tensor_split expected at least a 1-dimensional tensor, but got a tensor with {} dims",
        self_.dim()
    );
    Ok(())
}

/// The parts between the bounds.
fn split_at(
    self_: &Tensor,
    bounds: impl IntoIterator<Item = i64>,
    dim: i64,
) -> Result<Vec<Tensor>> {
    let mut start = 0;
    let part = |end: i64| {
        let part = ops::slice::call(self_, dim, Some(start), Some(end), 1);
        start = end;
        part
    };
    bounds.into_iter().map(part).collect()
}

pub fn tensor_split(self_: &Tensor, sections: i64, dim: i64) -> Result<Vec<Tensor>> {
    check_tensor_split(self_)?;
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    torch_check!(sections > 0, "number of sections must be larger than 0, got {sections}");
    let size = self_.try_size(dim)?;
    // The first parts are longer by one when the length cannot be divided evenly.
    let (length, longer) = (size / sections, size % sections);
    split_at(self_, (1..=sections).map(|i| i * length + i.min(longer)), dim)
}

pub fn tensor_split_indices(self_: &Tensor, indices: &[i64], dim: i64) -> Result<Vec<Tensor>> {
    check_tensor_split(self_)?;
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    split_at(self_, indices.iter().copied().chain([self_.try_size(dim)?]), dim)
}

pub fn tensor_split_tensor_indices_or_sections(
    self_: &Tensor,
    indices_or_sections: &Tensor,
    dim: i64,
) -> Result<Vec<Tensor>> {
    check_tensor_split(self_)?;
    let given = indices_or_sections;
    torch_check!(
        given.is_cpu(),
        "tensor_split expected tensor_indices_or_sections to be on cpu, but it's on {}",
        given.device()
    );
    torch_check!(
        given.dtype() == ScalarType::Long,
        "tensor_split expected tensor_indices_or_sections to have dtype of long, but got {}",
        given.dtype()
    );
    torch_check!(
        given.dim() <= 1,
        "tensor_split expected tensor_indices_or_sections to be a zero-dimensional or \
         one-dimensional tensor, but got a tensor with {} dims",
        given.dim()
    );
    let values: Vec<i64> = {
        let operands = KernelOperands::new([(given, Access::Read)]);
        operands.lock()?.to_vec(0)?
    };
    if given.dim() == 0 {
        ops::tensor_split::call(self_, values[0], dim)
    } else {
        ops::tensor_split_indices::call(self_, &values, dim)
    }
}

pub fn unbind(self_: &Tensor, dim: i64) -> Result<Vec<Tensor>> {
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    (0..self_.try_size(dim)?).map(|index| ops::select::call(self_, dim, index)).collect()
}

/// The kernel of `unfold` for every device.
pub fn unfold(self_: &Tensor, dimension: i64, size: i64, step: i64) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dimension, self_.dim(), true)? as usize;
    let (mut sizes, mut strides) = (self_.sizes(), self_.strides());
    let max_size = sizes.get(dim).copied().unwrap_or(1);
    torch_check!(size >= 0, "size is {size} but must be >= 0");
    torch_check!(
        size <= max_size,
        "maximum size for tensor at dimension {dim} is {max_size} but size is {size}"
    );
    torch_check!(step > 0, "step is {step} but must be > 0");
    let stride = strides.get(dim).copied().unwrap_or(1);
    if dim < sizes.len() {
        sizes[dim] = (max_size - size) / step + 1;
        strides[dim] = stride.wrapping_mul(step);
    }
    sizes.push(size);
    strides.push(stride);
    ops::as_strided::call(self_, &sizes, &strides, None)
}

pub fn repeat(self_: &Tensor, repeats: &[i64]) -> Result<Tensor> {
    let rank = repeats.len();
    torch_check!(
        rank >= self_.dim() as usize,
        "Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor"
    );
    torch_check!(
        repeats.iter().all(|count| *count >= 0),
        "Trying to create tensor with negative dimension: {repeats:?}"
    );
    let mut padded = DimVector::from_elem(1, rank - self_.dim() as usize);
    padded.extend_from_slice(&self_.sizes());
    let target: DimVector = padded.iter().zip(repeats).map(|(size, count)| size * count).collect();
    let (dtype, device) = (Some(self_.dtype()), Some(self_.device()));
    let result = ops::empty::call(&target, dtype, None, device, None, None)?;
    if result.numel() == 0 {
        return Ok(result);
    }
    // The result as blocks of the size of the input: first which block, then where in it.
    let blocks: DimVector = repeats.iter().chain(&padded).copied().collect();
    let strides = result.strides();
    let between = strides.iter().zip(&padded).map(|(stride, size)| stride * size);
    let block_strides: DimVector = between.chain(strides.iter().copied()).collect();
    let view = ops::as_strided::call(&result, &blocks, &block_strides, None)?;
    let expanded = ops::expand::call(self_, &padded, false)?;
    ops::copy_::call(&view, &expanded, false)?;
    Ok(result)
}

/// Whether `cat` ignores the tensor. Once, an empty tensor could only have the shape `[0]`.
pub fn cat_should_skip_tensor(meta: &TensorMeta) -> bool {
    meta.dim() == 1 && meta.is_empty()
}

fn check_cat_shape_except_dim(
    first: &TensorMeta,
    other: &TensorMeta,
    dimension: usize,
    index: usize,
) -> Result<()> {
    torch_check!(
        first.dim() == other.dim(),
        "Tensors must have same number of dimensions: got {} and {}",
        first.dim(),
        other.dim()
    );
    for (dim, (expected, size)) in first.sizes().iter().zip(other.sizes()).enumerate() {
        torch_check!(
            dim == dimension || expected == size,
            "Sizes of tensors must match except in dimension {dimension}. Expected size {expected} \
             but got size {size} for tensor number {index} in the list."
        );
    }
    Ok(())
}

/// The memory format that all inputs suggest, or the contiguous one.
fn cat_memory_format(metas: &[TensorMeta]) -> MemoryFormat {
    let mut formats = metas.iter().map(crate::core::tensor::suggest_memory_format);
    let first = formats.next().unwrap_or_default();
    if formats.all(|format| format == first) { first } else { MemoryFormat::Contiguous }
}

pub fn cat_shape(
    outputs: &mut StructuredOutputs,
    tensors: &[Tensor],
    dim: i64,
) -> Result<ops::cat_out::Precomputed> {
    let metas: Vec<TensorMeta> = tensors.iter().map(Tensor::meta).collect();
    for (i, meta) in metas.iter().enumerate() {
        torch_check!(
            meta.dim() > 0,
            "zero-dimensional tensor (at position {i}) cannot be concatenated"
        );
    }
    let dim = legacy_cat_wrap_dim(dim, tensors)?;
    torch_check_value!(!metas.is_empty(), "torch.cat(): expected a non-empty list of Tensors");
    for meta in &metas {
        torch_check!(
            meta.device() == metas[0].device(),
            "Expected all tensors to be on the same device, but found at least two devices, {} and \
             {}!",
            metas[0].device(),
            meta.device()
        );
    }
    let valid = metas.iter().position(|meta| !cat_should_skip_tensor(meta));
    let memory_format = cat_memory_format(&metas);
    let mut out_dtype = result_type(tensors)?;
    let mut all_contiguous = true;
    if let Some(output) = outputs.maybe_get_output(0) {
        torch_check_type!(
            can_cast(out_dtype, output.dtype()),
            "torch.cat(): input types can't be cast to the desired output type {}",
            output.dtype()
        );
        out_dtype = output.dtype();
        all_contiguous = output.is_contiguous(memory_format);
    }
    let (mut all_same_dtype, mut all_same_sizes_and_stride) = (true, true);
    let mut sizes = DimVector::from_elem(0, 1);
    if let Some(valid) = valid {
        let first = &metas[valid];
        torch_check_index!(dim <= first.dim() as i64, "torch.cat(): dimension {dim}out of range");
        let mut length = 0;
        for (i, meta) in metas.iter().enumerate() {
            all_same_dtype &= meta.dtype() == out_dtype;
            if cat_should_skip_tensor(meta) {
                all_contiguous = false;
                continue;
            }
            check_cat_shape_except_dim(first, meta, dim as usize, i)?;
            length += meta.sizes()[dim as usize];
            all_contiguous &= meta.is_contiguous(memory_format);
            all_same_sizes_and_stride &=
                meta.sizes() == first.sizes() && meta.strides() == first.strides();
        }
        sizes = DimVector::from_slice(first.sizes());
        sizes[dim as usize] = length;
    }
    let format = Some(memory_format);
    let options = TensorOptions {
        memory_format_opt: format,
        ..with_dtype(&tensors[valid.unwrap_or(0)], out_dtype)
    };
    let given = outputs.maybe_get_output(0).map(Tensor::shallow_clone);
    outputs.set_output_raw_strided(0, &sizes, None, options)?;
    if let Some(output) = given.filter(|_| valid.is_some()) {
        assert_no_internal_overlap(&output.meta())?;
        tensors.iter().try_for_each(|tensor| assert_no_overlap(&output, tensor))?;
    }
    Ok(ops::cat_out::Precomputed {
        dim,
        valid: valid.unwrap_or(metas.len()) as i64,
        all_contiguous,
        all_same_dtype,
        all_same_sizes_and_stride,
        memory_format,
    })
}

fn check_stack_inputs(tensors: &[Tensor]) -> Result<DimVector> {
    torch_check!(!tensors.is_empty(), "stack expects a non-empty TensorList");
    let shape = tensors[0].sizes();
    for (i, tensor) in tensors.iter().enumerate() {
        torch_check!(
            tensor.sizes() == shape,
            "stack expects each tensor to be equal size, but got {shape:?} at entry 0 and {:?} at \
             entry {i}",
            tensor.sizes()
        );
    }
    Ok(shape)
}

fn unsqueeze_all(tensors: &[Tensor], dim: i64) -> Result<Vec<Tensor>> {
    tensors.iter().map(|tensor| ops::unsqueeze::call(tensor, dim)).collect()
}

pub fn stack(tensors: &[Tensor], dim: i64) -> Result<Tensor> {
    torch_check!(!tensors.is_empty(), "stack expects a non-empty TensorList");
    let rank = tensors[0].dim();
    let dim = maybe_wrap_dim(dim, rank + 1, true)?;
    let mut sizes = check_stack_inputs(tensors)?;
    if dim < rank {
        // Joining along an existing dimension needs no view of every input.
        sizes.insert(dim as usize, tensors.len() as i64);
        return ops::view::call(&ops::cat::call(tensors, dim)?, &sizes);
    }
    ops::cat::call(&unsqueeze_all(tensors, dim)?, dim)
}

pub fn stack_out(tensors: &[Tensor], dim: i64, out: &Tensor) -> Result<Tensor> {
    torch_check!(!tensors.is_empty(), "stack expects a non-empty TensorList");
    let rank = tensors[0].dim();
    let dim = maybe_wrap_dim(dim, rank + 1, true)?;
    let mut sizes = check_stack_inputs(tensors)?;
    if dim < rank {
        let mut joined = sizes.clone();
        joined[dim as usize] *= tensors.len() as i64;
        sizes.insert(dim as usize, tensors.len() as i64);
        resize_output(out, &sizes)?;
        if compute_stride(&out.sizes(), &out.strides(), &joined).is_some() {
            ops::cat_out::call(tensors, dim, &ops::view::call(out, &joined)?)?;
            return Ok(out.shallow_clone());
        }
    }
    ops::cat_out::call(&unsqueeze_all(tensors, dim)?, dim, out)
}

/// Preserve even gaps and the offset. Expanded destinations must instead be
/// materialized so different logical elements can receive different values.
fn clone_preserve_strides(input: &Tensor) -> Result<Tensor> {
    use crate::memory_overlap::{MemOverlap, has_internal_overlap};
    let meta = input.meta();
    if has_internal_overlap(&meta) == MemOverlap::Yes {
        return ops::clone::call(input, None);
    }
    let len = meta.storage()?.nbytes() / meta.itemsize();
    let flat = ops::as_strided::call(input, &[len as i64], &[1], Some(0))?;
    let copy = ops::clone::call(&flat, None)?;
    ops::as_strided::call(&copy, meta.sizes(), meta.strides(), Some(meta.storage_offset()))
}

fn scatter_into(
    input: &Tensor,
    src: &Tensor,
    view: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let result = clone_preserve_strides(input)?;
    let target = view(&result)?;
    torch_check!(
        target.sizes() == src.sizes(),
        "expected src to have a size equal to the slice of self. src size = {:?}, slice size = {:?}",
        src.sizes(),
        target.sizes()
    );
    ops::copy_::call(&target, src, false)?;
    Ok(result)
}

pub fn select_scatter(input: &Tensor, src: &Tensor, dim: i64, index: i64) -> Result<Tensor> {
    scatter_into(input, src, |x| ops::select::call(x, dim, index))
}

pub fn slice_scatter(
    input: &Tensor,
    src: &Tensor,
    dim: i64,
    start: Option<i64>,
    end: Option<i64>,
    step: i64,
) -> Result<Tensor> {
    scatter_into(input, src, |x| ops::slice::call(x, dim, start, end, step))
}

pub fn diagonal_scatter(
    input: &Tensor,
    src: &Tensor,
    offset: i64,
    dim1: i64,
    dim2: i64,
) -> Result<Tensor> {
    scatter_into(input, src, |x| ops::diagonal::call(x, offset, dim1, dim2))
}

pub fn unflatten(input: &Tensor, dim: i64, sizes: &[i64]) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, input.dim(), true)?;
    torch_check!(!sizes.is_empty(), "unflatten: sizes must be non-empty");
    torch_check!(input.dim() > 0, "unflatten got an unexpected error:");
    let inferred = infer_size(sizes, input.try_size(dim)?)?;
    let mut shape = input.sizes().to_vec();
    shape.splice(dim as usize..=dim as usize, inferred);
    ops::view::call(input, &shape)
}

pub fn tile(input: &Tensor, dims: &[i64]) -> Result<Tensor> {
    let mut repeats = vec![1; (input.dim() as usize).saturating_sub(dims.len())];
    repeats.extend_from_slice(dims);
    ops::repeat::call(input, &repeats)
}

pub fn broadcast_tensors(tensors: &[Tensor]) -> Result<Vec<Tensor>> {
    let shape = tensors.iter().try_fold(DimVector::new(), |shape, t| {
        crate::expand_utils::infer_size(&shape, &t.sizes())
    })?;
    tensors.iter().map(|t| crate::expand_utils::expand_size(t, &shape)).collect()
}

pub fn split_axis<const N: i64>(
    input: &Tensor,
    sections: Option<i64>,
    indices: &[i64],
) -> Result<Vec<Tensor>> {
    torch_check!(input.dim() >= N, "expected at least {N} dimensions, got {}", input.dim());
    let dim = match N {
        1 if input.dim() > 1 => 1,
        3 => 2,
        _ => 0,
    };
    if let Some(n) = sections {
        torch_check!(
            n > 0 && input.try_size(dim)? % n == 0,
            "dimension {dim} is not divisible by the split_size {n}"
        );
        ops::tensor_split::call(input, n, dim)
    } else {
        ops::tensor_split_indices::call(input, indices, dim)
    }
}

pub fn stack_axes<const N: usize>(tensors: &[Tensor], out: Option<&Tensor>) -> Result<Tensor> {
    use super::tensor_transformations::atleast_sequence;
    torch_check!(!tensors.is_empty(), "expected a non-empty TensorList");
    let tensors = if N == 0 {
        tensors
            .iter()
            .map(|x| {
                if x.dim() <= 1 {
                    ops::reshape::call(x, &[x.numel(), 1])
                } else {
                    Ok(x.shallow_clone())
                }
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        atleast_sequence::<N>(tensors)?
    };
    let dim = match N {
        0 => 1,
        1 if tensors[0].dim() > 1 => 1,
        3 => 2,
        _ => 0,
    };
    match out {
        Some(out) => ops::cat_out::call(&tensors, dim, out),
        None => ops::cat::call(&tensors, dim),
    }
}

/// The generated view-copy operators materialize each result in logical order.
pub fn view_copy_of(view: Tensor) -> Result<Tensor> {
    ops::clone::call(&view, Some(MemoryFormat::Contiguous))
}

pub fn copies(views: Vec<Tensor>) -> Result<Vec<Tensor>> {
    views.into_iter().map(view_copy_of).collect()
}

pub fn copies_out(views: Vec<Tensor>, outputs: &[Tensor]) -> Result<()> {
    torch_check!(
        views.len() == outputs.len(),
        "Expected {} outputs, got {}",
        views.len(),
        outputs.len()
    );
    for (view, out) in views.iter().zip(outputs) {
        torch_check!(
            view.dtype() == out.dtype() && view.device() == out.device(),
            "output must have the same dtype and device as input"
        );
        resize_output(out, &view.sizes())?;
        ops::copy_::call(out, view, false)?;
    }
    Ok(())
}

pub fn narrow_copy(x: &Tensor, dim: i64, start: i64, length: i64) -> Result<Tensor> {
    view_copy_of(ops::narrow::call(x, dim, start, length)?)
}

pub fn narrow_copy_out(
    x: &Tensor,
    dim: i64,
    start: i64,
    length: i64,
    out: &Tensor,
) -> Result<Tensor> {
    let view = ops::narrow::call(x, dim, start, length)?;
    torch_check!(view.dtype() == out.dtype(), "expected output dtype {}", view.dtype());
    resize_output(out, &view.sizes())?;
    ops::copy_::call(out, &view, false)
}

pub fn diag_embed(input: &Tensor, offset: i64, dim1: i64, dim2: i64) -> Result<Tensor> {
    let rank = input.dim() + 1;
    let a = maybe_wrap_dim(dim1, rank, true)?;
    let b = maybe_wrap_dim(dim2, rank, true)?;
    torch_check!(a != b, "diagonal dimensions cannot be identical {dim1}, {dim2}");
    let n = input.try_size(-1)?;
    let side = offset
        .checked_abs()
        .and_then(|v| v.checked_add(n))
        .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "diagonal size overflow"))?;
    let mut shape = input.sizes();
    shape.pop();
    shape.insert(a.min(b) as usize, side);
    shape.insert(a.max(b) as usize, side);
    let result = ops::zeros::call(&shape, Some(input.dtype()), None, Some(input.device()), None)?;
    ops::copy_::call(&ops::diagonal::call(&result, offset, a, b)?, input, false)?;
    Ok(result)
}

pub fn diag(input: &Tensor, diagonal: i64) -> Result<Tensor> {
    match input.dim() {
        1 => ops::diag_embed::call(input, diagonal, -2, -1),
        2 => ops::diagonal_copy::call(input, diagonal, 0, 1),
        n => Err(torch2rust_c10::torch_error!(
            Runtime,
            "diag(): Supports 1D or 2D tensors. Got {n}D"
        )),
    }
}

pub fn diag_out(input: &Tensor, diagonal: i64, out: &Tensor) -> Result<Tensor> {
    let result = diag(input, diagonal)?;
    torch_check!(
        can_cast(input.dtype(), out.dtype()),
        "diag: result type {} can't be cast to the desired out= type {}",
        input.dtype(),
        out.dtype()
    );
    resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)
}

pub fn meshgrid_indexing(tensors: &[Tensor], indexing: &str) -> Result<Vec<Tensor>> {
    torch_check!(!tensors.is_empty(), "meshgrid expects a non-empty TensorList");
    torch_check!(
        matches!(indexing, "xy" | "ij"),
        "torch.meshgrid: indexing must be one of \"xy\" or \"ij\", but received: {indexing}"
    );
    let swap = indexing == "xy" && tensors.len() > 1;
    let axis = |i: usize| if swap && i < 2 { 1 - i } else { i };
    let mut shape = vec![1; tensors.len()];
    for (i, x) in tensors.iter().enumerate() {
        torch_check!(
            x.dtype() == tensors[0].dtype(),
            "meshgrid expects all tensors to have the same dtype"
        );
        torch_check!(
            x.device() == tensors[0].device(),
            "meshgrid expects all tensors to have the same device"
        );
        torch_check!(x.dim() <= 1, "torch.meshgrid: Expected 0D or 1D tensor in the tensor list");
        shape[axis(i)] = x.numel();
    }
    tensors
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let mut view = vec![1; tensors.len()];
            view[axis(i)] = -1;
            ops::expand::call(&ops::view::call(x, &view)?, &shape, false)
        })
        .collect()
}

pub fn meshgrid(tensors: &[Tensor]) -> Result<Vec<Tensor>> {
    torch2rust_c10::torch_warn_once!(
        "torch.meshgrid: in an upcoming release, it will be required to pass the indexing argument."
    );
    meshgrid_indexing(tensors, "ij")
}

pub fn block_diag(tensors: &[Tensor]) -> Result<Tensor> {
    let Some(first) = tensors.first() else {
        return ops::empty::call(&[1, 0], None, None, None, None, None);
    };
    let mut shape = [0i64; 2];
    let mut blocks = Vec::new();
    for x in tensors {
        torch_check!(
            x.device() == first.device(),
            "torch.block_diag: input tensors must all be on the same device."
        );
        torch_check!(
            x.dim() <= 2,
            "torch.block_diag: Input tensors must have 2 or fewer dimensions."
        );
        let block = super::tensor_transformations::atleast::<2>(x)?;
        for (len, n) in shape.iter_mut().zip(block.sizes()) {
            *len = len.checked_add(n).ok_or_else(|| {
                torch2rust_c10::torch_error!(Runtime, "block_diag: size overflow")
            })?;
        }
        blocks.push(block);
    }
    let result =
        ops::zeros::call(&shape, Some(result_type(tensors)?), None, Some(first.device()), None)?;
    let mut start = [0; 2];
    for x in blocks {
        let mut part = result.shallow_clone();
        for (i, n) in x.sizes().into_iter().enumerate() {
            part = ops::narrow::call(&part, i as i64, start[i], n)?;
            start[i] += n;
        }
        ops::copy_::call(&part, &x, false)?;
    }
    Ok(result)
}

pub fn flatten_dense_tensors(tensors: &[Tensor]) -> Result<Tensor> {
    let mut flat = tensors.iter().map(ops::ravel::call).collect::<Result<Vec<_>>>()?;
    if flat.len() == 1 { Ok(flat.remove(0)) } else { ops::cat::call(&flat, 0) }
}

pub fn unflatten_dense_tensors(flat: &Tensor, tensors: &[Tensor]) -> Result<Vec<Tensor>> {
    let mut start = 0;
    tensors
        .iter()
        .map(|x| {
            if x.numel() == 0 {
                return ops::new_empty::call(flat, &x.sizes(), None, None, None, None);
            }
            let part = ops::narrow::call(flat, 0, start, x.numel())?;
            start += x.numel();
            ops::view::call(&part, &x.sizes())
        })
        .collect()
}

pub fn numpy_t(x: &Tensor) -> Result<Tensor> {
    if x.dim() == 0 {
        torch2rust_c10::torch_warn_once!(
            "Tensor.T is deprecated on 0-D tensors. This function is the identity in these cases."
        );
    } else if x.dim() != 2 {
        torch2rust_c10::torch_warn_once!(
            "The use of `x.T` on tensors of dimension other than 2 to reverse their shape is deprecated and it will throw an error in a future release. Consider `x.mT` to transpose batches of matrices or `x.permute(*torch.arange(x.ndim - 1, -1, -1))` to reverse the dimensions of a tensor."
        );
    }
    ops::permute::call(x, &(0..x.dim()).rev().collect::<Vec<_>>())
}

pub fn adjoint(x: &Tensor, name: &str) -> Result<Tensor> {
    torch_check!(
        x.dim() != 1,
        "tensor.{name} is only supported on matrices or batches of matrices. Got 1-D tensor."
    );
    let transposed = if x.dim() == 0 {
        match name {
            "mT" => torch2rust_c10::torch_warn_once!(
                "Tensor.mT is deprecated on 0-D tensors. This function is the identity in these cases."
            ),
            "mH" => torch2rust_c10::torch_warn_once!(
                "Tensor.mH is deprecated on 0-D tensors. Consider using x.conj()."
            ),
            _ => torch2rust_c10::torch_warn_once!(
                "adjoint() is deprecated on 0-D tensors. Consider using x.conj()."
            ),
        }
        x.shallow_clone()
    } else {
        ops::transpose::call(x, -2, -1)?
    };
    if name == "mT" { Ok(transposed) } else { transposed.try_conj() }
}

pub fn reshape_from_tensor(x: &Tensor, shape: &Tensor) -> Result<Tensor> {
    torch_check!(
        shape.dim() == 1 && shape.is_cpu() && shape.dtype() == ScalarType::Long,
        "shape must be a one-dimensional CPU long tensor"
    );
    ops::reshape::call(x, &shape.try_to_vec::<i64>()?)
}

pub fn diff(
    input: &Tensor,
    n: i64,
    dim: i64,
    prepend: Option<&Tensor>,
    append: Option<&Tensor>,
) -> Result<Tensor> {
    torch_check!(input.dim() >= 1, "diff expects input to be at least one-dimensional");
    torch_check!(n >= 0, "order must be non-negative but got {n}");
    for other in [prepend, append].into_iter().flatten() {
        let d = maybe_wrap_dim(dim, input.dim(), false)? as usize;
        torch_check!(
            input.dim() == other.dim()
                && input
                    .sizes()
                    .iter()
                    .zip(other.sizes())
                    .enumerate()
                    .all(|(i, (&a, b))| i == d || a == b),
            "diff expects prepend or append to match the input shape except along the differencing dimension"
        );
    }
    if n == 0 {
        let result = ops::zeros_like::call(input, None, None, None, None, None)?;
        return ops::copy_::call(&result, input, false);
    }
    let mut result = if prepend.is_some() || append.is_some() {
        let inputs = [prepend, Some(input), append]
            .into_iter()
            .flatten()
            .map(Tensor::shallow_clone)
            .collect::<Vec<_>>();
        ops::cat::call(&inputs, dim)?
    } else {
        input.shallow_clone()
    };
    let size = result.try_size(dim)?;
    for i in 0..n.min(size) {
        let a = ops::narrow::call(&result, dim, 1, size - i - 1)?;
        let b = ops::narrow::call(&result, dim, 0, size - i - 1)?;
        result = if input.dtype() == ScalarType::Bool {
            ops::ne::call(&a, &b)?
        } else {
            ops::sub::call(&a, &b, 1.into())?
        };
    }
    Ok(result)
}

pub fn diff_out(
    input: &Tensor,
    n: i64,
    dim: i64,
    prepend: Option<&Tensor>,
    append: Option<&Tensor>,
    out: &Tensor,
) -> Result<Tensor> {
    let result = diff(input, n, dim, prepend, append)?;
    if n == 0 {
        // ReduceOps.cpp checks exact options after resizing for a plain copy.
        resize_output(out, &result.sizes())?;
        torch_check!(
            out.dtype() == input.dtype(),
            "expected scalar_type {} but found {}",
            input.dtype(),
            out.dtype()
        );
        torch_check!(
            out.device() == input.device(),
            "expected device {} but found {}",
            input.device(),
            out.device()
        );
        return ops::copy_::call(out, &result, false);
    }
    torch_check!(can_cast(result.dtype(), out.dtype()), "incompatible output dtype");
    resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)
}

// unsafe_split deliberately does not share the version counter of its base.
pub fn independent_versions(parts: Vec<Tensor>) -> Result<Vec<Tensor>> {
    for part in &parts {
        if !part.as_impl().is_inference() {
            part.as_impl().set_version_counter(torch2rust_c10::VariableVersion::new(0))?;
        }
    }
    Ok(parts)
}

pub fn unsafe_chunk(x: &Tensor, chunks: i64, dim: i64) -> Result<Vec<Tensor>> {
    torch_check!(x.dim() > 0, "chunk expects at least a 1-dimensional tensor");
    torch_check!(chunks > 0, "chunk expects chunks to be greater than 0");
    let size = x.try_size(dim)?;
    if size == 0 {
        return ops::unsafe_split_with_sizes::call(x, &vec![0; chunks as usize], dim);
    }
    ops::unsafe_split::call(x, (size as u64).div_ceil(chunks as u64) as i64, dim)
}

pub fn as_strided_scatter(
    input: &Tensor,
    src: &Tensor,
    size: &[i64],
    stride: &[i64],
    storage_offset: Option<i64>,
) -> Result<Tensor> {
    torch_check!(
        !input.requires_grad() || input.is_contiguous(MemoryFormat::Contiguous),
        "as_strided_scatter is currently only supported for contiguous inputs"
    );
    scatter_into(input, src, |base| ops::as_strided::call(base, size, stride, storage_offset))
}

pub fn chunk_cat(
    tensors: &[Tensor],
    dim: i64,
    chunks: i64,
    out: Option<&Tensor>,
) -> Result<Tensor> {
    torch_check!(chunks > 0, "_chunk_cat expects positive num_chunks");
    let first = tensors.first().ok_or_else(|| {
        torch2rust_c10::torch_error!(Runtime, "_chunk_cat expects a non-empty input tensor list")
    })?;
    let same = tensors.iter().all(|x| x.dim() == first.dim());
    let dim = if same { maybe_wrap_dim(dim, first.dim(), false)? } else { dim };
    let mut parts = Vec::with_capacity(tensors.len());
    for x in tensors {
        torch_check!(x.numel() > 0, "_chunk_cat expects non-empty tensor");
        torch_check!(
            x.dtype() == first.dtype() && x.device() == first.device(),
            "_chunk_cat expects all inputs to have the same dtype and device"
        );
        torch_check!(
            (0..x.dim()).contains(&dim),
            "_chunk_cat expects dim < ndim for all input tensors"
        );
        let mut shape = x.sizes();
        let axis = dim as usize;
        torch_check!(
            shape[..axis] == first.sizes()[..axis],
            "_chunk_cat expects matching leading dimensions"
        );
        let len = shape[axis];
        let extra = (chunks - len % chunks) % chunks;
        let padded = if extra == 0 {
            x.shallow_clone()
        } else {
            shape[axis] = len
                .checked_add(extra)
                .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "chunk size overflow"))?;
            let y = ops::new_zeros::call(x, &shape, None, None, None, None)?;
            ops::copy_::call(&ops::narrow::call(&y, dim, 0, len)?, x, false)?;
            y
        };
        shape.truncate(axis);
        shape.extend([chunks, -1]);
        parts.push(ops::reshape::call(&padded, &shape)?);
    }
    match out {
        None => ops::cat::call(&parts, dim + 1),
        Some(y) => ops::cat_out::call(&parts, dim + 1, y),
    }
}
