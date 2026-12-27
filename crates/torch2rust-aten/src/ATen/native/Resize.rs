// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Resize.h (missing: symbolic sizes, checkSetStorage)
//   partial aten/src/ATen/native/Resize.cpp (missing: symbolic sizes, resize_as_sparse_)

//! Tensors that get another shape in place, with more memory if they need it.

use crate::Tensor;
use crate::empty_tensor::{
    check_size_nonnegative, compute_storage_nbytes, compute_storage_nbytes_contiguous,
};
use torch2rust_c10::strides::contiguous_strides;
use torch2rust_c10::{
    Access, MemoryFormat, Result, Storage, TensorMeta, lock_storages, torch_check, torch_error,
};

/// Gives an `out` argument the shape of the result. Returns whether that changed it.
///
/// The original warns when the tensor had elements, because it wants to stop resizing such tensors
/// one day.
pub fn resize_output(output: &Tensor, shape: &[i64]) -> Result<bool> {
    if output.as_impl().with_meta(|meta| meta.sizes() == shape) {
        return Ok(false);
    }
    if output.numel() != 0 {
        torch2rust_c10::torch_warn!(
            "An output with one or more elements was resized since it had shape {:?}, which does not \
             match the required output shape {shape:?}. This behavior is deprecated, and in a future \
             PyTorch release outputs will not be resized unless they have zero elements. You can \
             explicitly reuse an out tensor t by resizing it, inplace, to zero elements with \
             t.resize_(0).",
            output.sizes()
        );
    }
    resize_(output, shape, None)?;
    Ok(true)
}

/// Changes the size of a storage and keeps the bytes that fit (`resize_bytes_cpu` and its
/// counterparts for other devices).
pub fn resize_bytes(storage: &Storage, nbytes: usize) -> Result<()> {
    torch_check!(storage.resizable(), "Trying to resize storage that is not resizable");
    let allocator = storage
        .allocator()
        .ok_or_else(|| torch_error!(Runtime, "a resizable storage has an allocator"))?;
    let mut new_data = allocator.allocate(nbytes)?;
    let mut guard = lock_storages([(storage, Access::Write)])?;
    let kept = nbytes.min(storage.nbytes());
    if kept > 0 {
        allocator.copy_data(&mut new_data, guard.data_ptr(storage)?, kept)?;
    }
    let old = guard.set_data_ptr(storage, new_data, nbytes)?;
    // Freeing memory needs no lock.
    drop(guard);
    drop(old);
    Ok(())
}

fn maybe_resize_storage(meta: &TensorMeta, sizes: &[i64], strides: &[i64]) -> Result<()> {
    let offset = meta.storage_offset();
    let nbytes = compute_storage_nbytes(sizes, strides, meta.itemsize(), offset)?;
    let storage = meta.storage()?;
    if nbytes > storage.nbytes() { resize_bytes(storage, nbytes) } else { Ok(()) }
}

/// `resize_impl_cpu_`: new sizes, and row-major strides unless others are given.
pub(super) fn resize_impl(tensor: &Tensor, size: &[i64], stride: Option<&[i64]>) -> Result<()> {
    let meta = tensor.meta();
    if meta.sizes() == size && stride.is_none_or(|stride| meta.strides() == stride) {
        return Ok(());
    }
    // Checks the number of elements before the memory is allocated.
    compute_storage_nbytes_contiguous(size, meta.itemsize(), meta.storage_offset())?;
    let strides = match stride {
        Some(stride) => stride.into(),
        None => contiguous_strides(size)?,
    };
    maybe_resize_storage(&meta, size, &strides)?;
    tensor.as_impl().update_meta(|meta| meta.set_sizes_and_strides(size, &strides, None))
}

/// The kernel of `resize_` for every device. New elements have no particular value.
pub fn resize_(
    self_: &Tensor,
    size: &[i64],
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    check_size_nonnegative(size)?;
    resize_impl(self_, size, None)?;
    if let Some(format) = memory_format {
        torch_check!(format != MemoryFormat::Preserve, "Unsupported memory format {format}");
        self_.as_impl().update_meta(|meta| meta.empty_tensor_restride(format))?;
    }
    Ok(self_.shallow_clone())
}

/// Checks the arguments of `as_strided` against the storage. A tensor without memory has no bounds.
pub fn check_strided(
    meta: &TensorMeta,
    size: &[i64],
    stride: &[i64],
    storage_offset: i64,
) -> Result<()> {
    torch_check!(size.len() == stride.len(), "mismatch in length of strides and shape");
    torch_check!(
        stride.iter().all(|stride| *stride >= 0),
        "as_strided: Negative strides are not supported at the moment, got strides: {stride:?}"
    );
    torch_check!(storage_offset >= 0, "Tensor: invalid storage offset {storage_offset}");
    check_size_nonnegative(size)?;
    let needed = compute_storage_nbytes(size, stride, meta.itemsize(), storage_offset)?;
    let nbytes = meta.storage()?.nbytes();
    torch_check!(
        needed <= nbytes || meta.device().is_meta(),
        "setStorage: sizes {size:?}, strides {stride:?}, storage offset {storage_offset}, and \
         itemsize {} requiring a storage size of {needed} are out of bounds for storage of size \
         {nbytes}",
        meta.itemsize()
    );
    Ok(())
}

/// Looks at the same memory in another way, in place (`setStrided`).
pub fn as_strided_(
    self_: &Tensor,
    size: &[i64],
    stride: &[i64],
    storage_offset: Option<i64>,
) -> Result<Tensor> {
    let meta = self_.meta();
    let storage_offset = storage_offset.unwrap_or(meta.storage_offset());
    check_strided(&meta, size, stride, storage_offset)?;
    self_
        .as_impl()
        .update_meta(|own| own.set_sizes_and_strides(size, stride, Some(storage_offset)))?;
    Ok(self_.shallow_clone())
}
