// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/_utils.py (missing: _type, _to, _rebuild_tensor of files before the zip format, _rebuild_sparse_tensor, _rebuild_nested_tensor, _rebuild_device_tensor_from_cpu_tensor, _rebuild_device_tensor_from_numpy, _rebuild_meta_tensor_no_storage, _rebuild_wrapper_subclass, _rebuild_qtensor, _rebuild_parameter_with_state, conjugate and negative bits, flattening of tensors, devices, classproperty, render_call, _element_size, memory snapshots)

//! Makes tensors from what a file says about them.

use torch2rust_aten::Tensor;
use torch2rust_aten::empty_tensor::empty_generic;
use torch2rust_c10::{Result, ScalarType, Storage, torch_check};

/// A storage and the type of its elements. PyTorch keeps the type in the storage of a file and not in
/// the tensor.
#[derive(Debug, Clone)]
pub struct TypedStorage {
    pub storage: Storage,
    pub dtype: ScalarType,
}

/// As many dimensions as PyTorch can reduce.
pub const MAX_DIMS: usize = 64;

/// `_rebuild_tensor`: a view of the storage. Everything in the arguments may be wrong.
pub fn rebuild_tensor(
    storage: &Storage,
    dtype: ScalarType,
    storage_offset: i64,
    size: &[i64],
    stride: &[i64],
) -> Result<Tensor> {
    torch_check!(
        size.len() <= MAX_DIMS,
        "torch2rust reads tensors with at most {MAX_DIMS} dimensions, not {}",
        size.len()
    );
    torch_check!(storage_offset >= 0, "the storage offset {storage_offset} is negative");
    torch_check!(stride.iter().all(|stride| *stride >= 0), "a stride in {stride:?} is negative");
    // The numbers of a tensor without elements are not limited by its storage. They still must not
    // overflow in the operators that compute further shapes from them.
    let end = size.iter().zip(stride).try_fold(storage_offset, |end, (size, stride)| {
        end.checked_add((*size).max(1).checked_mul(*stride)?)
    });
    torch_check!(
        end.is_some_and(|end| end.checked_mul(dtype.element_size() as i64).is_some()),
        "Storage size calculation overflowed with sizes={size:?} and strides={stride:?}"
    );
    // Also checks that the device can have the type.
    let tensor = empty_generic(&[0], dtype, storage.device(), None)?;
    tensor.as_impl().update_meta(|meta| {
        meta.set_storage_keep_dtype(storage.clone());
        meta.set_sizes_and_strides(size, stride, Some(storage_offset))?;
        // The original makes the storage larger instead, unless it comes from a file.
        meta.check_storage_bounds(storage.nbytes())
    })?;
    Ok(tensor)
}

pub fn rebuild_tensor_v2(
    storage: &TypedStorage,
    storage_offset: i64,
    size: &[i64],
    stride: &[i64],
    requires_grad: bool,
) -> Result<Tensor> {
    rebuild_tensor_v3(&storage.storage, storage_offset, size, stride, requires_grad, storage.dtype)
}

/// The type comes from the arguments, and that of the storage does not count.
pub fn rebuild_tensor_v3(
    storage: &Storage,
    storage_offset: i64,
    size: &[i64],
    stride: &[i64],
    requires_grad: bool,
    dtype: ScalarType,
) -> Result<Tensor> {
    let tensor = rebuild_tensor(storage, dtype, storage_offset, size, stride)?;
    tensor.as_impl().set_requires_grad(requires_grad)?;
    Ok(tensor)
}

/// A parameter is a tensor like any other here.
pub fn rebuild_parameter(data: &Tensor, requires_grad: bool) -> Result<Tensor> {
    let meta = data.meta();
    let (storage, dtype) = (meta.storage()?, meta.dtype());
    let parameter =
        rebuild_tensor(storage, dtype, meta.storage_offset(), meta.sizes(), meta.strides())?;
    parameter.as_impl().set_requires_grad(requires_grad)?;
    Ok(parameter)
}
