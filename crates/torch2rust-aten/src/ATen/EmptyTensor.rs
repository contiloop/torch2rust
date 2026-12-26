// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/EmptyTensor.h (missing: symbolic sizes, empty_symint_meta, pinned memory)
//   partial aten/src/ATen/EmptyTensor.cpp (missing: symbolic sizes, empty_symint_meta, pinned memory)
//   merged  aten/src/ATen/native/MetaTensor.cpp

//! New tensors with memory that nobody has written to.
//!
//! One function serves every device, because the memory comes from the allocator that the backend
//! registered ([`torch2rust_c10::set_allocator`]). Fresh memory from the allocators of torch2rust is
//! initialized, so reading it is no undefined behaviour; which numbers are in it is not specified.

use crate::Tensor;
use crate::backend::{ensure_has_index, get_backend};
use std::sync::Arc;
use torch2rust_c10::strides::contiguous_strides;
use torch2rust_c10::tensor_options::{device_or_default, dtype_or_default, layout_or_default};
use torch2rust_c10::{
    Allocator, DataPtr, Device, DeviceType, DispatchKeySet, Layout, MemoryFormat, Result,
    ScalarType, Storage, TensorImpl, TensorOptions, compute_dispatch_key, get_allocator,
    torch_check, torch_check_not_implemented, torch_check_type, torch_error,
};

/// Gives storages of the meta device a size but no memory.
struct MetaAllocator;

impl Allocator for MetaAllocator {
    fn allocate(&'static self, _nbytes: usize) -> Result<DataPtr> {
        Ok(DataPtr::null(DeviceType::Meta.into()))
    }

    fn copy_data(&self, _dest: &mut DataPtr, _src: &DataPtr, _count: usize) -> Result<()> {
        Ok(())
    }
}

/// The allocator for new storages on a device.
fn allocator_for(device: Device) -> Result<&'static dyn Allocator> {
    if device.is_meta() {
        return Ok(&MetaAllocator);
    }
    if !device.is_cpu() {
        // Says clearly that the backend is missing, which an unset allocator would not.
        let current = get_backend(device.device_type())?.current_device();
        torch_check_not_implemented!(
            current == device,
            "torch2rust creates tensors only on the current device {current}, not on {device}"
        );
    }
    get_allocator(device.device_type())
}

pub fn check_size_nonnegative(size: &[i64]) -> Result<()> {
    torch_check!(
        size.iter().all(|length| *length >= 0),
        "Trying to create tensor with negative dimension {:?}: {size:?}",
        size.iter().find(|length| **length < 0)
    );
    Ok(())
}

/// The bytes that a contiguous tensor needs, its offset included.
pub fn compute_storage_nbytes_contiguous(
    sizes: &[i64],
    itemsize: usize,
    storage_offset: i64,
) -> Result<usize> {
    sizes
        .iter()
        .try_fold(1u64, |product, size| product.checked_mul(*size as u64))
        .and_then(|size| size.checked_add(storage_offset as u64)?.checked_mul(itemsize as u64))
        .filter(|size| *size <= i64::MAX as u64)
        .map(|size| size as usize)
        .ok_or_else(|| {
            torch_error!(Runtime, "Storage size calculation overflowed with sizes={sizes:?}")
        })
}

/// The bytes up to the end of the last element of a tensor with the given strides.
pub fn compute_storage_nbytes(
    sizes: &[i64],
    strides: &[i64],
    itemsize: usize,
    storage_offset: i64,
) -> Result<usize> {
    torch_check!(
        sizes.len() == strides.len(),
        "dimensionality of sizes ({}) must match dimensionality of strides ({})",
        sizes.len(),
        strides.len()
    );
    if sizes.contains(&0) {
        return Ok(0);
    }
    sizes
        .iter()
        .zip(strides)
        .try_fold(storage_offset as u64 + 1, |sum, (size, stride)| {
            sum.checked_add((*stride as u64).checked_mul(*size as u64 - 1)?)
        })
        .and_then(|size| size.checked_mul(itemsize as u64))
        .filter(|size| *size <= i64::MAX as u64)
        .map(|size| size as usize)
        .ok_or_else(|| {
            torch_error!(
                Runtime,
                "Storage size calculation overflowed with sizes={sizes:?} and strides={strides:?}"
            )
        })
}

/// Checks that torch2rust can store the type on the device.
pub(crate) fn check_dtype(dtype: ScalarType, device: Device) -> Result<()> {
    dtype.check_storage_supported()?;
    torch_check_not_implemented!(
        !(device.is_mps() || device.is_cuda())
            || !matches!(
                dtype,
                ScalarType::ComplexHalf
                    | ScalarType::ComplexFloat
                    | ScalarType::ComplexDouble
                    | ScalarType::Char
                    | ScalarType::Short
                    | ScalarType::UInt16
                    | ScalarType::UInt32
                    | ScalarType::UInt64
            ),
        "torch.{} is not supported on {device}",
        dtype.name()
    );
    torch_check_type!(
        !(device.is_mps() && dtype == ScalarType::Double),
        "Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. \
         Please use float32 instead."
    );
    Ok(())
}

fn new_tensor(
    nbytes: usize,
    dtype: ScalarType,
    device: Device,
    sizes: &[i64],
    strides: &[i64],
) -> Result<Tensor> {
    if dtype == ScalarType::ComplexHalf {
        torch2rust_c10::torch_warn_once!(
            "ComplexHalf support is experimental and many operators don't support it yet."
        );
    }
    let storage = Storage::allocate(nbytes, allocator_for(device)?, true)?;
    let key = compute_dispatch_key(Some(dtype), None, Some(device))?;
    let mut tensor = TensorImpl::new(storage, DispatchKeySet::from(key), dtype);
    tensor.get_mut().set_sizes_and_strides(sizes, strides, None)?;
    Ok(Tensor::from_impl(Arc::new(tensor)))
}

/// `empty_generic`: a tensor whose elements follow each other in the order of the memory format.
pub fn empty_generic(
    size: &[i64],
    dtype: ScalarType,
    device: Device,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    check_size_nonnegative(size)?;
    let device = ensure_has_index(device)?;
    check_dtype(dtype, device)?;
    let nbytes = compute_storage_nbytes_contiguous(size, dtype.element_size(), 0)?;
    let tensor = new_tensor(nbytes, dtype, device, size, &contiguous_strides(size)?)?;
    if let Some(format) = memory_format.filter(|format| *format != MemoryFormat::Contiguous) {
        tensor.as_impl().update_meta(|meta| meta.empty_tensor_restride(format))?;
    }
    Ok(tensor)
}

/// `empty_strided_generic`: a tensor with the given strides, and the memory that they span.
pub fn empty_strided_generic(
    size: &[i64],
    stride: &[i64],
    dtype: ScalarType,
    device: Device,
) -> Result<Tensor> {
    check_size_nonnegative(size)?;
    let device = ensure_has_index(device)?;
    check_dtype(dtype, device)?;
    let nbytes = compute_storage_nbytes(size, stride, dtype.element_size(), 0)?;
    new_tensor(nbytes, dtype, device, size, stride)
}

/// Like [`empty_generic`], with the options of an operator.
pub fn empty_with_options(size: &[i64], options: TensorOptions) -> Result<Tensor> {
    check_layout_and_pinning(options.layout_opt, options.pinned_memory_opt)?;
    empty_generic(size, options.dtype(), options.device(), options.memory_format_opt)
}

/// Like [`empty_strided_generic`], with the options of an operator.
pub fn empty_strided_with_options(
    size: &[i64],
    stride: &[i64],
    options: TensorOptions,
) -> Result<Tensor> {
    check_layout_and_pinning(options.layout_opt, options.pinned_memory_opt)?;
    empty_strided_generic(size, stride, options.dtype(), options.device())
}

/// A tensor on the CPU, without going through the dispatcher.
pub fn empty_cpu(
    size: &[i64],
    dtype: Option<ScalarType>,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    empty_generic(size, dtype_or_default(dtype), device_or_default(None), memory_format)
}

pub fn check_layout_and_pinning(layout: Option<Layout>, pin_memory: Option<bool>) -> Result<()> {
    let layout = layout_or_default(layout);
    torch_check_not_implemented!(
        layout == Layout::Strided,
        "torch2rust has only strided tensors, not the layout {layout}"
    );
    torch_check_not_implemented!(
        !pin_memory.unwrap_or(false),
        "torch2rust does not support pinned memory"
    );
    Ok(())
}
