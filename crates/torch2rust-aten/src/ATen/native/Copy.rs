// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Copy.h
//   partial aten/src/ATen/native/Copy.cpp (missing: quantized and complex and Vulkan and Metal paths, copy_ignoring_overlaps)

//! Copies elements between tensors, types and devices.

use crate::backend::get_backend;
use crate::expand_utils::infer_size;
use crate::memory_overlap::{MemOverlap, has_internal_overlap};
use crate::{Tensor, TensorIteratorConfig, ops};
use torch2rust_c10::{Result, torch_check, torch_check_not_implemented};

/// `copy_` for every combination of devices. The backend that is not the CPU does the copy
/// ([`crate::backend::Backend::copy`]).
pub fn copy_(self_: &Tensor, src: &Tensor, non_blocking: bool) -> Result<Tensor> {
    if self_.is_same(src) {
        return Ok(self_.shallow_clone());
    }
    let (to, from) = (self_.meta(), src.meta());
    if to.device().is_meta() {
        let shape = infer_size(to.sizes(), from.sizes())?;
        torch_check!(
            *to.sizes() == *shape,
            "output with shape {:?} doesn't match the broadcast shape {shape:?}",
            to.sizes()
        );
        return Ok(self_.shallow_clone());
    }
    torch_check_not_implemented!(
        !from.device().is_meta(),
        "Cannot copy out of meta tensor; no data!"
    );
    let is_same_data = to.storage()?.is_alias_of(from.storage()?)
        && to.storage_offset() == from.storage_offset()
        && to.strides() == from.strides()
        && to.sizes() == from.sizes()
        && to.dtype() == from.dtype()
        && to.is_conj() == from.is_conj()
        && to.is_neg() == from.is_neg();
    if is_same_data {
        return Ok(self_.shallow_clone());
    }
    let mut iter = TensorIteratorConfig::new()
        .resize_outputs(false)
        .check_all_same_dtype(false)
        .check_all_same_device(false)
        .add_output(self_)
        .add_const_input(src)
        .build()?;
    if iter.numel() > 0 {
        if from.dtype().is_complex_type()
            && !to.dtype().is_complex_type()
            && to.dtype() != torch2rust_c10::ScalarType::Bool
        {
            torch2rust_c10::torch_warn_once!(
                "Casting complex values to real discards the imaginary part"
            );
        }
        let device = if from.device().is_cpu() { to.device() } else { from.device() };
        get_backend(device.device_type())?.copy(&mut iter, non_blocking)?;
    }
    Ok(self_.shallow_clone())
}

/// A copy of `src` in the shape of `self_`, whose elements do not matter.
pub fn copy(self_: &Tensor, src: &Tensor, non_blocking: bool) -> Result<Tensor> {
    let meta = self_.meta();
    let (dtype, device) = (Some(meta.dtype()), Some(meta.device()));
    let (sizes, strides) = (meta.sizes(), meta.strides());
    let elements = (meta.storage()?.nbytes() / meta.itemsize()) as i64;
    let result = if elements == 0 {
        ops::empty_strided::call(sizes, strides, dtype, None, device, None)?
    } else if has_internal_overlap(&meta) == MemOverlap::Yes {
        ops::empty_like::call(self_, None, None, None, None, None)?
    } else {
        // Also the place in the storage stays (`clone_preserve_strides`).
        let storage = ops::empty::call(&[elements], dtype, None, device, None, None)?;
        ops::as_strided::call(&storage, sizes, strides, Some(meta.storage_offset()))?
    };
    ops::copy_::call(&result, src, non_blocking)
}
