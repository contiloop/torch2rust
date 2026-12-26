// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/TensorConversions.h
//   partial aten/src/ATen/native/TensorConversions.cpp (missing: operators outside selection.rs, sparse layouts)

//! Tensors in another type, on another device or in another memory format.

use crate::backend::ensure_has_index;
use crate::expand_utils::infer_dense_strides;
use crate::native::tensor_shape::new_view;
use crate::{Tensor, ops};
use torch2rust_c10::{
    Device, DimVector, Layout, MemoryFormat, Result, ScalarType, TensorOptions, torch_check,
};

/// What a tensor shall be converted to. Whatever is missing stays.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToTarget {
    pub dtype: Option<ScalarType>,
    pub layout: Option<Layout>,
    pub device: Option<Device>,
}

/// Whether `to` returns the tensor itself.
pub fn to_will_alias(
    self_: &Tensor,
    target: ToTarget,
    copy: bool,
    memory_format: Option<MemoryFormat>,
) -> bool {
    let format = memory_format.unwrap_or(MemoryFormat::Preserve);
    !copy
        && target.dtype.is_none_or(|dtype| dtype == self_.dtype())
        && target.layout.is_none_or(|layout| layout == self_.layout())
        && target.device.is_none_or(|device| device == self_.device())
        && (format == MemoryFormat::Preserve || self_.suggest_memory_format() == format)
}

fn to_impl(
    self_: &Tensor,
    target: ToTarget,
    pin_memory: Option<bool>,
    non_blocking: bool,
    copy: bool,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    if to_will_alias(self_, target, copy, memory_format) {
        return Ok(self_.shallow_clone());
    }
    let ToTarget { dtype, layout, device } = target;
    ops::_to_copy::call(self_, dtype, layout, device, pin_memory, non_blocking, memory_format)
}

#[allow(clippy::too_many_arguments)]
pub fn to(
    self_: &Tensor,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
    non_blocking: bool,
    copy: bool,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    let device = device.map(ensure_has_index).transpose()?;
    let target = ToTarget { dtype, layout, device };
    to_impl(self_, target, pin_memory, non_blocking, copy, memory_format)
}

pub fn to_device(
    self_: &Tensor,
    device: Device,
    dtype: ScalarType,
    non_blocking: bool,
    copy: bool,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    to(self_, Some(dtype), None, Some(device), None, non_blocking, copy, memory_format)
}

pub fn to_dtype(
    self_: &Tensor,
    dtype: ScalarType,
    non_blocking: bool,
    copy: bool,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    to(self_, Some(dtype), None, None, None, non_blocking, copy, memory_format)
}

pub fn to_other(
    self_: &Tensor,
    other: &Tensor,
    non_blocking: bool,
    copy: bool,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    let TensorOptions { dtype_opt: dtype, layout_opt: layout, device_opt: device, .. } =
        other.options();
    to(self_, dtype, layout, device, None, non_blocking, copy, memory_format)
}

pub fn _to_copy(
    self_: &Tensor,
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
    pin_memory: Option<bool>,
    non_blocking: bool,
    memory_format: Option<MemoryFormat>,
) -> Result<Tensor> {
    let meta = self_.meta();
    torch_check!(
        layout.is_none_or(|layout| layout == self_.layout()),
        "to(options) doesn't support converting to a different layout, but got self.layout being {} \
         and options.layout set as {}",
        self_.layout(),
        layout.unwrap_or(Layout::Strided)
    );
    let dtype = Some(dtype.unwrap_or(meta.dtype()));
    let device = Some(ensure_has_index(device.unwrap_or(meta.device()))?);
    let format = memory_format.unwrap_or(MemoryFormat::Preserve);
    let result = if format == MemoryFormat::Preserve {
        let strides = if meta.is_non_overlapping_and_dense() {
            DimVector::from_slice(meta.strides())
        } else {
            infer_dense_strides(meta.sizes(), meta.strides())
        };
        ops::empty_strided::call(meta.sizes(), &strides, dtype, layout, device, pin_memory)?
    } else {
        ops::empty::call(meta.sizes(), dtype, layout, device, pin_memory, Some(format))?
    };
    ops::copy_::call(&result, self_, non_blocking)
}

/// The same bytes as elements of another type.
pub fn view_dtype(self_: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    let meta = self_.meta();
    crate::empty_tensor::check_dtype(dtype, meta.device())?;
    torch_check!(
        !meta.is_conj() && !meta.is_neg(),
        "view with a different dtype is not supported for conjugate or negative view tensors"
    );
    let (old, new) = (meta.itemsize() as i64, dtype.element_size() as i64);
    let (mut sizes, mut strides) =
        (DimVector::from_slice(meta.sizes()), DimVector::from_slice(meta.strides()));
    let mut offset = meta.storage_offset();
    if old != new {
        let what = format!("to view {} as {dtype} (different element sizes)", meta.dtype());
        let Some(last) = sizes.len().checked_sub(1) else {
            return Err(torch2rust_c10::torch_error!(Runtime, "self.dim() cannot be 0 {what}"));
        };
        torch_check!(
            strides[last] == 1,
            "self.stride(-1) must be 1 {what}, but got {}",
            strides[last]
        );
        if old > new {
            let ratio = old / new;
            sizes[last] *= ratio;
            strides[..last].iter_mut().for_each(|stride| *stride *= ratio);
            offset *= ratio;
        } else {
            let ratio = new / old;
            torch_check!(
                sizes[last] % ratio == 0,
                "self.size(-1) must be divisible by {ratio} {what}, but got {}",
                sizes[last]
            );
            torch_check!(
                offset % ratio == 0,
                "self.storage_offset() must be divisible by {ratio} {what}, but got {offset}"
            );
            for (dim, stride) in strides[..last].iter_mut().enumerate() {
                torch_check!(
                    *stride % ratio == 0,
                    "self.stride({dim}) must be divisible by {ratio} {what}, but got {stride}"
                );
                *stride /= ratio;
            }
            sizes[last] /= ratio;
            offset /= ratio;
        }
    }
    new_view(self_, &meta, dtype, &sizes, &strides, offset)
}
