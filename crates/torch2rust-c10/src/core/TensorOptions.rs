// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/TensorOptions.h (missing: backend, type_equal, backend_supports_empty_operator)
//   ported  c10/core/TensorOptions.cpp
//   merged  c10/core/DefaultTensorOptions.h

//! What a function that creates a tensor may be told about it.

use crate::dispatch_key::{to_backend_component, to_functionality_key};
use crate::{
    Device, DeviceType, DispatchKey, Layout, MemoryFormat, Result, ScalarType, get_default_dtype,
    torch_check_not_implemented, torch_error,
};
use std::fmt;

/// Options for the creation of a tensor. A missing option has the default that its getter returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TensorOptions {
    pub dtype_opt: Option<ScalarType>,
    pub device_opt: Option<Device>,
    pub layout_opt: Option<Layout>,
    pub requires_grad_opt: Option<bool>,
    pub pinned_memory_opt: Option<bool>,
    /// Has no default, because each operator treats its absence in its own way.
    pub memory_format_opt: Option<MemoryFormat>,
}

pub fn dtype_or_default(dtype: Option<ScalarType>) -> ScalarType {
    dtype.unwrap_or_else(get_default_dtype)
}

pub fn layout_or_default(layout: Option<Layout>) -> Layout {
    layout.unwrap_or(Layout::Strided)
}

pub fn device_or_default(device: Option<Device>) -> Device {
    device.unwrap_or(Device::from(DeviceType::CPU))
}

pub fn pinned_memory_or_default(pinned_memory: Option<bool>) -> bool {
    pinned_memory.unwrap_or(false)
}

impl TensorOptions {
    pub fn dtype(&self) -> ScalarType {
        dtype_or_default(self.dtype_opt)
    }

    pub fn device(&self) -> Device {
        device_or_default(self.device_opt)
    }

    pub fn layout(&self) -> Layout {
        layout_or_default(self.layout_opt)
    }

    pub fn requires_grad(&self) -> bool {
        self.requires_grad_opt.unwrap_or(false)
    }

    pub fn pinned_memory(&self) -> bool {
        pinned_memory_or_default(self.pinned_memory_opt)
    }

    /// These options with every option that `other` has replaced by it.
    #[must_use]
    pub fn merge_in(self, other: TensorOptions) -> TensorOptions {
        TensorOptions {
            dtype_opt: other.dtype_opt.or(self.dtype_opt),
            device_opt: other.device_opt.or(self.device_opt),
            layout_opt: other.layout_opt.or(self.layout_opt),
            requires_grad_opt: other.requires_grad_opt.or(self.requires_grad_opt),
            pinned_memory_opt: other.pinned_memory_opt.or(self.pinned_memory_opt),
            memory_format_opt: other.memory_format_opt.or(self.memory_format_opt),
        }
    }

    pub fn compute_dispatch_key(&self) -> Result<DispatchKey> {
        compute_dispatch_key(self.dtype_opt, self.layout_opt, self.device_opt)
    }
}

impl fmt::Display for TensorOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mark = |has: bool| if has { "" } else { " (default)" };
        write!(
            f,
            "TensorOptions(dtype={}{}, device={}{}, layout={}{}, requires_grad={}{}, \
             pinned_memory={}{}, memory_format=",
            self.dtype().name(),
            mark(self.dtype_opt.is_some()),
            self.device(),
            mark(self.device_opt.is_some()),
            self.layout(),
            mark(self.layout_opt.is_some()),
            self.requires_grad(),
            mark(self.requires_grad_opt.is_some()),
            self.pinned_memory(),
            mark(self.pinned_memory_opt.is_some()),
        )?;
        match self.memory_format_opt {
            Some(format) => write!(f, "{format})"),
            None => f.write_str("(nullopt))"),
        }
    }
}

/// The backend key of a tensor with these properties, from which `TensorImpl::new` derives the
/// other keys.
pub fn compute_dispatch_key(
    dtype: Option<ScalarType>,
    layout: Option<Layout>,
    device: Option<Device>,
) -> Result<DispatchKey> {
    let device = device_or_default(device).device_type();
    let layout = layout_or_default(layout);
    let backend = crate::dispatch_key::device_type_to_backend_component(device);
    let combine = |functionality| {
        let key =
            crate::dispatch_key::to_runtime_per_backend_functionality_key(functionality, backend);
        (backend != crate::BackendComponent::InvalidBit).then_some(key)
    };
    match layout {
        Layout::Strided | Layout::Jagged => {
            let is_quantized = dtype_or_default(dtype).is_qint_type();
            if let Some(key) =
                combine(if is_quantized { DispatchKey::Quantized } else { DispatchKey::Dense })
            {
                return Ok(key);
            }
            match device {
                DeviceType::FPGA => Ok(DispatchKey::FPGA),
                DeviceType::MAIA => Ok(DispatchKey::MAIA),
                DeviceType::Vulkan => Ok(DispatchKey::Vulkan),
                DeviceType::Metal => Ok(DispatchKey::Metal),
                other => Err(torch_error!(
                    Runtime,
                    "This is a grandfathered Caffe2 device type {other}, it shouldn't ever convert \
                     to a DispatchKey."
                )),
            }
        }
        Layout::Sparse => combine(DispatchKey::Sparse).ok_or_else(|| {
            torch_error!(NotImplemented, "Unsupported device type for sparse layout: {device}")
        }),
        Layout::Mkldnn => {
            torch_check_not_implemented!(
                device == DeviceType::CPU,
                "Unsupported device type for mkldnn layout: {device}"
            );
            Ok(DispatchKey::MkldnnCPU)
        }
        Layout::SparseCsr | Layout::SparseCsc | Layout::SparseBsr | Layout::SparseBsc => {
            combine(DispatchKey::SparseCsr).ok_or_else(|| {
                torch_error!(
                    NotImplemented,
                    "Unsupported device type for {layout} layout: {device}"
                )
            })
        }
    }
}

/// The layout of tensors with this backend key. The compressed sparse layouts share their key.
pub fn dispatch_key_to_layout(key: DispatchKey) -> Result<Layout> {
    match to_functionality_key(key) {
        DispatchKey::Sparse => Ok(Layout::Sparse),
        DispatchKey::SparseCsr => {
            Err(torch_error!(Runtime, "Cannot map DispatchKey {key} to a unique layout."))
        }
        DispatchKey::MkldnnCPU => Ok(Layout::Mkldnn),
        _ => Ok(Layout::Strided),
    }
}

/// The kind of device of tensors with this backend key.
pub fn dispatch_key_to_device_type(key: DispatchKey) -> Result<DeviceType> {
    match key {
        DispatchKey::MkldnnCPU => return Ok(DeviceType::CPU),
        DispatchKey::Vulkan => return Ok(DeviceType::Vulkan),
        DispatchKey::MAIA => return Ok(DeviceType::MAIA),
        _ => {}
    }
    let backend = to_backend_component(key);
    DeviceType::ALL
        .into_iter()
        .find(|device| {
            backend != crate::BackendComponent::InvalidBit
                && crate::dispatch_key::device_type_to_backend_component(*device) == backend
        })
        .ok_or_else(|| torch_error!(Runtime, "DispatchKey {key} doesn't correspond to a device"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn keys_and_properties_convert_both_ways() {
        for device in [DeviceType::CPU, DeviceType::CUDA, DeviceType::MPS, DeviceType::Meta] {
            for layout in [Layout::Strided, Layout::Sparse] {
                let options = TensorOptions {
                    device_opt: Some(device.into()),
                    layout_opt: Some(layout),
                    ..Default::default()
                };
                let key = options.compute_dispatch_key().unwrap();
                assert_eq!(dispatch_key_to_layout(key).unwrap(), layout);
                assert_eq!(dispatch_key_to_device_type(key).unwrap(), device);
            }
        }
        let error = dispatch_key_to_device_type(DispatchKey::Functionalize).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Runtime);
    }

    #[test]
    fn later_options_win() {
        let first = TensorOptions { dtype_opt: Some(ScalarType::Long), ..Default::default() };
        let second = TensorOptions { requires_grad_opt: Some(true), ..Default::default() };
        let merged = first.merge_in(second);
        assert_eq!((merged.dtype(), merged.requires_grad()), (ScalarType::Long, true));
        assert_eq!(second.merge_in(first), merged);
        assert_eq!(
            first.to_string(),
            "TensorOptions(dtype=int64, device=cpu (default), layout=Strided (default), \
             requires_grad=false (default), pinned_memory=false (default), \
             memory_format=(nullopt))"
        );
    }
}
