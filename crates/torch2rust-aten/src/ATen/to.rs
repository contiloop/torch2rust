// SPDX-License-Identifier: BSD-3-Clause

//! `to`, one method for what are several overloads in the original.

use crate::{Tensor, ops};
use torch2rust_c10::{Device, DeviceType, MemoryFormat, Result, ScalarType};

/// Where [`Tensor::to`] moves a tensor and what it converts it to. It comes from a device, a type,
/// both as a pair in either order, or another tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ToOptions {
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

/// Optional arguments of [`Tensor::to`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ToOpts {
    /// Do not wait for a copy between devices. The values of a copy on the CPU are not there before
    /// the next synchronization.
    pub non_blocking: bool,
    /// Copy even if nothing changes.
    pub copy: bool,
    pub memory_format: Option<MemoryFormat>,
}

impl From<Device> for ToOptions {
    fn from(device: Device) -> Self {
        ToOptions { device: Some(device), dtype: None }
    }
}

impl From<DeviceType> for ToOptions {
    fn from(device: DeviceType) -> Self {
        Device::from(device).into()
    }
}

impl From<ScalarType> for ToOptions {
    fn from(dtype: ScalarType) -> Self {
        ToOptions { device: None, dtype: Some(dtype) }
    }
}

macro_rules! from_pairs {
    ($($device:ty),*) => { $(
        impl From<($device, ScalarType)> for ToOptions {
            fn from((device, dtype): ($device, ScalarType)) -> Self {
                ToOptions { device: Some(device.into()), dtype: Some(dtype) }
            }
        }

        impl From<(ScalarType, $device)> for ToOptions {
            fn from((dtype, device): (ScalarType, $device)) -> Self {
                (device, dtype).into()
            }
        }
    )* };
}

from_pairs!(Device, DeviceType);

/// The device and type of another tensor.
impl From<&Tensor> for ToOptions {
    fn from(other: &Tensor) -> Self {
        (other.device(), other.dtype()).into()
    }
}

impl Tensor {
    /// The tensor on another device or in another type: `x.to(Device::from_str("mps")?)`,
    /// `x.to(ScalarType::Double)`, `x.to((device, dtype))` or `x.to(&other)`. Returns the tensor
    /// itself if it is there and has the type already.
    #[track_caller]
    pub fn to(&self, target: impl Into<ToOptions>) -> Tensor {
        self.to_opts(target, ToOpts::default())
    }

    /// Like [`Tensor::to`], but returns the error.
    pub fn try_to(&self, target: impl Into<ToOptions>) -> Result<Tensor> {
        self.try_to_opts(target, ToOpts::default())
    }

    #[track_caller]
    pub fn to_opts(&self, target: impl Into<ToOptions>, opts: ToOpts) -> Tensor {
        self.try_to_opts(target, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::to_opts`], but returns the error.
    pub fn try_to_opts(&self, target: impl Into<ToOptions>, opts: ToOpts) -> Result<Tensor> {
        let ToOptions { device, dtype } = target.into();
        let ToOpts { non_blocking, copy, memory_format } = opts;
        ops::to::call(self, dtype, None, device, None, non_blocking, copy, memory_format)
    }

    /// The tensor on the CPU. For a tensor on another device, this waits for the commands before.
    #[track_caller]
    pub fn cpu(&self) -> Tensor {
        self.to(DeviceType::CPU)
    }

    /// Like [`Tensor::cpu`], but returns the error.
    pub fn try_cpu(&self) -> Result<Tensor> {
        self.try_to(DeviceType::CPU)
    }
}
