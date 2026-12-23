// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/Device.h
//   ported  c10/core/Device.cpp

//! The device that a tensor is on.

use crate::device_type::device_type_name;
use crate::{DeviceType, Error, Result, torch_check, torch_error};
use std::fmt;
use std::str::FromStr;

/// The number of a device among those of its kind; -1 stands for the current one.
pub type DeviceIndex = i8;

/// A kind of device and the number of one device of that kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Device {
    device_type: DeviceType,
    index: DeviceIndex,
}

impl Device {
    pub const fn new(device_type: DeviceType, index: DeviceIndex) -> Device {
        Device { device_type, index }
    }

    pub const fn device_type(self) -> DeviceType {
        self.device_type
    }

    pub const fn index(self) -> DeviceIndex {
        self.index
    }

    pub const fn has_index(self) -> bool {
        self.index != -1
    }

    pub const fn is_cpu(self) -> bool {
        matches!(self.device_type, DeviceType::CPU)
    }

    pub const fn is_cuda(self) -> bool {
        matches!(self.device_type, DeviceType::CUDA)
    }

    pub const fn is_mps(self) -> bool {
        matches!(self.device_type, DeviceType::MPS)
    }

    pub const fn is_meta(self) -> bool {
        matches!(self.device_type, DeviceType::Meta)
    }

    /// Whether tensors on the device may have any strides.
    pub const fn supports_as_strided(self) -> bool {
        !matches!(self.device_type, DeviceType::IPU | DeviceType::XLA | DeviceType::Lazy)
    }
}

/// The current device of the kind.
impl From<DeviceType> for Device {
    fn from(device_type: DeviceType) -> Device {
        Device::new(device_type, -1)
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.device_type)?;
        if self.has_index() { write!(f, ":{}", self.index) } else { Ok(()) }
    }
}

/// The kinds that a string may name. `metal` is absent, as in the original.
const PARSED_TYPES: [DeviceType; 20] = [
    DeviceType::CPU,
    DeviceType::CUDA,
    DeviceType::IPU,
    DeviceType::XPU,
    DeviceType::MKLDNN,
    DeviceType::OPENGL,
    DeviceType::OPENCL,
    DeviceType::IDEEP,
    DeviceType::HIP,
    DeviceType::VE,
    DeviceType::FPGA,
    DeviceType::MAIA,
    DeviceType::XLA,
    DeviceType::Lazy,
    DeviceType::Vulkan,
    DeviceType::MPS,
    DeviceType::Meta,
    DeviceType::HPU,
    DeviceType::MTIA,
    DeviceType::PrivateUse1,
];

fn parse_type(name: &str) -> Result<DeviceType> {
    let parsed = PARSED_TYPES.iter().find(|device| device_type_name(**device, true) == name);
    parsed.copied().ok_or_else(|| {
        // Not `join`: for an array of constant strings, LLVM optimizes it for several minutes.
        let mut names = String::new();
        for device in PARSED_TYPES {
            names.push_str(if names.is_empty() { "" } else { ", " });
            names.push_str(device_type_name(device, true));
        }
        torch_error!(
            Runtime,
            "Expected one of {names} device type at start of device string: {name}"
        )
    })
}

/// Reads strings of the form `([a-zA-Z_]+)(?::([1-9]\d*|0))?`, such as `cpu` and `cuda:1`.
impl FromStr for Device {
    type Err = Error;

    fn from_str(text: &str) -> Result<Device> {
        torch_check!(!text.is_empty(), "Device string must not be empty");
        let (name, index) = match text.split_once(':') {
            Some((name, index)) => (name, Some(index)),
            None => (text, None),
        };
        let is_name = |c: u8| c.is_ascii_alphabetic() || c == b'_';
        let is_index = |index: &str| {
            !index.is_empty()
                && index.bytes().all(|c| c.is_ascii_digit())
                && (index == "0" || !index.starts_with('0'))
        };
        torch_check!(
            !name.is_empty() && name.bytes().all(is_name) && index.is_none_or(is_index),
            "Invalid device string: '{text}'"
        );
        let index = match index {
            // The original narrows the number to eight bits without a check.
            Some(index) => index.parse::<i32>().map_err(|_| {
                torch_error!(
                    Runtime,
                    "Could not parse device index '{index}' in device string '{text}'"
                )
            })? as DeviceIndex,
            None => -1,
        };
        Ok(Device::new(parse_type(name)?, index))
    }
}
