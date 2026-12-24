// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/Context.h (missing: deterministic algorithms, settings of outside libraries, float precision, versions of outside libraries)
//   merged  aten/src/ATen/Context.cpp

//! The random number generators of the devices.

use crate::Generator;
use crate::backend::{ensure_has_index, get_backend};
use crate::cpu_generator_impl::get_default_cpu_generator;
use torch2rust_c10::{Device, Result};

/// The generator that operators on the device use when a call names none.
pub fn default_generator(device: Device) -> Result<Generator> {
    if device.is_cpu() {
        return Ok(get_default_cpu_generator().clone());
    }
    get_backend(device.device_type())?.default_generator(ensure_has_index(device)?)
}

/// A new generator for a device (`torch.Generator(device)`).
pub fn make_generator(device: Device) -> Result<Generator> {
    if device.is_cpu() {
        return Ok(Generator::new());
    }
    get_backend(device.device_type())?.new_generator(ensure_has_index(device)?)
}
