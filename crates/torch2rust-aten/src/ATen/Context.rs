// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/Context.h (missing: deterministic algorithms, settings of outside libraries, float precision, versions of outside libraries)
//   merged  aten/src/ATen/Context.cpp

//! Random number generators of the whole program.

use crate::backend::{backends, ensure_has_index, get_backend};
use crate::cpu_generator_impl::{create_cpu_generator, get_default_cpu_generator};
use torch2rust_c10::{DEFAULT_RNG_SEED_VAL, Device, DeviceType, Result, SharedGenerator};

/// The generator that operators on the device use when a call names none.
pub fn default_generator(device: Device) -> Result<SharedGenerator> {
    if device.is_cpu() {
        return Ok(get_default_cpu_generator().clone());
    }
    get_backend(device.device_type())?.default_generator(ensure_has_index(device)?)
}

/// A new generator for a device (`torch.Generator(device)`).
pub fn make_generator(device: Device) -> Result<SharedGenerator> {
    if device.is_cpu() {
        return Ok(create_cpu_generator(DEFAULT_RNG_SEED_VAL));
    }
    get_backend(device.device_type())?.new_generator(ensure_has_index(device)?)
}

/// Seeds the default generator of every device and returns that of the CPU.
pub fn manual_seed(seed: u64) -> Result<SharedGenerator> {
    let cpu = get_default_cpu_generator().clone();
    cpu.lock().set_current_seed(seed);
    for backend in backends() {
        if backend.device_type() == DeviceType::CPU {
            continue;
        }
        for index in 0..backend.device_count() {
            let device = Device::new(backend.device_type(), index as i8);
            backend.default_generator(device)?.lock().set_current_seed(seed);
        }
    }
    Ok(cpu)
}
