// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/random.py (missing: fork_rng, thread_safe_generator)

//! The seed and the state of the generators that belong to the whole program.
//!
//! An operator that draws numbers without being given a [`Generator`] takes them from the default one of
//! its device.

use crate::backend::backends;
use crate::cpu_generator_impl::get_default_cpu_generator;
use crate::{Generator, Tensor};
use torch2rust_c10::{Device, DeviceType, Result};

/// The generator of the CPU for all operators that are not given one.
pub fn default_generator() -> Generator {
    get_default_cpu_generator().clone()
}

/// Seeds the default generators of all devices, and returns that of the CPU.
///
/// ```
/// # use torch2rust_aten::{initial_seed, manual_seed};
/// manual_seed(0);
/// assert_eq!(initial_seed(), 0);
/// ```
#[track_caller]
pub fn manual_seed(seed: u64) -> Generator {
    try_manual_seed(seed).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`manual_seed`], but returns the error of a device that does not work.
pub fn try_manual_seed(seed: u64) -> Result<Generator> {
    for backend in backends() {
        if backend.device_type() == DeviceType::CPU {
            continue;
        }
        for index in 0..backend.device_count() {
            let device = Device::new(backend.device_type(), index as i8);
            backend.default_generator(device)?.manual_seed(seed);
        }
    }
    Ok(default_generator().manual_seed(seed))
}

/// Seeds the default generators of all devices with a number that nobody can predict, and returns it.
#[track_caller]
pub fn seed() -> u64 {
    try_seed().unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`seed`], but returns the error of a device that does not work.
pub fn try_seed() -> Result<u64> {
    let seed = default_generator().seed();
    try_manual_seed(seed)?;
    Ok(seed)
}

/// The seed with which the default generator of the CPU started.
pub fn initial_seed() -> u64 {
    default_generator().initial_seed()
}

/// The state of the default generator of the CPU. It can be exchanged with PyTorch.
#[track_caller]
pub fn get_rng_state() -> Tensor {
    default_generator().get_state()
}

/// Like [`get_rng_state`], but returns the error.
pub fn try_get_rng_state() -> Result<Tensor> {
    default_generator().try_get_state()
}

/// Goes back to a state from [`get_rng_state`].
#[track_caller]
pub fn set_rng_state(new_state: &Tensor) {
    default_generator().set_state(new_state);
}

/// Like [`set_rng_state`], but returns the error: `Type` for a tensor that is not one of bytes, and
/// `Runtime` for one that is no state.
pub fn try_set_rng_state(new_state: &Tensor) -> Result<()> {
    default_generator().try_set_state(new_state)
}
