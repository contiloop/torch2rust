// SPDX-License-Identifier: BSD-3-Clause

//! # Random numbers
//!
//! With the same seed, the CPU gives the numbers of PyTorch. Operators take them from a generator that
//! belongs to the whole program, unless they get one of their own.

use crate::error::{freeing, returning, t2r_status};
use crate::get;
use crate::give::{Handle, free};
use crate::tensor::t2r_tensor;
use crate::types::t2r_device;
use torch2rust::{Generator, GeneratorOpts};

/// Seeds the generators that belong to the program, of all devices.
#[unsafe(no_mangle)]
pub extern "C" fn t2r_manual_seed(seed: u64) -> t2r_status {
    // SAFETY: there is no result.
    unsafe { returning((), || torch2rust::try_manual_seed(seed).map(drop)) }
}

/// Seeds them with a number that nobody can predict, and returns it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_seed(result: *mut u64) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, torch2rust::try_seed) }
}

/// The seed with which the generator of the CPU started.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_initial_seed(result: *mut u64) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(torch2rust::initial_seed())) }
}

/// The state of the generator of the CPU, as a tensor of bytes.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_get_rng_state(result: *mut *mut t2r_tensor) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, torch2rust::try_get_rng_state) }
}

/// Goes back to a state from t2r_get_rng_state().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_set_rng_state(state: *const t2r_tensor) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || torch2rust::try_set_rng_state(get::tensor(state, "state")?)) }
}

/// A source of random numbers (torch.Generator).
pub struct t2r_generator(Generator);

impl Handle for t2r_generator {}

impl t2r_generator {
    pub fn new(generator: Generator) -> t2r_generator {
        t2r_generator(generator)
    }

    pub fn get(&self) -> &Generator {
        &self.0
    }
}

/// Frees the generator.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_generator_free(generator: *mut t2r_generator) {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    freeing(|| unsafe { free(generator) });
}

/// A generator for the operators of a device. NULL is the CPU.
///
/// Free `result` with t2r_generator_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_generator_new(
    device: *const t2r_device,
    result: *mut *mut t2r_generator,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let device = get::optional_device(device, "device")?;
            let opts = device.map_or(GeneratorOpts::default(), |device| GeneratorOpts { device });
            Generator::try_new_opts(opts).map(t2r_generator)
        })
    }
}

/// Starts the numbers that belong to the seed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_generator_manual_seed(
    generator: *mut t2r_generator,
    seed: u64,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            get::required(generator, "generator")?.0.manual_seed(seed);
            Ok(())
        })
    }
}

/// Starts with a seed that nobody can predict, and returns it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_generator_seed(
    generator: *mut t2r_generator,
    result: *mut u64,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::required(generator, "generator")?.0.seed())) }
}

/// The seed with which the generator started.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_generator_initial_seed(
    generator: *const t2r_generator,
    result: *mut u64,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::required(generator, "generator")?.0.initial_seed())) }
}

/// The state of the generator, as a tensor of bytes.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_generator_get_state(
    generator: *const t2r_generator,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || get::required(generator, "generator")?.0.try_get_state()) }
}

/// Goes back to a state from t2r_generator_get_state().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_generator_set_state(
    generator: *mut t2r_generator,
    state: *const t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            get::required(generator, "generator")?.0.try_set_state(get::tensor(state, "state")?)
        })
    }
}
