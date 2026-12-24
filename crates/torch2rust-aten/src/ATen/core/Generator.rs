// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/core/Generator.h (missing: undefined generators, pyobj)
//   ported  aten/src/ATen/core/Generator.cpp

//! The handle to a random number generator that users hold.

use crate::Tensor;
use crate::context::make_generator;
use crate::cpu_generator_impl::CPUGeneratorImpl;
use parking_lot::{Mutex, MutexGuard};
use std::fmt;
use std::sync::Arc;
use torch2rust_c10::{
    DEFAULT_RNG_SEED_VAL, Device, DeviceType, DispatchKeySet, GeneratorImpl, Result,
    SharedGenerator,
};

/// A source of random numbers (`torch.Generator`).
///
/// ```
/// use torch2rust_aten::Generator;
///
/// let generator = Generator::new().manual_seed(7);
/// let state = generator.get_state();
/// let first = generator.seed();
/// assert_eq!(generator.initial_seed(), first);
/// generator.set_state(&state);
/// assert_eq!(generator.initial_seed(), 7);
/// ```
///
/// A new generator has the seed 67280421310721. With the same seed, the generator of the CPU gives the
/// numbers of PyTorch, and that of a GPU gives the same numbers again, but others than PyTorch.
///
/// Copies of the handle are the same generator. An operator locks it for as long as it draws, so two
/// threads never get the same numbers, but which thread gets which is not determined.
#[derive(Clone)]
pub struct Generator(SharedGenerator);

/// Optional arguments of [`Generator::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneratorOpts {
    /// The device whose operators can use the generator.
    pub device: Device,
}

impl Default for GeneratorOpts {
    fn default() -> GeneratorOpts {
        GeneratorOpts { device: DeviceType::CPU.into() }
    }
}

impl Default for Generator {
    fn default() -> Generator {
        Generator::new()
    }
}

impl Generator {
    /// A generator for the CPU.
    pub fn new() -> Generator {
        Generator::from_impl(CPUGeneratorImpl::new(DEFAULT_RNG_SEED_VAL))
    }

    #[track_caller]
    pub fn new_opts(opts: GeneratorOpts) -> Generator {
        Generator::try_new_opts(opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Generator::new_opts`], but returns the error: `NotImplemented` for a device that does not
    /// exist.
    pub fn try_new_opts(opts: GeneratorOpts) -> Result<Generator> {
        make_generator(opts.device)
    }

    /// The generator of a backend.
    pub fn from_impl(implementation: impl GeneratorImpl) -> Generator {
        Generator(Arc::new(Mutex::new(implementation)))
    }

    /// Keeps other threads from drawing until the guard is dropped. The kernels call it.
    pub fn lock(&self) -> MutexGuard<'_, dyn GeneratorImpl + 'static> {
        self.0.lock()
    }

    /// Starts the numbers that belong to the seed, and returns the same generator.
    pub fn manual_seed(&self, seed: u64) -> Generator {
        self.lock().set_current_seed(seed);
        self.clone()
    }

    /// Starts with a seed that nobody can predict, and returns it.
    pub fn seed(&self) -> u64 {
        self.lock().seed()
    }

    /// The seed with which the generator started.
    pub fn initial_seed(&self) -> u64 {
        self.lock().current_seed()
    }

    /// Everything that decides about the next numbers, as a tensor of bytes. That of the CPU can be
    /// exchanged with PyTorch.
    #[track_caller]
    pub fn get_state(&self) -> Tensor {
        self.try_get_state().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Generator::get_state`], but returns the error.
    pub fn try_get_state(&self) -> Result<Tensor> {
        self.lock().get_state().map(Tensor::from_impl)
    }

    /// Goes back to a state from [`Generator::get_state`].
    #[track_caller]
    pub fn set_state(&self, new_state: &Tensor) {
        self.try_set_state(new_state).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Generator::set_state`], but returns the error: `Type` for a tensor that is not one of
    /// bytes, and `Runtime` for one that is no state.
    pub fn try_set_state(&self, new_state: &Tensor) -> Result<()> {
        self.lock().set_state(new_state.as_impl())
    }

    /// Another generator in the same state.
    pub fn clone_state(&self) -> Generator {
        Generator(self.lock().clone_impl())
    }

    /// The generator as `c10` knows it.
    #[doc(hidden)]
    pub fn shared(&self) -> &SharedGenerator {
        &self.0
    }

    pub fn device(&self) -> Device {
        self.lock().device()
    }

    pub fn key_set(&self) -> DispatchKeySet {
        self.lock().key_set()
    }
}

impl From<SharedGenerator> for Generator {
    fn from(generator: SharedGenerator) -> Generator {
        Generator(generator)
    }
}

/// Whether both are the same generator, and not only in the same state.
impl PartialEq for Generator {
    fn eq(&self, other: &Generator) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Generator {}

impl fmt::Debug for Generator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Generator(device={})", self.device())
    }
}
