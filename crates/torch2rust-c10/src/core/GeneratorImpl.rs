// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/GeneratorImpl.h (missing: pyobj)
//   ported  c10/core/GeneratorImpl.cpp

//! The interface of random number generators. The generator of the CPU, a Mersenne Twister, is in
//! `torch2rust-aten`.

use crate::{Device, DispatchKeySet, Result, TensorImpl, torch_error};
use parking_lot::Mutex;
use std::any::Any;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::Arc;

/// The seed of every generator that was not given another one.
pub const DEFAULT_RNG_SEED_VAL: u64 = 67280421310721;

/// A generator that several tensors and threads share.
///
/// An operator locks it for as long as it draws numbers. Two threads thus never get the same
/// numbers, but which thread gets which is not determined.
pub type SharedGenerator = Arc<Mutex<dyn GeneratorImpl>>;

/// The state of a random number generator. To get the implementation of a backend back, convert the
/// reference to `&mut dyn Any` and downcast.
pub trait GeneratorImpl: Any + Send {
    /// Restarts the sequence that belongs to the seed.
    fn set_current_seed(&mut self, seed: u64);

    fn current_seed(&self) -> u64;

    /// Restarts with a seed that nobody can predict, and returns it.
    fn seed(&mut self) -> u64;

    /// Moves within the sequence. Only some generators can.
    fn set_offset(&mut self, offset: u64) -> Result<()>;

    fn get_offset(&self) -> Result<u64>;

    /// Restores a state from [`GeneratorImpl::get_state`], a tensor of bytes.
    fn set_state(&mut self, new_state: &TensorImpl) -> Result<()>;

    fn get_state(&self) -> Result<Arc<TensorImpl>>;

    fn device(&self) -> Device;

    fn key_set(&self) -> DispatchKeySet;

    /// Another generator in the same state (`clone`).
    fn clone_impl(&self) -> SharedGenerator;

    fn graphsafe_set_state(&mut self, _new_state: &SharedGenerator) -> Result<()> {
        Err(torch_error!(NotImplemented, "graphsafe_set_state is not supported in this Generator"))
    }

    fn graphsafe_get_state(&self) -> Result<SharedGenerator> {
        Err(torch_error!(NotImplemented, "graphsafe_get_state is not supported in this Generator"))
    }
}

/// A seed that nobody can predict. For CUDA it has 53 bits, as in the original.
///
/// The original reads `/dev/urandom`. The standard library seeds its hash maps from the random
/// numbers of the operating system, which gives the same without access to files.
pub fn get_non_deterministic_random(is_cuda: bool) -> u64 {
    let random = RandomState::new().hash_one(0u64);
    if is_cuda { random & 0x1F_FFFF_FFFF_FFFF } else { random }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceType;
    use std::collections::HashSet;

    #[derive(Clone)]
    struct Counter(u64);

    impl GeneratorImpl for Counter {
        fn set_current_seed(&mut self, seed: u64) {
            self.0 = seed;
        }
        fn current_seed(&self) -> u64 {
            self.0
        }
        fn seed(&mut self) -> u64 {
            self.0 = get_non_deterministic_random(false);
            self.0
        }
        fn set_offset(&mut self, _offset: u64) -> Result<()> {
            Err(torch_error!(Runtime, "no offset"))
        }
        fn get_offset(&self) -> Result<u64> {
            Err(torch_error!(Runtime, "no offset"))
        }
        fn set_state(&mut self, _new_state: &TensorImpl) -> Result<()> {
            Err(torch_error!(Runtime, "no state"))
        }
        fn get_state(&self) -> Result<Arc<TensorImpl>> {
            Err(torch_error!(Runtime, "no state"))
        }
        fn device(&self) -> Device {
            DeviceType::CPU.into()
        }
        fn key_set(&self) -> DispatchKeySet {
            DispatchKeySet::EMPTY
        }
        fn clone_impl(&self) -> SharedGenerator {
            Arc::new(Mutex::new(self.clone()))
        }
    }

    #[test]
    fn a_shared_generator_can_be_cloned_and_downcast() {
        let shared: SharedGenerator = Arc::new(Mutex::new(Counter(DEFAULT_RNG_SEED_VAL)));
        let copy = shared.lock().clone_impl();
        shared.lock().set_current_seed(1);
        assert_eq!(copy.lock().current_seed(), DEFAULT_RNG_SEED_VAL);
        let mut guard = shared.lock();
        let any: &mut dyn Any = &mut *guard;
        assert_eq!(any.downcast_mut::<Counter>().unwrap().0, 1);
        assert!(guard.graphsafe_get_state().is_err());
    }

    #[test]
    fn unpredictable_seeds_differ() {
        let seeds: HashSet<u64> = (0..1000).map(|_| get_non_deterministic_random(false)).collect();
        assert_eq!(seeds.len(), 1000);
        assert!((0..1000).all(|_| get_non_deterministic_random(true) < 1 << 53));
    }
}
