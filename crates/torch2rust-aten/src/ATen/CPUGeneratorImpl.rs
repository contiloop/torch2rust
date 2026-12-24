// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/CPUGeneratorImpl.h
//   ported  aten/src/ATen/CPUGeneratorImpl.cpp
//   replaced aten/src/ATen/core/Generator.h
//   replaced aten/src/ATen/core/Generator.cpp

//! The random number generator of the CPU. With the same seed it gives the numbers of PyTorch.

use crate::Tensor;
use crate::core::mt19937_rng_engine::{MERSENNE_STATE_N, Mt19937, Mt19937Data};
use parking_lot::{Mutex, MutexGuard};
use std::any::Any;
use std::sync::{Arc, OnceLock};
use torch2rust_c10::{
    DEFAULT_RNG_SEED_VAL, Device, DeviceType, DispatchKey, DispatchKeySet, GeneratorImpl, Result,
    ScalarType, SharedGenerator, TensorImpl, get_non_deterministic_random, torch_check,
    torch_error,
};

/// The bytes of a saved state (`CPUGeneratorImplState`). States can be exchanged with PyTorch, so
/// the layout is that of the structure in C++ on a 64-bit machine: the seed (8), `left` (4),
/// `seeded` (4), `next` (8), the 624 numbers of the state with 8 bytes each, three `double` for the
/// normal distribution (24), whether the second of them is valid (4) and padding (4), a `float` for
/// the normal distribution (4), whether it is valid (1), and padding (3).
pub const STATE_SIZE: usize = 24 + 8 * MERSENNE_STATE_N + 32 + 8;

#[derive(Debug, Clone)]
pub struct CPUGeneratorImpl {
    engine: Mt19937,
    /// The normal distribution makes two numbers at a time. The second one waits here.
    next_float_normal_sample: Option<f32>,
    next_double_normal_sample: Option<f64>,
}

impl CPUGeneratorImpl {
    pub fn new(seed: u64) -> CPUGeneratorImpl {
        CPUGeneratorImpl {
            engine: Mt19937::new(seed),
            next_float_normal_sample: None,
            next_double_normal_sample: None,
        }
    }

    #[inline]
    pub fn random(&mut self) -> u32 {
        self.engine.random()
    }

    /// The first number is the upper half.
    #[inline]
    pub fn random64(&mut self) -> u64 {
        let high = self.engine.random();
        let low = self.engine.random();
        u64::from(high) << 32 | u64::from(low)
    }

    /// The next numbers of [`CPUGeneratorImpl::random`].
    pub fn fill(&mut self, out: &mut [u32]) {
        self.engine.fill(out);
    }

    pub fn engine(&self) -> &Mt19937 {
        &self.engine
    }

    pub fn set_engine(&mut self, engine: Mt19937) {
        self.engine = engine;
    }

    /// Takes the number that the normal distribution left.
    pub fn take_next_float_normal_sample(&mut self) -> Option<f32> {
        self.next_float_normal_sample.take()
    }

    pub fn set_next_float_normal_sample(&mut self, sample: Option<f32>) {
        self.next_float_normal_sample = sample;
    }

    /// Takes the number that the normal distribution left.
    pub fn take_next_double_normal_sample(&mut self) -> Option<f64> {
        self.next_double_normal_sample.take()
    }

    pub fn set_next_double_normal_sample(&mut self, sample: Option<f64>) {
        self.next_double_normal_sample = sample;
    }

    /// See [`STATE_SIZE`].
    fn to_bytes(&self) -> Vec<u8> {
        let data = self.engine.data();
        let mut bytes = Vec::with_capacity(STATE_SIZE);
        bytes.extend(data.seed.to_le_bytes());
        bytes.extend(data.left.to_le_bytes());
        bytes.extend(i32::from(data.seeded).to_le_bytes());
        bytes.extend(u64::from(data.next).to_le_bytes());
        bytes.extend(data.state.iter().flat_map(|word| u64::from(*word).to_le_bytes()));
        let normal = self.next_double_normal_sample;
        for value in [0.0, normal.unwrap_or(0.0), 0.0] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend(u64::from(normal.is_some()).to_le_bytes());
        bytes.extend(self.next_float_normal_sample.unwrap_or(0.0).to_le_bytes());
        bytes.extend(u32::from(self.next_float_normal_sample.is_some()).to_le_bytes());
        bytes
    }

    fn from_bytes(bytes: &[u8]) -> Result<CPUGeneratorImpl> {
        torch_check!(
            bytes.len() == STATE_SIZE,
            "Expected a CPUGeneratorImplState of size {STATE_SIZE} but found the input RNG state \
             size to be {}",
            bytes.len()
        );
        fn read<const N: usize>(bytes: &[u8], offset: usize) -> [u8; N] {
            std::array::from_fn(|i| bytes[offset + i])
        }
        let after_state = 24 + 8 * MERSENNE_STATE_N;
        let engine = Mt19937::from_data(Mt19937Data {
            seed: u64::from_le_bytes(read(bytes, 0)),
            left: i32::from_le_bytes(read(bytes, 8)),
            seeded: i32::from_le_bytes(read(bytes, 12)) != 0,
            next: u64::from_le_bytes(read(bytes, 16)) as u32,
            state: std::array::from_fn(|i| u64::from_le_bytes(read(bytes, 24 + 8 * i)) as u32),
        });
        let has_double = i32::from_le_bytes(read(bytes, after_state + 24)) != 0;
        let has_float = bytes[after_state + 36] != 0;
        Ok(CPUGeneratorImpl {
            engine: engine.ok_or_else(|| torch_error!(Runtime, "Invalid mt19937 state"))?,
            next_double_normal_sample: has_double
                .then(|| f64::from_le_bytes(read(bytes, after_state + 8))),
            next_float_normal_sample: has_float
                .then(|| f32::from_le_bytes(read(bytes, after_state + 32))),
        })
    }
}

impl GeneratorImpl for CPUGeneratorImpl {
    fn set_current_seed(&mut self, seed: u64) {
        *self = CPUGeneratorImpl::new(seed);
    }

    fn current_seed(&self) -> u64 {
        self.engine.seed()
    }

    fn seed(&mut self) -> u64 {
        let seed = get_non_deterministic_random(false);
        self.set_current_seed(seed);
        seed
    }

    fn set_offset(&mut self, _offset: u64) -> Result<()> {
        Err(torch_error!(Runtime, "CPU Generator does not use offset"))
    }

    fn get_offset(&self) -> Result<u64> {
        Err(torch_error!(Runtime, "CPU Generator does not use offset"))
    }

    fn set_state(&mut self, new_state: &TensorImpl) -> Result<()> {
        let state = new_state.shallow_copy_and_detach(new_state.version_counter());
        let state = Tensor::from_impl(Arc::new(state));
        torch2rust_c10::torch_check_type!(
            state.dtype() == ScalarType::Byte && state.device().is_cpu(),
            "RNG state must be a torch.ByteTensor"
        );
        *self = CPUGeneratorImpl::from_bytes(&state.try_to_vec()?)?;
        Ok(())
    }

    fn get_state(&self) -> Result<Arc<TensorImpl>> {
        Tensor::try_from_slice(&self.to_bytes(), [STATE_SIZE as i64]).map(Tensor::into_impl)
    }

    fn device(&self) -> Device {
        DeviceType::CPU.into()
    }

    fn key_set(&self) -> DispatchKeySet {
        DispatchKey::CPU.into()
    }

    fn clone_impl(&self) -> SharedGenerator {
        Arc::new(Mutex::new(self.clone()))
    }
}

/// The generator that operators on the CPU use when a call names none. It starts with
/// [`DEFAULT_RNG_SEED_VAL`].
pub fn get_default_cpu_generator() -> &'static SharedGenerator {
    static DEFAULT: OnceLock<SharedGenerator> = OnceLock::new();
    DEFAULT.get_or_init(|| create_cpu_generator(DEFAULT_RNG_SEED_VAL))
}

pub fn create_cpu_generator(seed: u64) -> SharedGenerator {
    Arc::new(Mutex::new(CPUGeneratorImpl::new(seed)))
}

/// Runs `draw` with the given generator, or the default one, while no other thread draws from it.
/// The kernels of the CPU call it (`get_generator_or_default` and the lock of the generator).
pub fn with_cpu_generator<R>(
    generator: Option<&SharedGenerator>,
    draw: impl FnOnce(&mut CPUGeneratorImpl) -> R,
) -> Result<R> {
    let mut guard: MutexGuard<dyn GeneratorImpl> =
        generator.unwrap_or_else(|| get_default_cpu_generator()).lock();
    let device = guard.device();
    let any: &mut dyn Any = &mut *guard;
    let generator = any.downcast_mut().ok_or_else(|| {
        torch_error!(
            Runtime,
            "Expected a 'cpu' device type for generator but found '{}'",
            device.device_type()
        )
    })?;
    Ok(draw(generator))
}
