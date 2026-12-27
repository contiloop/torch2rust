// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/mps/MPSGeneratorImpl.h
//   replaced aten/src/ATen/mps/MPSGeneratorImpl.mm
//   replaced aten/src/ATen/cuda/CUDAGeneratorImpl.h
//   replaced aten/src/ATen/cuda/CUDAGeneratorImpl.cpp
//   replaced aten/src/ATen/core/PhiloxRNGEngine.h

//! Random number generators of GPUs.
//!
//! A GPU draws many numbers at once, so its generator is a function instead of a sequence: Philox
//! turns a seed and a counter into four random words. Every thread has a counter of its own. The
//! generator only remembers the seed and how many counters are used up, and so its state is 16 bytes,
//! as for CUDA in the original.

use crate::stream::gpu;
use parking_lot::Mutex;
use std::any::Any;
use std::sync::Arc;
use torch2rust_aten::backend::get_backend;
use torch2rust_aten::{Generator, Tensor};
use torch2rust_c10::{
    DEFAULT_RNG_SEED_VAL, Device, DeviceType, DispatchKey, DispatchKeySet, GeneratorImpl, Result,
    ScalarType, SharedGenerator, TensorImpl, get_non_deterministic_random, torch_check,
    torch_check_type, torch_error,
};

#[derive(Debug, Clone)]
pub(crate) struct GpuGeneratorImpl {
    device: Device,
    seed: u64,
    /// CUDA exposes the offset in 32-bit words. MPS counts Philox blocks.
    offset: u64,
}

const STATE_SIZE: usize = 16;

/// A new generator with the default seed.
pub(crate) fn create(device: Device) -> Generator {
    Generator::from_impl(GpuGeneratorImpl { device, seed: DEFAULT_RNG_SEED_VAL, offset: 0 })
}

/// The seed and the counters of one kernel call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Counters {
    pub seed: u64,
    pub first: u64,
}

impl Counters {
    /// Takes counters from a generator, or from that of the device if the call names none.
    pub fn take(generator: Option<&Generator>, device: Device, count: u64) -> Result<Counters> {
        // Makes sure that the device exists.
        gpu(device)?;
        let default;
        let generator = match generator {
            Some(generator) => generator,
            None => {
                default = get_backend(device.device_type())?.default_generator(device)?;
                &default
            }
        };
        let mut generator = generator.lock();
        let own = generator.device();
        torch2rust_c10::torch_check!(
            own == device,
            "Expected a generator on {device}, but found {own}"
        );
        let any: &mut dyn Any = &mut *generator;
        let generator = any.downcast_mut::<GpuGeneratorImpl>().ok_or_else(|| {
            torch_error!(
                Runtime,
                "Expected a '{}' device type for generator but found '{}'",
                device.device_type(),
                own.device_type()
            )
        })?;
        // Kernels take 128-bit Philox counters. Keep the public CUDA state in
        // words for checkpoint interchange, without changing MPS or the block
        // index of any existing kernel.
        let units = if device.is_cuda() { 4 } else { 1 };
        let first = generator.offset / units;
        generator.offset = generator.offset.wrapping_add(count.wrapping_mul(units));
        Ok(Counters { seed: generator.seed, first })
    }

    /// The numbers as the kernels take them.
    pub fn words(self) -> [u32; 4] {
        let [seed, first] = [self.seed, self.first].map(|x| [x as u32, (x >> 32) as u32]);
        [seed[0], seed[1], first[0], first[1]]
    }
}

impl GeneratorImpl for GpuGeneratorImpl {
    fn set_current_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.offset = 0;
    }

    fn current_seed(&self) -> u64 {
        self.seed
    }

    fn seed(&mut self) -> u64 {
        let seed = get_non_deterministic_random(self.device.device_type() == DeviceType::CUDA);
        self.set_current_seed(seed);
        seed
    }

    fn set_offset(&mut self, offset: u64) -> Result<()> {
        self.offset = offset;
        Ok(())
    }

    fn get_offset(&self) -> Result<u64> {
        Ok(self.offset)
    }

    fn set_state(&mut self, new_state: &TensorImpl) -> Result<()> {
        let state = new_state.shallow_copy_and_detach(new_state.version_counter());
        let state = Tensor::from_impl(Arc::new(state));
        torch_check_type!(
            state.dtype() == ScalarType::Byte && state.device().is_cpu(),
            "RNG state must be a torch.ByteTensor"
        );
        let state: Vec<u8> = state.try_to_vec()?;
        torch_check!(state.len() == STATE_SIZE, "RNG state is wrong size");
        let word = |start: usize| u64::from_le_bytes(std::array::from_fn(|i| state[start + i]));
        (self.seed, self.offset) = (word(0), word(8));
        Ok(())
    }

    fn get_state(&self) -> Result<Arc<TensorImpl>> {
        let state = [self.seed.to_le_bytes(), self.offset.to_le_bytes()].concat();
        Tensor::try_from_slice(&state, [STATE_SIZE as i64]).map(Tensor::into_impl)
    }

    fn device(&self) -> Device {
        self.device
    }

    fn key_set(&self) -> DispatchKeySet {
        match self.device.device_type() {
            DeviceType::CUDA => DispatchKey::CUDA.into(),
            _ => DispatchKey::MPS.into(),
        }
    }

    fn clone_impl(&self) -> SharedGenerator {
        Arc::new(Mutex::new(self.clone()))
    }
}

/// Philox 4x32 with ten rounds, on the CPU. The kernels have the same function.
pub(crate) fn philox(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let [a, b] = [(PHILOX_M[0], counter[0]), (PHILOX_M[1], counter[2])]
            .map(|(m, c)| u64::from(m) * u64::from(c));
        let high = |x: u64| (x >> 32) as u32;
        counter =
            [high(b) ^ counter[1] ^ key[0], b as u32, high(a) ^ counter[3] ^ key[1], a as u32];
        key = [key[0].wrapping_add(PHILOX_W[0]), key[1].wrapping_add(PHILOX_W[1])];
    }
    counter
}

pub(crate) const PHILOX_M: [u32; 2] = [0xD251_1F53, 0xCD9E_8D57];
pub(crate) const PHILOX_W: [u32; 2] = [0x9E37_79B9, 0xBB67_AE85];

#[cfg(test)]
mod tests {
    use super::*;

    /// The test vectors of Random123, the library that the authors of Philox published.
    #[test]
    fn philox_gives_the_published_numbers() {
        assert_eq!(philox([0; 4], [0; 2]), [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);
        assert_eq!(
            philox([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        assert_eq!(
            philox(
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0]
            ),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );
    }
}
