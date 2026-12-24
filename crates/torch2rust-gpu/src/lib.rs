// SPDX-License-Identifier: BSD-3-Clause

//! GPU backend: kernels written in Rust with CubeCL for Metal and CUDA.

#[allow(dead_code)]
mod command;
pub mod mps;
#[allow(non_snake_case)]
mod native;
mod stream;

use std::sync::Once;
use torch2rust_aten::cpu_generator_impl::create_cpu_generator;
use torch2rust_aten::{Backend, TensorIterator, register_backend};
use torch2rust_c10::{
    DEFAULT_RNG_SEED_VAL, Device, DeviceType, DispatchKey, Result, SharedGenerator, set_allocator,
};

struct Mps;

impl Backend for Mps {
    fn device_type(&self) -> DeviceType {
        DeviceType::MPS
    }
    fn device_count(&self) -> usize {
        usize::from(mps::is_available())
    }
    fn current_device(&self) -> Device {
        Device::new(DeviceType::MPS, 0)
    }
    fn copy(&self, iterator: &mut TensorIterator, non_blocking: bool) -> Result<()> {
        native::copy::copy(iterator, non_blocking)
    }
    fn synchronize(&self, device: Device) -> Result<()> {
        stream::queue(device)?.synchronize()
    }
    fn default_generator(&self, _device: Device) -> Result<SharedGenerator> {
        static DEFAULT: std::sync::OnceLock<SharedGenerator> = std::sync::OnceLock::new();
        Ok(DEFAULT.get_or_init(|| create_cpu_generator(DEFAULT_RNG_SEED_VAL)).clone())
    }
    fn new_generator(&self, _device: Device) -> Result<SharedGenerator> {
        Ok(create_cpu_generator(DEFAULT_RNG_SEED_VAL))
    }
    fn kernels_cast(&self) -> bool {
        true
    }
}

/// Registers the GPU.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        set_allocator(DeviceType::MPS, &mps::ALLOCATOR, 0);
        register_backend(&Mps, || native::kernels().register(DispatchKey::MPS));
    });
}
