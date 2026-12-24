// SPDX-License-Identifier: BSD-3-Clause

//! GPU backend: kernels written in Rust with CubeCL for Metal and CUDA.

#[allow(dead_code)]
mod command;
mod generator;
pub mod mps;
#[allow(non_snake_case)]
mod native;
mod stream;

use std::sync::{Once, OnceLock};
use torch2rust_aten::{Backend, TensorIterator, register_backend};
use torch2rust_c10::{Device, DeviceType, DispatchKey, Result, SharedGenerator, set_allocator};

struct Mps;

impl Backend for Mps {
    fn device_type(&self) -> DeviceType {
        DeviceType::MPS
    }
    fn device_count(&self) -> usize {
        usize::from(mps::is_available())
    }
    fn current_device(&self) -> Device {
        mps::MPS
    }
    fn copy(&self, iterator: &mut TensorIterator, non_blocking: bool) -> Result<()> {
        native::copy::copy(iterator, non_blocking)
    }
    fn synchronize(&self, device: Device) -> Result<()> {
        stream::queue(device)?.synchronize()
    }
    fn default_generator(&self, _device: Device) -> Result<SharedGenerator> {
        Ok(default_generator())
    }
    fn new_generator(&self, device: Device) -> Result<SharedGenerator> {
        Ok(generator::create(device))
    }
    fn kernels_cast(&self) -> bool {
        true
    }
}

/// The generator of `mps` for calls that name none.
fn default_generator() -> SharedGenerator {
    static DEFAULT: OnceLock<SharedGenerator> = OnceLock::new();
    DEFAULT.get_or_init(|| generator::create(mps::MPS)).clone()
}

/// Registers the GPU.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        set_allocator(DeviceType::MPS, &mps::ALLOCATOR, 0);
        register_backend(&Mps, || native::kernels().register(DispatchKey::MPS));
    });
}
