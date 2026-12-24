// SPDX-License-Identifier: BSD-3-Clause

//! GPU backend: kernels written in Rust with CubeCL for Metal and CUDA.
//!
//! [`register`] adds the device `mps` on Macs with Apple processors. With the feature `cuda`, it also
//! adds the experimental device `cuda`, which has never run on the hardware ([`cuda`]).
//!
//! # From an operator to the GPU
//!
//! - `native` has the kernels and the table that says which operator uses which. A kernel is a
//!   `#[cube]` function, which CubeCL translates to the language of the GPU.
//! - `command` describes kernels and calls of them.
//! - `joining` makes one kernel of several elementwise commands if nobody can see the results in
//!   between.
//! - `stream` collects the calls of all threads in one queue for each device, and sends them in
//!   groups. The trait `CommandStream` hides how: `mps` encodes commands for Metal itself, which costs
//!   a tenth of what CubeCL's runtime takes, and `cuda` uses that runtime.
//! - `mps` has everything that calls Metal, with the memory of the device.

// Without a stream, nothing launches the kernels. They compile nevertheless, so that a mistake in them
// shows on every system.
#![cfg_attr(not(any(target_os = "macos", feature = "cuda")), allow(dead_code))]

mod command;
#[cfg(any(feature = "cuda", all(target_os = "macos", feature = "metal-native")))]
mod cubecl_stream;
#[cfg_attr(not(feature = "cuda"), path = "cuda_missing.rs")]
pub mod cuda;
mod generator;
mod joining;
mod memory;
pub mod mps;
#[allow(non_snake_case)]
mod native;
mod stream;

use std::sync::{Once, OnceLock};
use torch2rust_aten::{Backend, Generator, TensorIterator, register_backend};
use torch2rust_c10::{Device, DeviceType, DispatchKey, Result};

/// How operators become commands of the GPU, for tests and measurements.
pub mod commands {
    pub use crate::joining::{CommandCounts, Joining, set_joining};
    use torch2rust_c10::{Device, Result};

    /// Counts the commands of all operators that were called on the device so far. Those that wait for
    /// others to join them are encoded first.
    pub fn try_counts(device: Device) -> Result<CommandCounts> {
        let mut queue = crate::stream::queue(device)?;
        queue.encode_waiting();
        Ok(queue.counts())
    }
}

/// A kind of GPU, of which the first one is used.
struct GpuBackend {
    device: Device,
    is_available: fn() -> bool,
    generator: OnceLock<Generator>,
}

impl GpuBackend {
    const fn new(device: Device, is_available: fn() -> bool) -> GpuBackend {
        GpuBackend { device, is_available, generator: OnceLock::new() }
    }
}

impl Backend for GpuBackend {
    fn device_type(&self) -> DeviceType {
        self.device.device_type()
    }

    fn device_count(&self) -> usize {
        usize::from((self.is_available)())
    }

    fn current_device(&self) -> Device {
        self.device
    }

    fn copy(&self, iterator: &mut TensorIterator, non_blocking: bool) -> Result<()> {
        native::copy::copy(iterator, non_blocking)
    }

    fn synchronize(&self, device: Device) -> Result<()> {
        stream::queue(device)?.synchronize()
    }

    fn default_generator(&self, _device: Device) -> Result<Generator> {
        Ok(self.generator.get_or_init(|| generator::create(self.device)).clone())
    }

    fn new_generator(&self, device: Device) -> Result<Generator> {
        Ok(generator::create(device))
    }

    fn kernels_cast(&self) -> bool {
        true
    }

    fn begin_composite(&self) -> Result<()> {
        stream::queue(self.device)?.begin_composite();
        Ok(())
    }

    fn end_composite(&self) {
        if let Ok(mut queue) = stream::queue(self.device) {
            queue.end_composite();
        }
    }

    /// The tensor exists at this moment, so its command is not joined with those that read it.
    fn observe(&self) -> Result<()> {
        stream::queue(self.device)?.encode_waiting();
        Ok(())
    }
}

static MPS: GpuBackend = GpuBackend::new(mps::MPS, mps::is_available);
#[cfg(feature = "cuda")]
static CUDA: GpuBackend = GpuBackend::new(cuda::CUDA, cuda::is_available);

/// Registers the GPUs, whether or not this machine has one. A device that is missing gives an error
/// when it is used.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        #[cfg(target_os = "macos")]
        torch2rust_c10::set_allocator(DeviceType::MPS, &mps::ALLOCATOR, 0);
        register_backend(&MPS, || native::kernels().register(DispatchKey::MPS));
        #[cfg(feature = "cuda")]
        {
            torch2rust_c10::set_allocator(DeviceType::CUDA, &cuda::ALLOCATOR, 0);
            register_backend(&CUDA, || native::kernels().register(DispatchKey::CUDA));
        }
    });
}
