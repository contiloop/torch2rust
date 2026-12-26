// SPDX-License-Identifier: BSD-3-Clause

//! GPU backend: kernels written in Rust with CubeCL for Metal and CUDA.
//!
//! [`register`] adds the devices `mps`, for Macs with Apple processors, and `cuda`. The latter is an
//! experiment that has never run on the hardware. It needs the feature `cuda` and a switch in the program
//! ([`cuda`]).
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
pub mod cuda;
mod generator;
mod joining;
mod memory;
pub mod mps;
#[allow(non_snake_case)]
mod native;
#[cfg(test)]
mod recorder;
mod stream;

use std::sync::{Once, OnceLock};
use torch2rust_aten::{Backend, Generator, TensorIterator, register_backend};
use torch2rust_c10::{
    Device, DeviceType, DispatchKey, Result, torch_check, torch_check_not_implemented,
};

/// How operators become commands of the GPU, for tests and measurements.
pub mod commands {
    pub use crate::joining::{CommandCounts, Joining, set_joining};
    pub use crate::stream::set_matrix_blocks;
    use torch2rust_c10::{Device, Result};

    /// Counts the commands of all operators that were called on the device so far. Those that wait for
    /// others to join them are encoded first.
    pub fn try_counts(device: Device) -> Result<CommandCounts> {
        let mut queue = crate::stream::queue(device)?;
        queue.encode_waiting();
        Ok(queue.counts())
    }
}

fn allocator_for(device: Device) -> Result<&'static dyn torch2rust_c10::Allocator> {
    if device.is_cuda() {
        cuda::allocator(device)
    } else {
        torch2rust_c10::get_allocator(device.device_type())
    }
}

/// One registration for each kind of GPU.
struct GpuBackend {
    device: Device,
    /// Fails if there is no GPU, and says why.
    check: fn() -> Result<()>,
    generators: [OnceLock<Generator>; cuda::MAX_DEVICES],
}

impl GpuBackend {
    const fn new(device: Device, check: fn() -> Result<()>) -> GpuBackend {
        GpuBackend { device, check, generators: [const { OnceLock::new() }; cuda::MAX_DEVICES] }
    }
}

impl Backend for GpuBackend {
    fn device_type(&self) -> DeviceType {
        self.device.device_type()
    }

    fn device_count(&self) -> usize {
        if self.device.is_cuda() {
            cuda::device_count()
        } else {
            usize::from((self.check)().is_ok())
        }
    }

    fn check_device(&self) -> Result<()> {
        (self.check)()
    }

    fn current_device(&self) -> Device {
        if self.device.is_cuda() { cuda::current() } else { self.device }
    }

    fn allocator(&self, device: Device) -> Result<&'static dyn torch2rust_c10::Allocator> {
        allocator_for(device)
    }

    fn copy(&self, iterator: &mut TensorIterator, non_blocking: bool) -> Result<()> {
        native::copy::copy(iterator, non_blocking)
    }

    fn synchronize(&self, device: Device) -> Result<()> {
        stream::queue(device)?.synchronize()
    }

    fn default_generator(&self, device: Device) -> Result<Generator> {
        let device = if device.has_index() { device } else { self.current_device() };
        let create = || {
            let generator = generator::create(device);
            if self.device.is_cuda() {
                // The program may have called `manual_seed` before it switched the device on.
                generator.manual_seed(torch2rust_aten::initial_seed());
            }
            generator
        };
        Ok(self.generators[device.index() as usize].get_or_init(create).clone())
    }

    fn new_generator(&self, device: Device) -> Result<Generator> {
        Ok(generator::create(device))
    }

    fn kernels_cast(&self) -> bool {
        true
    }

    fn begin_composite(&self) -> Result<()> {
        stream::queue(self.current_device())?.begin_composite();
        Ok(())
    }

    fn end_composite(&self) {
        if let Ok(mut queue) = stream::queue(self.current_device()) {
            queue.end_composite();
        }
    }

    /// The tensor exists at this moment, so its command is not joined with those that read it.
    fn observe(&self) -> Result<()> {
        stream::queue(self.current_device())?.encode_waiting();
        Ok(())
    }
}

/// Fails in a process that is a copy of another one. The driver belongs to the process that has started it.
fn refuse_copies(device: DeviceType) -> Result<()> {
    let name = device.to_string().to_uppercase();
    torch_check!(
        !torch2rust_c10::fork::is_copy(),
        "Cannot re-initialize {name} in forked subprocess. To use {name} with multiprocessing, you must use \
         the 'spawn' start method"
    );
    Ok(())
}

fn check_mps() -> Result<()> {
    if cfg!(target_os = "macos") {
        refuse_copies(DeviceType::MPS)?;
    }
    torch_check_not_implemented!(mps::is_available(), "this machine has no device 'mps'");
    Ok(())
}

static MPS: GpuBackend = GpuBackend::new(mps::MPS, check_mps);
static CUDA: GpuBackend = GpuBackend::new(cuda::CUDA, cuda::check);

/// Registers the GPUs, whether or not this machine has one. A device that is missing gives an error
/// when it is used.
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        #[cfg(target_os = "macos")]
        torch2rust_c10::set_allocator(DeviceType::MPS, &mps::ALLOCATOR, 0);
        register_backend(&MPS, || native::kernels().register(DispatchKey::MPS));
        #[cfg(feature = "cuda")]
        torch2rust_c10::set_allocator(DeviceType::CUDA, &cuda::ALLOCATOR, 0);
        // Without the feature, every operator finds out that there is no device, and says why.
        register_backend(&CUDA, || native::kernels_without_float64().register(DispatchKey::CUDA));
    });
}
