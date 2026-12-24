// SPDX-License-Identifier: BSD-3-Clause

//! The GPU of a Mac (`torch.mps`).

#[path = "MPSAllocator.rs"]
mod mps_allocator;
#[path = "MPSDevice.rs"]
mod mps_device;
#[path = "MPSStream.rs"]
mod mps_stream;

pub(crate) use mps_allocator::ALLOCATOR;
pub use mps_device::is_available;

use crate::stream::{Gpu, Queue};
use mps_stream::{Device, MPSStream};
use std::sync::OnceLock;
use torch2rust_aten::Tensor;
use torch2rust_c10::{DeviceType, Result, SharedGenerator, torch_error};

fn find() -> Option<&'static Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    DEVICE.get_or_init(|| if is_available() { Device::find() } else { None }).as_ref()
}

fn device() -> Result<&'static Device> {
    find().ok_or_else(|| torch_error!(NotImplemented, "this machine has no device 'mps'"))
}

pub(crate) fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let stream = MPSStream::new(find()?)?;
        Some(Gpu::new(Queue::new(Box::new(stream))))
    })
    .as_ref()
}

/// The device `mps`.
pub const MPS: torch2rust_c10::Device = torch2rust_c10::Device::new(DeviceType::MPS, 0);

/// Waits until the GPU has finished all commands (`torch.mps.synchronize`).
///
/// Operators return before the GPU has done their work, so an error on the GPU comes later, from
/// whatever waits next: this function, or an operator that needs a number on the CPU. An index outside
/// a tensor is such an error. The kernels leave out the elements at such places and never touch other
/// memory. If several threads use the GPU, the one that waits first gets the error.
pub fn synchronize() -> Result<()> {
    crate::stream::queue(MPS)?.synchronize()
}

/// The bytes that tensors use now (`torch.mps.current_allocated_memory`).
pub fn current_allocated_memory() -> usize {
    ALLOCATOR.current_allocated_memory()
}

/// The bytes that were taken from the system, with those that wait for new tensors
/// (`torch.mps.driver_allocated_memory`).
pub fn driver_allocated_memory() -> usize {
    ALLOCATOR.driver_allocated_memory()
}

/// How many bytes the GPU can use without getting slower (`torch.mps.recommended_max_memory`).
pub fn recommended_max_memory() -> Result<usize> {
    Ok(device()?.recommended_max_memory())
}

fn default_generator() -> Result<SharedGenerator> {
    device()?;
    Ok(crate::default_generator())
}

/// Sets the seed for the random numbers of the GPU (`torch.mps.manual_seed`).
pub fn manual_seed(seed: u64) -> Result<()> {
    default_generator()?.lock().set_current_seed(seed);
    Ok(())
}

/// Sets the seed to a random number and returns it (`torch.mps.seed`).
pub fn seed() -> Result<u64> {
    Ok(default_generator()?.lock().seed())
}

/// The state of the random numbers as a tensor of bytes (`torch.mps.get_rng_state`).
pub fn get_rng_state() -> Result<Tensor> {
    default_generator()?.lock().get_state().map(Tensor::from_impl)
}

/// Goes back to a state from [`get_rng_state`] (`torch.mps.set_rng_state`).
pub fn set_rng_state(state: &Tensor) -> Result<()> {
    default_generator()?.lock().set_state(state.as_impl())
}

/// Gives the memory that no tensor uses back to the system (`torch.mps.empty_cache`). Waits for the
/// commands that may still use it.
pub fn empty_cache() {
    let Some(gpu) = gpu() else { return };
    // Hold the queue, so that no new command uses the memory meanwhile.
    let mut queue = gpu.lock();
    queue.finish();
    ALLOCATOR.release_unused();
}
