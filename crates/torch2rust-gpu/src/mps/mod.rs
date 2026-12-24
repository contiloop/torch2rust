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
use torch2rust_c10::{Result, torch_error};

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

/// Gives the memory that no tensor uses back to the system (`torch.mps.empty_cache`). Waits for the
/// commands that may still use it.
pub fn empty_cache() {
    let Some(gpu) = gpu() else { return };
    // Hold the queue, so that no new command uses the memory meanwhile.
    let mut queue = gpu.lock();
    queue.finish();
    ALLOCATOR.release_unused();
}
