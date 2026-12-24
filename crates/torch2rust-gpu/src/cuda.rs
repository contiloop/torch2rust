// SPDX-License-Identifier: BSD-3-Clause

//! GPUs of NVIDIA (`torch.cuda`), an experiment.
//!
//! These are the kernels of `mps`, compiled by CubeCL for CUDA. **They have never run on such a GPU.**
//! What is known is that they compile, that they are right on the GPU of a Mac, and that the command
//! stream of CubeCL gives the same results there. Only the first GPU is used, and matrix products have
//! no special kernel.

use crate::cubecl_stream::{CubeAllocator, CubeDevice, Found};
use crate::stream::Gpu;
use torch2rust_c10::{Device, DeviceType, Result};

pub const CUDA: Device = Device::new(DeviceType::CUDA, 0);

pub(crate) static ALLOCATOR: CubeAllocator = CubeAllocator(device);

fn device() -> Option<&'static CubeDevice> {
    static FOUND: Found = Found::new();
    let find = || {
        // CubeCL panics if the machine has no driver.
        let found = std::panic::catch_unwind(|| cubecl::Device::cuda(0).ok());
        found.ok().flatten()
    };
    FOUND.get_or_init(|| CubeDevice::new(CUDA, find)).as_ref()
}

pub(crate) fn gpu() -> Option<&'static Gpu> {
    device().map(|device| &device.gpu)
}

/// Whether there is a GPU with a driver (`torch.cuda.is_available`).
pub fn is_available() -> bool {
    device().is_some()
}

/// The number of GPUs that can be used, which is 0 or 1 (`torch.cuda.device_count`).
pub fn device_count() -> usize {
    usize::from(is_available())
}

/// Waits until the GPU has finished all commands (`torch.cuda.synchronize`). It reports errors like
/// [`crate::mps::synchronize`].
#[track_caller]
pub fn synchronize() {
    try_synchronize().unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`synchronize`], but returns the error.
pub fn try_synchronize() -> Result<()> {
    crate::stream::queue(CUDA)?.synchronize()
}

/// Gives memory that no tensor uses back to the system (`torch.cuda.empty_cache`). CubeCL may keep some
/// of it.
pub fn empty_cache() {
    if let Some(device) = device() {
        device.empty_cache();
    }
}

/// The bytes that tensors use now (`torch.cuda.memory_allocated`).
pub fn memory_allocated() -> usize {
    device().map_or(0, CubeDevice::current_allocated_memory)
}

/// The bytes that were taken from the system (`torch.cuda.memory_reserved`).
pub fn memory_reserved() -> usize {
    device().map_or(0, CubeDevice::reserved_memory)
}
