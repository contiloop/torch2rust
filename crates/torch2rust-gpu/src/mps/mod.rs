// SPDX-License-Identifier: BSD-3-Clause

//! The GPU of a Mac (`torch.mps`).

#[cfg(all(target_os = "macos", not(feature = "metal-native")))]
#[path = "MPSAllocator.rs"]
mod mps_allocator;
#[cfg(target_os = "macos")]
#[path = "MPSDevice.rs"]
mod mps_device;
#[cfg(all(target_os = "macos", not(feature = "metal-native")))]
#[path = "MPSStream.rs"]
mod mps_stream;

#[cfg(not(target_os = "macos"))]
use missing as driver;
#[cfg(all(target_os = "macos", not(feature = "metal-native")))]
use own as driver;
#[cfg(all(target_os = "macos", feature = "metal-native"))]
use with_cubecl as driver;

#[cfg(target_os = "macos")]
pub(crate) use driver::ALLOCATOR;
pub(crate) use driver::gpu;
pub use driver::{
    current_allocated_memory, driver_allocated_memory, empty_cache, is_available,
    try_recommended_max_memory,
};

use torch2rust_aten::{Generator, Tensor};
use torch2rust_c10::{DeviceType, Result};

/// Commands and memory as this crate handles them itself.
#[cfg(all(target_os = "macos", not(feature = "metal-native")))]
mod own {
    use super::mps_stream::{Device, MPSStream};
    use crate::stream::{Gpu, Queue};
    use std::sync::OnceLock;
    use torch2rust_c10::{Result, torch_error};

    pub(crate) use super::mps_allocator::ALLOCATOR;
    pub use super::mps_device::is_available;

    fn find() -> Option<&'static Device> {
        static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
        DEVICE.get_or_init(|| if is_available() { Device::find() } else { None }).as_ref()
    }

    pub(in crate::mps) fn device() -> Result<&'static Device> {
        crate::refuse_copies(super::MPS.device_type())?;
        find().ok_or_else(|| torch_error!(NotImplemented, "this machine has no device 'mps'"))
    }

    pub(crate) fn gpu() -> Option<&'static Gpu> {
        static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
        GPU.get_or_init(|| {
            let stream = MPSStream::new(find()?)?;
            Some(Gpu::new(Queue::new(super::MPS, Box::new(stream))))
        })
        .as_ref()
    }

    /// Gives the memory that no tensor uses back to the system (`torch.mps.empty_cache`). Waits for
    /// the commands that may still use it.
    pub fn empty_cache() {
        let Some(gpu) = gpu() else { return };
        // Hold the queue, so that no new command uses the memory meanwhile.
        let mut queue = gpu.lock();
        queue.finish();
        ALLOCATOR.release_unused();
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

    /// Like [`super::recommended_max_memory`], but returns the error.
    pub fn try_recommended_max_memory() -> Result<usize> {
        Ok(device()?.recommended_max_memory())
    }
}

/// The same functions with the runtime of CubeCL, to test on a Mac what CUDA uses.
#[cfg(all(target_os = "macos", feature = "metal-native"))]
mod with_cubecl {
    use crate::cubecl_stream::{CubeAllocator, CubeDevice};
    use crate::stream::Gpu;
    use std::sync::OnceLock;
    use torch2rust_c10::{Result, torch_error};

    pub use super::mps_device::is_available;

    pub(crate) static ALLOCATOR: CubeAllocator = CubeAllocator(|_| try_device(), 0);

    pub(super) fn device() -> Option<&'static CubeDevice> {
        static DEVICE: OnceLock<Option<CubeDevice>> = OnceLock::new();
        let metal = cubecl::Device::Metal(Default::default());
        DEVICE.get_or_init(|| is_available().then(|| CubeDevice::new(super::MPS, &metal))).as_ref()
    }

    pub(super) fn set_fraction(fraction: f64) -> Result<()> {
        let limit = if fraction == 0.0 {
            usize::MAX
        } else {
            (try_recommended_max_memory()? as f64 * fraction) as usize
        };
        try_device()?.set_limit(limit);
        Ok(())
    }

    fn try_device() -> Result<&'static CubeDevice> {
        device().ok_or_else(|| torch_error!(NotImplemented, "this machine has no device 'mps'"))
    }

    pub(crate) fn gpu() -> Option<&'static Gpu> {
        device().map(CubeDevice::gpu)
    }

    pub fn empty_cache() {
        if let Some(device) = device() {
            device.empty_cache();
        }
    }

    pub fn current_allocated_memory() -> usize {
        device().map_or(0, CubeDevice::allocated_memory)
    }

    pub fn driver_allocated_memory() -> usize {
        device().map_or(0, CubeDevice::reserved_memory)
    }

    pub fn try_recommended_max_memory() -> Result<usize> {
        let device = super::mps_device::find_device();
        let device = device
            .ok_or_else(|| torch_error!(NotImplemented, "this machine has no device 'mps'"))?;
        Ok(objc2_metal::MTLDevice::recommendedMaxWorkingSetSize(&*device) as usize)
    }
}

/// What is left of these functions on other systems.
#[cfg(not(target_os = "macos"))]
mod missing {
    use crate::stream::Gpu;
    use torch2rust_c10::{Result, torch_error};

    pub(crate) fn gpu() -> Option<&'static Gpu> {
        None
    }

    pub fn is_available() -> bool {
        false
    }

    pub fn empty_cache() {}

    pub fn current_allocated_memory() -> usize {
        0
    }

    pub fn driver_allocated_memory() -> usize {
        0
    }

    pub fn try_recommended_max_memory() -> Result<usize> {
        Err(torch_error!(NotImplemented, "this machine has no device 'mps'"))
    }
}

/// The device `mps`.
pub const MPS: torch2rust_c10::Device = torch2rust_c10::Device::new(DeviceType::MPS, 0);

/// The number of GPUs, which is 0 or 1 (`torch.mps.device_count`).
pub fn device_count() -> usize {
    usize::from(is_available())
}

/// Waits until the GPU has finished all commands (`torch.mps.synchronize`).
///
/// Operators return before the GPU has done their work, so an error on the GPU comes later, from
/// whatever waits next: this function, or an operator that needs a number on the CPU. An index outside
/// a tensor is such an error. The kernels leave out the elements at such places and never touch other
/// memory. If several threads use the GPU, the one that waits first gets the error.
#[track_caller]
pub fn synchronize() {
    try_synchronize().unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`synchronize`], but returns the error.
pub fn try_synchronize() -> Result<()> {
    crate::stream::queue(MPS)?.synchronize()
}

fn default_generator() -> Result<Generator> {
    // Fails on a machine without a GPU.
    crate::stream::gpu(MPS)?;
    torch2rust_aten::Backend::default_generator(&crate::MPS, MPS)
}

/// Sets the seed for the random numbers of the GPU (`torch.mps.manual_seed`).
#[track_caller]
pub fn manual_seed(seed: u64) {
    try_manual_seed(seed).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`manual_seed`], but returns the error.
pub fn try_manual_seed(seed: u64) -> Result<()> {
    default_generator()?.manual_seed(seed);
    Ok(())
}

/// Sets the seed to a random number and returns it (`torch.mps.seed`).
#[track_caller]
pub fn seed() -> u64 {
    try_seed().unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`seed`], but returns the error.
pub fn try_seed() -> Result<u64> {
    Ok(default_generator()?.seed())
}

/// The state of the random numbers as a tensor of bytes (`torch.mps.get_rng_state`).
#[track_caller]
pub fn get_rng_state() -> Tensor {
    try_get_rng_state().unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`get_rng_state`], but returns the error.
pub fn try_get_rng_state() -> Result<Tensor> {
    default_generator()?.try_get_state()
}

/// Goes back to a state from [`get_rng_state`] (`torch.mps.set_rng_state`).
#[track_caller]
pub fn set_rng_state(new_state: &Tensor) {
    try_set_rng_state(new_state).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`set_rng_state`], but returns the error.
pub fn try_set_rng_state(new_state: &Tensor) -> Result<()> {
    default_generator()?.try_set_state(new_state)
}

/// How many bytes the GPU can use without getting slower (`torch.mps.recommended_max_memory`).
#[track_caller]
pub fn recommended_max_memory() -> usize {
    try_recommended_max_memory().unwrap_or_else(|error| panic!("{error}"))
}

/// Limit Metal memory to a fraction of the recommended working set. Zero removes the limit.
pub fn set_per_process_memory_fraction(fraction: f64) {
    try_set_per_process_memory_fraction(fraction).unwrap_or_else(|error| panic!("{error}"));
}

pub fn try_set_per_process_memory_fraction(fraction: f64) -> Result<()> {
    torch2rust_c10::torch_check_value!(
        (0.0..=2.0).contains(&fraction),
        "Invalid fraction value: {fraction}. Allowed range: 0~2"
    );
    crate::check_mps()?;
    #[cfg(all(target_os = "macos", not(feature = "metal-native")))]
    mps_allocator::set_fraction(fraction);
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    driver::set_fraction(fraction)?;
    Ok(())
}

/// A marker on the single MPS queue. Recording waits for completion and uses a host timestamp.
pub type Event = crate::event::Event;

/// Allocator counters. CubeCL does not expose a high-water mark for reserved bytes.
pub fn allocator_stats() -> std::collections::BTreeMap<&'static str, usize> {
    #[cfg(all(target_os = "macos", not(feature = "metal-native")))]
    {
        let [allocated, peak, reserved, peak_reserved, total, freed] = ALLOCATOR.stats();
        std::collections::BTreeMap::from([
            ("allocated_bytes.all.current", allocated),
            ("allocated_bytes.all.allocated", total),
            ("allocated_bytes.all.freed", freed),
            ("allocated_bytes.all.peak", peak),
            ("reserved_bytes.all.current", reserved),
            ("reserved_bytes.all.peak", peak_reserved),
        ])
    }
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    {
        let Some(device) = driver::device() else { return Default::default() };
        std::collections::BTreeMap::from([
            ("allocated_bytes.all.current", device.allocated_memory()),
            ("allocated_bytes.all.allocated", device.allocated_totals().0),
            ("allocated_bytes.all.freed", device.allocated_totals().1),
            ("allocated_bytes.all.peak", device.max_allocated_memory()),
            ("reserved_bytes.all.current", device.reserved_memory()),
        ])
    }
    #[cfg(not(target_os = "macos"))]
    Default::default()
}

/// Reset cumulative counts without changing live allocations or peaks.
pub fn reset_accumulated_memory_stats() {
    #[cfg(all(target_os = "macos", not(feature = "metal-native")))]
    ALLOCATOR.reset_totals();
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    if let Some(device) = driver::device() {
        device.reset_totals();
    }
}

/// Start measuring high-water marks from the current allocation.
pub fn reset_peak_memory_stats() {
    #[cfg(all(target_os = "macos", not(feature = "metal-native")))]
    ALLOCATOR.reset_peaks();
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    if let Some(device) = driver::device() {
        device.reset_max_allocated_memory();
    }
}

/// The device name reported by Metal.
pub fn try_get_name() -> Result<String> {
    #[cfg(target_os = "macos")]
    if is_available() && !torch2rust_c10::fork::is_copy() {
        use objc2_metal::MTLDevice;
        if let Some(device) = mps_device::find_device() {
            return Ok(device.name().to_string());
        }
    }
    Err(torch2rust_c10::torch_error!(NotImplemented, "MPS device name is unavailable"))
}
pub fn get_name() -> String {
    try_get_name().unwrap()
}

/// The Apple GPU core count, when reported by the I/O Registry.
pub fn try_get_core_count() -> Result<usize> {
    #[cfg(target_os = "macos")]
    if is_available()
        && !torch2rust_c10::fork::is_copy()
        && let Some(count) = mps_device::core_count()
    {
        return Ok(count);
    }
    Err(torch2rust_c10::torch_error!(NotImplemented, "MPS GPU core count is unavailable"))
}
pub fn get_core_count() -> usize {
    try_get_core_count().unwrap()
}

pub fn is_macos_or_newer(major: isize, minor: isize) -> bool {
    #[cfg(target_os = "macos")]
    if !torch2rust_c10::fork::is_copy() {
        return mps_device::macos_version() >= (major, minor);
    }
    let _ = (major, minor);
    false
}
