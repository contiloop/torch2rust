// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/cuda/CUDAFunctions.cpp (missing: streams, the version of a driver that is too old)

//! Asks the driver of NVIDIA for the GPU. All unsafe calls into the driver are in this file.
//!
//! CubeCL panics if a call to the driver fails while it starts, and a panic is printed even if somebody
//! catches it. So the same calls are made here before, where a failure is an error.

use super::indexed;
use crate::cubecl_stream::{CubeAllocator, CubeDevice};
use cudarc::driver::result::{self, DriverError};
use cudarc::driver::sys;
use std::ptr::null_mut;
use torch2rust_c10::{Error, Result, torch_check, torch_error};

pub(super) type CudaDevice = CubeDevice;

pub(crate) static ALLOCATOR: CubeAllocator = CubeAllocator(super::device_at, 0);

pub(super) fn allocator(index: usize) -> &'static CubeAllocator {
    static ALLOCATORS: std::sync::LazyLock<Vec<CubeAllocator>> = std::sync::LazyLock::new(|| {
        (0..super::device_count()).map(|i| CubeAllocator(super::device_at, i)).collect()
    });
    &ALLOCATORS[index]
}

/// The functions of the driver that are called here and while CubeCL starts. The crate `cudarc` panics for one
/// that is missing.
const FUNCTIONS: &[&str] = &[
    "cuCtxGetCurrent",
    "cuCtxSetCurrent",
    "cuDeviceGet",
    "cuDeviceGetAttribute",
    "cuDeviceGetCount",
    "cuDeviceGetName",
    "cuDeviceGetPCIBusId",
    "cuDevicePrimaryCtxRelease_v2",
    "cuDevicePrimaryCtxRetain",
    "cuDeviceTotalMem_v2",
    "cuDriverGetVersion",
    "cuGetErrorString",
    "cuMemGetInfo_v2",
    "cuInit",
    "cuStreamCreate",
    "cuStreamDestroy_v2",
];

fn failed(error: DriverError) -> Error {
    torch_error!(Runtime, "the NVIDIA driver reports an error: {error}")
}

/// Whether there is a driver with a GPU (`device_count_ensure_non_zero`).
pub(super) fn check_driver() -> Result<usize> {
    // SAFETY: this only loads the library, which the driver of NVIDIA makes for programs like this one.
    let is_there = unsafe { sys::is_culib_present() };
    torch_check!(
        is_there,
        "Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU and installed a \
         driver from http://www.nvidia.com/Download/index.aspx"
    );
    // SAFETY: as above.
    let library = unsafe { sys::culib() };
    for name in FUNCTIONS {
        // SAFETY: the function is only looked up, and never called through this type.
        let function = unsafe { library.get::<unsafe extern "C" fn()>(name.as_bytes()) };
        torch_check!(
            function.is_ok(),
            "The NVIDIA driver on your system cannot be used, because it has no function {name}."
        );
    }
    let count = result::init().and_then(|()| result::device::get_count());
    if let Err(DriverError(sys::CUresult::CUDA_ERROR_NO_DEVICE)) | Ok(0) = count {
        return Err(torch_error!(Runtime, "No CUDA GPUs are available"));
    }
    count.map(|n| n as usize).map_err(failed)
}

/// Whether a program can work with the GPU at the moment. It may have no memory left, for example.
fn check_context(index: usize) -> Result<(), DriverError> {
    in_context(index, || {
        let stream = result::stream::create(result::stream::StreamKind::NonBlocking)?;
        // SAFETY: the stream was just created and no operation uses it.
        unsafe { result::stream::destroy(stream) }
    })
}

fn in_context<T>(
    index: usize,
    body: impl FnOnce() -> Result<T, DriverError>,
) -> Result<T, DriverError> {
    let device = result::device::get(index as i32)?;
    let before = result::ctx::get_current()?;
    // SAFETY: the device comes from the driver. The context is released once below, and the thread gets back
    // the one that it had. The stream is destroyed while its context is there, and nothing uses it.
    unsafe {
        let context = result::primary_ctx::retain(device)?;
        let value = result::ctx::set_current(context).and_then(|()| body());
        let restored = result::ctx::set_current(before.unwrap_or(null_mut()));
        let released = result::primary_ctx::release(device);
        let value = value?;
        restored.and(released).map(|()| value)
    }
}

/// Starts CubeCL's runtime on the GPU. Call it after [`check_driver`].
pub(super) fn start(index: usize) -> Result<CudaDevice> {
    check_context(index).map_err(failed)?;
    let start =
        || cubecl::Device::cuda(index).ok().map(|device| CubeDevice::new(indexed(index), &device));
    std::panic::catch_unwind(start)
        .ok()
        .flatten()
        .ok_or_else(|| torch_error!(Runtime, "CubeCL cannot use the NVIDIA GPU of this machine"))
}

pub(super) fn name(index: usize) -> Result<String> {
    result::device::get(index as i32).and_then(result::device::get_name).map_err(failed)
}

pub(super) fn properties(index: usize) -> Result<super::DeviceProperties> {
    use sys::CUdevice_attribute as Attribute;
    let dev = result::device::get(index as i32).map_err(failed)?;
    let attribute = |key| {
        // SAFETY: dev is a visible device returned by the initialized driver.
        unsafe { result::device::get_attribute(dev, key) }.map_err(failed)
    };
    // SAFETY: the same device handle remains valid for the lifetime of the driver.
    let total_memory = unsafe { result::device::total_mem(dev) }.map_err(failed)?;
    Ok(super::DeviceProperties {
        name: name(index)?,
        major: attribute(Attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
        minor: attribute(Attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        multi_processor_count: attribute(Attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        total_memory,
    })
}

pub(super) fn memory_info(index: usize) -> Result<(usize, usize)> {
    in_context(index, result::mem_get_info).map_err(failed)
}

/// The number of threads in a full grid of 256-thread random-number blocks.
pub(super) fn random_grid_threads(index: usize) -> Result<u32> {
    use sys::CUdevice_attribute as Attribute;
    let dev = result::device::get(index as i32).map_err(failed)?;
    // SAFETY: dev is a visible device returned by the initialized driver.
    let (sm, threads) = unsafe {
        (
            result::device::get_attribute(dev, Attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .map_err(failed)?,
            result::device::get_attribute(
                dev,
                Attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
            )
            .map_err(failed)?,
        )
    };
    torch_check!(sm > 0 && threads >= 256, "Invalid CUDA grid limits");
    Ok(sm as u32 * (threads as u32 / 256) * 256)
}
