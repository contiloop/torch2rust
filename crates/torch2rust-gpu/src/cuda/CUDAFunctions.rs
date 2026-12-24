// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/cuda/CUDAFunctions.cpp (missing: several GPUs, streams, the version of a driver that is too old)

//! Asks the driver of NVIDIA for the GPU. All unsafe calls into the driver are in this file.
//!
//! CubeCL panics if a call to the driver fails while it starts, and a panic is printed even if somebody
//! catches it. So the same calls are made here before, where a failure is an error.

use super::CUDA;
use crate::cubecl_stream::{CubeAllocator, CubeDevice};
use cudarc::driver::result::{self, DriverError};
use cudarc::driver::sys;
use std::ptr::null_mut;
use torch2rust_c10::{Error, Result, torch_check, torch_error};

pub(super) type CudaDevice = CubeDevice;

pub(crate) static ALLOCATOR: CubeAllocator = CubeAllocator(super::device);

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
    "cuInit",
    "cuStreamCreate",
    "cuStreamDestroy_v2",
];

fn failed(error: DriverError) -> Error {
    torch_error!(Runtime, "the NVIDIA driver reports an error: {error}")
}

/// Whether there is a driver with a GPU (`device_count_ensure_non_zero`).
pub(super) fn check_driver() -> Result<()> {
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
    count.and_then(|_| result::device::get(0)).map(|_| ()).map_err(failed)
}

/// Whether a program can work with the GPU at the moment. It may have no memory left, for example.
fn check_context() -> Result<(), DriverError> {
    let device = result::device::get(0)?;
    let before = result::ctx::get_current()?;
    // SAFETY: the device comes from the driver. The context is released once below, and the thread gets back
    // the one that it had. The stream is destroyed while its context is there, and nothing uses it.
    unsafe {
        let context = result::primary_ctx::retain(device)?;
        let stream = result::ctx::set_current(context)
            .and_then(|()| result::stream::create(result::stream::StreamKind::NonBlocking));
        let result = stream.and_then(|stream| result::stream::destroy(stream));
        let restored = result::ctx::set_current(before.unwrap_or(null_mut()));
        result.and(restored).and(result::primary_ctx::release(device))
    }
}

/// Starts CubeCL's runtime on the GPU. Call it after [`check_driver`].
pub(super) fn start() -> Result<CudaDevice> {
    check_context().map_err(failed)?;
    let start = || cubecl::Device::cuda(0).ok().map(|device| CubeDevice::new(CUDA, &device));
    std::panic::catch_unwind(start)
        .ok()
        .flatten()
        .ok_or_else(|| torch_error!(Runtime, "CubeCL cannot use the NVIDIA GPU of this machine"))
}

pub(super) fn name() -> Result<String> {
    result::device::get(0).and_then(result::device::get_name).map_err(failed)
}
