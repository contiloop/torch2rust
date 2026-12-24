// SPDX-License-Identifier: BSD-3-Clause

//! # Devices and threads
//!
//! T2R_DEVICE_MPS is the GPU of a Mac with an Apple processor and macOS 15 or later. T2R_DEVICE_CUDA, for GPUs
//! of NVIDIA, is an experiment that nobody has run on such a GPU yet, so results can be wrong. A program has
//! to switch it on. An operator that a device does not have is an error; it is never computed on the CPU
//! instead.

use crate::error::{returning, t2r_status};
use crate::get;
use crate::types::{t2r_bool, t2r_device};
use std::ffi::c_char;
use torch2rust::{cuda, mps};

/// The device with a name such as "cpu", "mps" or "cuda:0". Whether it exists shows only when it is used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_device_from_name(
    name: *const c_char,
    result: *mut t2r_device,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || torch2rust::try_device(get::text(name, "name")?)) }
}

/// Whether this Mac has a GPU that torch2rust can use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_mps_is_available(result: *mut t2r_bool) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(mps::is_available())) }
}

/// Whether there is a GPU of NVIDIA and the experiment is switched on. It is false before that.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_cuda_is_available(result: *mut t2r_bool) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(cuda::is_available())) }
}

/// Switches the experiment with GPUs of NVIDIA on, for the whole program. The environment variable
/// TORCH2RUST_EXPERIMENTAL_CUDA=1 does the same. Before that, using T2R_DEVICE_CUDA is a
/// T2R_ERROR_ASSERTION.
///
/// This succeeds without a GPU as well. It is a T2R_ERROR_ASSERTION if the library was compiled without the
/// experiment, as that for the Mac is. The device needs the CUDA Toolkit and has no T2R_FLOAT64.
#[unsafe(no_mangle)]
pub extern "C" fn t2r_cuda_enable_experimental() -> t2r_status {
    // SAFETY: there is no result.
    unsafe { returning((), cuda::try_enable_experimental) }
}

/// The number of threads that compute an operator on the CPU. The default is one for each fast core.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_get_num_threads(result: *mut i64) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(torch2rust::get_num_threads() as i64)) }
}

/// Changes that number for the whole program. It is at least 1.
#[unsafe(no_mangle)]
pub extern "C" fn t2r_set_num_threads(num_threads: i64) -> t2r_status {
    // SAFETY: there is no result.
    unsafe {
        returning((), || {
            // 0 is refused with the message of PyTorch, and so is what is less.
            torch2rust::try_set_num_threads(usize::try_from(num_threads).unwrap_or(0))
        })
    }
}
