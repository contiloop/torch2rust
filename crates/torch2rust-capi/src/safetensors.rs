// SPDX-License-Identifier: BSD-3-Clause

//! # Files
//!
//! The format safetensors holds tensors with names. PyTorch reads and writes it with the package
//! safetensors.torch. A model is saved with t2r_module_state_dict() and t2r_safetensors_save_file(), and
//! loaded with t2r_safetensors_load_file() and t2r_module_load_state_dict().

use crate::error::{returning, t2r_status};
use crate::get;
use crate::module::{dict, named_tensors};
use crate::tensor::t2r_tensor;
use crate::types::t2r_device;
use std::ffi::c_char;
use torch2rust::safetensors::{LoadFileOpts, try_load_file_opts, try_save_file};

/// Saves tensors under their names. An existing file is replaced only when the new one is complete.
///
/// The format has no views: a tensor that is not contiguous is an error, and so are two that share elements.
/// t2r_contiguous() and t2r_clone() make copies.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_safetensors_save_file(
    names: *const *const c_char,
    tensors: *const *mut t2r_tensor,
    len: usize,
    path: *const c_char,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || try_save_file(&dict(names, tensors, len)?, get::path(path, "path")?))
    }
}

/// Loads all tensors of a file with their names, to a device or, for NULL, to the CPU. The file can come from
/// anybody: one that is damaged is an error.
///
/// Free `names` with t2r_string_list_free() and `result` with t2r_tensor_list_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_safetensors_load_file(
    path: *const c_char,
    device: *const t2r_device,
    names: *mut *mut *const c_char,
    result: *mut *mut *mut t2r_tensor,
    result_len: *mut usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((names, result, result_len), || {
            let device = get::optional_device(device, "device")?;
            let opts = device.map_or(LoadFileOpts::default(), |device| LoadFileOpts { device });
            named_tensors(try_load_file_opts(get::path(path, "path")?, opts)?)
        })
    }
}
