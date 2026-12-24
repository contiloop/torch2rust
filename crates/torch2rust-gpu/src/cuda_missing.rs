// SPDX-License-Identifier: BSD-3-Clause

//! GPUs of NVIDIA (`torch.cuda`), in a build without the feature `cuda`: there are none.
//!
//! The functions are the same as with the feature, so that a program can be compiled either way.

use torch2rust_c10::{Result, torch_check_with};

/// Whether there is a GPU with a driver (`torch.cuda.is_available`). Without the feature `cuda`, there
/// never is.
pub fn is_available() -> bool {
    false
}

/// The number of GPUs (`torch.cuda.device_count`).
pub fn device_count() -> usize {
    0
}

/// Waits until the GPU has finished all commands (`torch.cuda.synchronize`).
#[track_caller]
pub fn synchronize() {
    try_synchronize().unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`synchronize`], but returns the error: `Assertion`, because this build knows no such GPU.
pub fn try_synchronize() -> Result<()> {
    torch_check_with!(Assertion, is_available(), "Torch not compiled with CUDA enabled");
    Ok(())
}

/// Gives memory that no tensor uses back to the system (`torch.cuda.empty_cache`).
pub fn empty_cache() {}

/// The bytes that tensors use now (`torch.cuda.memory_allocated`).
pub fn memory_allocated() -> usize {
    0
}

/// The bytes that were taken from the system (`torch.cuda.memory_reserved`).
pub fn memory_reserved() -> usize {
    0
}
