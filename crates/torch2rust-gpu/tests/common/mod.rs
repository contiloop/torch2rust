// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code)]

use torch2rust_c10::{Device, DeviceType};
use torch2rust_gpu::{cuda, mps};

pub const MPS: Device = Device::new(DeviceType::MPS, 0);

/// Registers the GPU and the plain CPU backend. Returns false on a machine without that of a Mac, after
/// saying that the test is skipped.
pub fn has_gpu() -> bool {
    register();
    let is_available = mps::is_available();
    if !is_available {
        println!("skipped, because this machine has no GPU for torch2rust");
    }
    is_available
}

/// Like [`has_gpu`], but `cuda` will do as well if somebody has switched it on and there is one.
pub fn gpu() -> Option<Device> {
    register();
    if cuda::is_available() { Some(cuda::CUDA) } else { has_gpu().then_some(MPS) }
}

fn register() {
    torch2rust_parity::reference::register();
    torch2rust_gpu::register();
}
