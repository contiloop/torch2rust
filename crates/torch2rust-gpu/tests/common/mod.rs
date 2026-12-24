// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code)]

use torch2rust_c10::{Device, DeviceType};

pub const MPS: Device = Device::new(DeviceType::MPS, 0);

/// Registers the GPU and the plain CPU backend. Returns false on a machine without a GPU, after
/// saying that the test is skipped.
pub fn has_gpu() -> bool {
    torch2rust_parity::reference::register();
    torch2rust_gpu::register();
    let is_available = torch2rust_gpu::mps::is_available();
    if !is_available {
        println!("skipped, because this machine has no GPU for torch2rust");
    }
    is_available
}
