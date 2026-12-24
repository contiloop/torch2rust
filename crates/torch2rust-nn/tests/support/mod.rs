// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code)]

use parking_lot::{Mutex, MutexGuard};
use serde_json::Value;
use torch2rust_c10::{Device, DeviceType};
use torch2rust_parity::Tolerance;

pub const CPU: Device = Device::new(DeviceType::CPU, -1);
pub const MPS: Device = Device::new(DeviceType::MPS, 0);

pub fn register() {
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    torch2rust_gpu::register();
}

/// Tests that use the default generators, or the GPU, which reports an error of a command to whoever
/// waits next, take turns.
pub fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    register();
    TURN.lock()
}

/// The CPU, and the GPU if this machine has one.
pub fn devices() -> Vec<Device> {
    register();
    if torch2rust_gpu::mps::is_available() {
        return vec![CPU, MPS];
    }
    println!("skipped on the GPU, because this machine has none for torch2rust");
    vec![CPU]
}

pub fn tolerance(device: Device, dtype: &str) -> Tolerance {
    if device.is_cpu() { Tolerance::cpu(dtype) } else { Tolerance::gpu(dtype) }
}

pub fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value[key].as_str().unwrap_or_else(|| panic!("no text {key} in {value}"))
}

pub fn texts(value: &Value) -> Vec<&str> {
    value.as_array().unwrap().iter().map(|text| text.as_str().unwrap()).collect()
}
