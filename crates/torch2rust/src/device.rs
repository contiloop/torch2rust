// SPDX-License-Identifier: BSD-3-Clause

//! `torch.device`.

use torch2rust_c10::{Device, Result};

/// The device with a name such as `cpu`, `mps` or `cuda:0` (`torch.device`).
///
/// Whether the device exists shows only when it is used, as in Python.
///
/// ```
/// use torch2rust as torch;
///
/// let name = if torch::backends::mps::is_available() { "mps" } else { "cpu" };
/// let x = torch::ones([2, 2]).to(torch::device(name));
/// assert_eq!(x.sum().item().to_double(), 4.0);
/// ```
#[track_caller]
pub fn device(name: impl AsRef<str>) -> Device {
    try_device(name).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`device()`], but returns the error: `Runtime` for a name that stands for no kind of device.
pub fn try_device(name: impl AsRef<str>) -> Result<Device> {
    name.as_ref().parse()
}
