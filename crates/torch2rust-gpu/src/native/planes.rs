// SPDX-License-Identifier: BSD-3-Clause

//! Sums and largest numbers over a plane, which is a SIMD group of Apple's GPUs and a warp of NVIDIA's. Both
//! have 32 threads.
//!
//! Use these instead of the functions of CubeCL. The threads of an Apple GPU meet again behind a loop or a
//! condition. Those of NVIDIA, from Volta on, may still run apart there, and CubeCL only combines the numbers
//! of the threads that are together at that moment. So here all of them wait for each other first.
//!
//! Every thread of the plane has to call them.

use cubecl::ir::{DeviceProperties, PciVendor};
use cubecl::prelude::*;

/// Whether the threads of a plane may run apart where the program does not say so.
fn may_run_apart(device: &DeviceProperties) -> bool {
    let physical = device.identity.physical.as_ref();
    physical.is_some_and(|physical| physical.vendor == Some(PciVendor::Nvidia))
}

/// Brings the threads of a plane together.
#[cube]
fn meet() {
    let device = comptime::device_properties().comptime();
    if comptime!(may_run_apart(&device)) {
        sync_plane();
    }
}

#[cube]
pub(super) fn sum_of_plane(value: f32) -> f32 {
    sum_typed::<f32>(value)
}

#[cube]
pub(super) fn sum_typed<F: Float>(value: F) -> F {
    meet();
    plane_sum(value)
}

/// The largest number. It does not promise anything about NaN.
#[cube]
pub(super) fn max_of_plane<E: Numeric>(value: E) -> E {
    meet();
    plane_max(value)
}
