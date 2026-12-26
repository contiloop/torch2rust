// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/mps/MPSDevice.h (missing: MacOSVersion after 15.0, is_macos_13_or_newer)
//   partial aten/src/ATen/mps/MPSDevice.mm (missing: MacOSVersion after 15.0, is_macos_13_or_newer)

//! The GPU of a Mac.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSProcessInfo;
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};
use std::sync::OnceLock;

/// The kernels are compiled for version 3.2 of Metal, which came with macOS 15.
const MIN_MACOS: isize = 15;

/// Whether `mps` can be used: on macOS 15 or later with an Apple processor. False on a machine
/// without a GPU.
pub fn is_available() -> bool {
    static IS_AVAILABLE: OnceLock<bool> = OnceLock::new();
    // Asking the system in a copy of a process that did not ask can end it.
    if torch2rust_c10::fork::is_copy() && IS_AVAILABLE.get().is_none() {
        return false;
    }
    *IS_AVAILABLE.get_or_init(|| {
        let version = NSProcessInfo::processInfo().operatingSystemVersion();
        is_available_on(version.majorVersion, || find_device().is_some())
    })
}

fn is_available_on(macos: isize, has_device: impl FnOnce() -> bool) -> bool {
    macos >= MIN_MACOS && has_device()
}

/// The GPU, if it has what the kernels need: groups of 32 threads that work together, and atomic
/// sums of `f32`.
pub(super) fn find_device() -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    let device = MTLCreateSystemDefaultDevice()?;
    let is_apple = device.supportsFamily(MTLGPUFamily::Apple7);
    (is_apple && device.supportsFamily(MTLGPUFamily::Metal3)).then_some(device)
}

pub(super) fn core_count() -> Option<usize> {
    use objc2_core_foundation::{CFNumber, CFRetained, CFString};
    use objc2_io_kit::{
        IOObjectRelease, IORegistryEntryCreateCFProperty, IOServiceGetMatchingService,
        IOServiceMatching,
    };
    let key = CFString::from_str("gpu-core-count");
    // SAFETY: the class name is a static C string. A mutable CF dictionary is
    // also a CF dictionary. The matching call consumes the retained reference.
    let service = unsafe {
        let matching = IOServiceMatching(c"AGXAccelerator".as_ptr())?;
        IOServiceGetMatchingService(0, Some(CFRetained::cast_unchecked(matching)))
    };
    if service == 0 {
        return None;
    }
    // SAFETY: service is live until the release below and the key outlives the call.
    let property = unsafe { IORegistryEntryCreateCFProperty(service, Some(&key), None, 0) };
    IOObjectRelease(service);
    let count = property?.downcast::<CFNumber>().ok()?.as_i64()?;
    usize::try_from(count).ok().filter(|&n| n > 0)
}

pub(super) fn macos_version() -> (isize, isize) {
    let version = NSProcessInfo::processInfo().operatingSystemVersion();
    (version.majorVersion, version.minorVersion)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_macos_15_and_a_device() {
        assert!(is_available_on(15, || true) && is_available_on(26, || true));
        assert!(!is_available_on(14, || true));
        assert!(!is_available_on(15, || false));
    }
}
