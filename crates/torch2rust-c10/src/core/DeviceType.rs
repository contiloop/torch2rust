// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/DeviceType.h (missing: register_privateuse1_backend, get_privateuse1_backend, is_privateuse1_backend_registered)
//   partial c10/core/DeviceType.cpp (missing: register_privateuse1_backend, get_privateuse1_backend, is_privateuse1_backend_registered)
//   ported  torch/headeronly/core/DeviceType.h

//! The kinds of devices.

use std::fmt;

macro_rules! device_types {
    ($($name:ident, $upper:literal, $lower:literal;)*) => {
        /// The kind of a device. The numbers are those of the original.
        #[allow(clippy::upper_case_acronyms)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(i8)]
        #[non_exhaustive]
        pub enum DeviceType {
            $($name,)*
        }

        impl DeviceType {
            pub const ALL: [DeviceType; COMPILE_TIME_MAX_DEVICE_TYPES] = [$(DeviceType::$name),*];
        }

        /// The number of kinds, for tables with one entry per kind.
        pub const COMPILE_TIME_MAX_DEVICE_TYPES: usize = [$($lower),*].len();

        /// The name of a kind of device, such as `cuda` or `CUDA`.
        pub const fn device_type_name(device_type: DeviceType, lower_case: bool) -> &'static str {
            match device_type {
                $(DeviceType::$name => if lower_case { $lower } else { $upper },)*
            }
        }
    };
}

device_types! {
    CPU, "CPU", "cpu";
    CUDA, "CUDA", "cuda";
    MKLDNN, "MKLDNN", "mkldnn";
    OPENGL, "OPENGL", "opengl";
    OPENCL, "OPENCL", "opencl";
    IDEEP, "IDEEP", "ideep";
    HIP, "HIP", "hip";
    FPGA, "FPGA", "fpga";
    MAIA, "MAIA", "maia";
    XLA, "XLA", "xla";
    Vulkan, "VULKAN", "vulkan";
    Metal, "METAL", "metal";
    XPU, "XPU", "xpu";
    MPS, "MPS", "mps";
    Meta, "META", "meta";
    HPU, "HPU", "hpu";
    VE, "VE", "ve";
    Lazy, "LAZY", "lazy";
    IPU, "IPU", "ipu";
    MTIA, "MTIA", "mtia";
    PrivateUse1, "PRIVATEUSEONE", "privateuseone";
}

impl fmt::Display for DeviceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(device_type_name(*self, true))
    }
}
