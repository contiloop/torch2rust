// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/Dispatch.h (missing: quantized and sub-byte types, selective build)
//   merged  aten/src/ATen/Dispatch.cpp
//   replaced aten/src/ATen/Dispatch_v2.h

//! Runs code for the element type that a tensor has.
//!
//! ```ignore
//! at_dispatch_all_types_and_bool!(iter.common_dtype(), "add_cpu", T => add_loop::<T>(iter))
//! ```
//!
//! `T` is a type name in the last argument, which returns a `Result`. For a type that is not among
//! those in the name of the macro, the result is a `NotImplemented` error with the name of the
//! kernel, as in the original.
//!
//! `all_types` covers byte, signed integers, float and double. Append a list of extra
//! types as in `at_dispatch_all_types!(dtype, "op", [Half: f16, BFloat16: bf16], T => ...)`.
//! `ordinary_types` adds both reduced floats and bool. Only `stored_types` includes
//! the three wide unsigned types. Use it for copy, fill, sort and equality.

use torch2rust_c10::{Error, ScalarType, torch_error};

/// The error for a type that a kernel does not have.
#[cold]
pub fn dtype_not_implemented(kernel: &str, dtype: ScalarType) -> Error {
    torch_error!(NotImplemented, "\"{kernel}\" not implemented for '{dtype}'")
}

/// The general form: the types that are possible are listed.
#[macro_export]
macro_rules! at_dispatch {
    ($dtype:expr, $kernel:expr, [$($name:ident: $rust:ty),* $(,)?], $T:ident => $body:expr) => {
        match $dtype {
            $(::torch2rust_c10::ScalarType::$name => {
                #[allow(dead_code)]
                type $T = $rust;
                $body
            })*
            other => ::std::result::Result::Err($crate::dispatch_macros::dtype_not_implemented($kernel, other)),
        }
    };
}

#[macro_export]
macro_rules! at_dispatch_floating_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_floating_types!($dtype, $kernel, [], $T => $body)
    };
    ($dtype:expr, $kernel:expr, [$($name:ident: $rust:ty),* $(,)?], $T:ident => $body:expr) => {
        $crate::at_dispatch!($dtype, $kernel, [Float: f32, Double: f64, $($name: $rust),*], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_integral_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_integral_types!($dtype, $kernel, [], $T => $body)
    };
    ($dtype:expr, $kernel:expr, [$($name:ident: $rust:ty),* $(,)?], $T:ident => $body:expr) => {
        $crate::at_dispatch!($dtype, $kernel, [Byte: u8, Char: i8, Short: i16, Int: i32, Long: i64, $($name: $rust),*], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_all_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_all_types!($dtype, $kernel, [], $T => $body)
    };
    ($dtype:expr, $kernel:expr, [$($name:ident: $rust:ty),* $(,)?], $T:ident => $body:expr) => {
        $crate::at_dispatch!($dtype, $kernel, [Byte: u8, Char: i8, Short: i16, Int: i32, Long: i64, Float: f32, Double: f64, $($name: $rust),*], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_all_types_and_bool {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_all_types!($dtype, $kernel, [Bool: bool], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_real_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_floating_types!($dtype, $kernel, [Half: ::torch2rust_c10::f16, BFloat16: ::torch2rust_c10::bf16], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_ordinary_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_all_types!($dtype, $kernel, [Bool: bool, Half: ::torch2rust_c10::f16, BFloat16: ::torch2rust_c10::bf16], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_stored_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_all_types!($dtype, $kernel, [Bool: bool, Half: ::torch2rust_c10::f16, BFloat16: ::torch2rust_c10::bf16, UInt16: u16, UInt32: u32, UInt64: u64], $T => $body)
    };
}

/// Storage kernels that also handle complex numbers, including complex half.
#[macro_export]
macro_rules! at_dispatch_stored_and_complex {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_all_types!($dtype, $kernel, [
            Bool: bool, Half: ::torch2rust_c10::f16, BFloat16: ::torch2rust_c10::bf16,
            UInt16: u16, UInt32: u32, UInt64: u64,
            ComplexHalf: ::torch2rust_c10::Complex<::torch2rust_c10::f16>,
            ComplexFloat: ::torch2rust_c10::Complex<f32>,
            ComplexDouble: ::torch2rust_c10::Complex<f64>
        ], $T => $body)
    };
}

/// The arithmetic type for a real kernel that widens its own loads and narrows its stores.
/// Never use this type to dereference the original storage.
#[macro_export]
macro_rules! at_dispatch_opmath {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {{
        let dtype = $dtype;
        let math = match dtype {
            ::torch2rust_c10::ScalarType::Half | ::torch2rust_c10::ScalarType::BFloat16 =>
                ::torch2rust_c10::ScalarType::Float,
            other => other,
        };
        $crate::at_dispatch_floating_types!(math, $kernel, $T => $body)
    }};
}

#[macro_export]
macro_rules! at_dispatch_complex_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch!($dtype, $kernel, [
            ComplexFloat: ::torch2rust_c10::Complex<f32>,
            ComplexDouble: ::torch2rust_c10::Complex<f64>
        ], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_ordinary_and_complex {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch_all_types!($dtype, $kernel, [
            Bool: bool, Half: ::torch2rust_c10::f16, BFloat16: ::torch2rust_c10::bf16,
            ComplexHalf: ::torch2rust_c10::Complex<::torch2rust_c10::f16>,
            ComplexFloat: ::torch2rust_c10::Complex<f32>,
            ComplexDouble: ::torch2rust_c10::Complex<f64>
        ], $T => $body)
    };
}
