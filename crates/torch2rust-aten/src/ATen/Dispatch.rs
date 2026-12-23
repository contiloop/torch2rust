// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/Dispatch.h (missing: complex and quantized and small types, selective build)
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
//! kernel, as in the original. `float16` and `bfloat16` can be stored, but not computed with.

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
        $crate::at_dispatch!($dtype, $kernel, [Float: f32, Double: f64], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_integral_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch!($dtype, $kernel, [Byte: u8, Int: i32, Long: i64], $T => $body)
    };
}

#[macro_export]
macro_rules! at_dispatch_all_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch!(
            $dtype, $kernel, [Byte: u8, Int: i32, Long: i64, Float: f32, Double: f64], $T => $body
        )
    };
}

/// Every type that torch2rust computes with.
#[macro_export]
macro_rules! at_dispatch_all_types_and_bool {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch!(
            $dtype,
            $kernel,
            [Byte: u8, Int: i32, Long: i64, Float: f32, Double: f64, Bool: bool],
            $T => $body
        )
    };
}

/// Every type that a tensor can have, for kernels that only move or convert elements.
#[macro_export]
macro_rules! at_dispatch_stored_types {
    ($dtype:expr, $kernel:expr, $T:ident => $body:expr) => {
        $crate::at_dispatch!(
            $dtype,
            $kernel,
            [
                Byte: u8,
                Int: i32,
                Long: i64,
                Float: f32,
                Double: f64,
                Bool: bool,
                Half: ::torch2rust_c10::f16,
                BFloat16: ::torch2rust_c10::bf16,
            ],
            $T => $body
        )
    };
}
