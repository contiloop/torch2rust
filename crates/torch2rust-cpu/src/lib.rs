// SPDX-License-Identifier: BSD-3-Clause
//! CPU backend: hand-written kernels, matrix multiplication and thread pool. [`register`] makes the
//! operators of `torch2rust-aten` work on the CPU.

pub mod engine;
pub mod gemm;
pub mod linalg;
pub mod native;

pub use native::registration::register;
