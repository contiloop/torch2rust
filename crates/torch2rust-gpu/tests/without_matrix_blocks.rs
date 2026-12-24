// SPDX-License-Identifier: BSD-3-Clause

//! The calls of `ops` that multiply matrices, on a GPU that has no operation for blocks of them. The GPUs of
//! NVIDIA are such ones, and the kernels that they get must be right on a Mac at least.
//!
//! These tests have a process of their own, because the switch holds for the whole process.

#[path = "common/calls.rs"]
mod calls;
mod common;

use calls::families;
use torch2rust_c10::Device;

fn gpu_without_blocks() -> Option<Device> {
    torch2rust_gpu::commands::set_matrix_blocks(false);
    common::gpu()
}

families! {
    crate::gpu_without_blocks, gpu_aten_ops,
    matrices einsums attentions convolutions variants computed
}

families! { crate::gpu_without_blocks, gpu_ops, products attentions convolutions }
