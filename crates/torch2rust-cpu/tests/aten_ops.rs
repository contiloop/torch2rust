// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of `torch2rust-aten` with PyTorch, with the kernels of this crate.

#[path = "../../torch2rust-aten/tests/ops.rs"]
mod ops;

fn register_backend() {
    torch2rust_cpu::register();
}

/// A type that the original does not compute with is an error here, too.
const HAS_ALL_TYPES: bool = false;
