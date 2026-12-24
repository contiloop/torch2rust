// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of random numbers in `torch2rust-aten`, with the kernels of this crate.

#[path = "../../torch2rust-aten/tests/random.rs"]
mod random;

fn register_backend() {
    torch2rust_cpu::register();
}
