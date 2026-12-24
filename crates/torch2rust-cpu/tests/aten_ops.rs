// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of `torch2rust-aten` with PyTorch, with the kernels of this crate.

mod common;

use torch2rust_parity::{aten_ops_tests, calls::AtenOps};

aten_ops_tests!(torch2rust_cpu::register, AtenOps { has_all_types: false });

#[test]
fn the_other_tests_pass_on_every_level() {
    common::levels::run_on_every_level();
}
