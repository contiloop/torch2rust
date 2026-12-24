// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code, unused_imports)]

#[path = "../../../torch2rust-aten/tests/common/mod.rs"]
mod common;

pub use common::within;

use std::time::Duration;
use torch2rust_aten::Tensor;
use torch2rust_c10::SharedGenerator;
use torch2rust_parity::tensors::assert_close;
pub use torch2rust_parity::tensors::{assert_fails, tensor};
use torch2rust_parity::{Case, Suite, TensorData, Tolerance};

/// Far longer than any test takes. Whoever is not done then waits forever.
pub const LIMIT: Duration = Duration::from_secs(60);

/// The results of PyTorch for `tests/parity/suites/<name>.py`.
pub fn suite(name: &str) -> Suite {
    torch2rust_cpu::register();
    Suite::load(name)
}

/// The cases for an operator. There is at least one.
pub fn cases<'s>(suite: &'s Suite, op: &str) -> Vec<&'s Case> {
    let cases: Vec<&Case> = suite.cases.iter().filter(|case| case.op == op).collect();
    assert!(!cases.is_empty(), "the suite has no case for {op}");
    cases
}

pub fn case<'s>(suite: &'s Suite, name: &str) -> &'s Case {
    let case = suite.cases.iter().find(|case| case.name == name);
    case.unwrap_or_else(|| panic!("the suite has no case {name}"))
}

/// The elements of a result with the type `int64`.
pub fn int64(data: &TensorData) -> Vec<i64> {
    assert_eq!(data.dtype, "int64");
    data.bytes.as_chunks::<8>().0.iter().map(|bytes| i64::from_le_bytes(*bytes)).collect()
}

pub fn count(case: &Case, key: &str) -> usize {
    case.args[key].as_u64().unwrap_or_else(|| panic!("{}: no number {key}", case.name)) as usize
}

pub fn flag(case: &Case, key: &str) -> bool {
    case.args[key].as_bool().unwrap_or_else(|| panic!("{}: no flag {key}", case.name))
}

pub fn state(generator: &SharedGenerator) -> Vec<u8> {
    Tensor::from_impl(generator.lock().get_state().unwrap()).to_vec()
}

/// Type, shape and every element have to be the same.
pub fn assert_same(name: &str, actual: &Tensor, expected: &TensorData) {
    assert_close(name, actual, expected, Tolerance::EXACT);
}
