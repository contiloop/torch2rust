// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code, unused_imports)]

#[path = "../../../torch2rust-aten/tests/common/mod.rs"]
mod common;

pub use common::within;

use std::time::Duration;
use torch2rust_aten::Tensor;
use torch2rust_c10::{ErrorKind, Result, ScalarType, SharedGenerator};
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

/// A tensor with the elements of a result or an input of PyTorch.
pub fn tensor(data: &TensorData) -> Tensor {
    let shape: Vec<i64> = data.shape.iter().map(|size| *size as i64).collect();
    match data.dtype.as_str() {
        "int64" => Tensor::from_vec(int64(data), shape),
        "uint8" => Tensor::from_slice(&data.bytes, shape),
        "float32" => {
            let chunks = data.bytes.as_chunks::<4>().0;
            Tensor::from_vec(chunks.iter().map(|b| f32::from_le_bytes(*b)).collect(), shape)
        }
        other => panic!("no input has the type {other}"),
    }
}

fn data(tensor: &Tensor) -> TensorData {
    let tensor = tensor.contiguous();
    let bytes = match tensor.dtype() {
        ScalarType::Byte => tensor.to_vec::<u8>(),
        ScalarType::Bool => tensor.to_vec::<bool>().into_iter().map(u8::from).collect(),
        ScalarType::Long => tensor.to_vec::<i64>().into_iter().flat_map(i64::to_le_bytes).collect(),
        ScalarType::Float => {
            tensor.to_vec::<f32>().into_iter().flat_map(f32::to_le_bytes).collect()
        }
        ScalarType::Double => {
            tensor.to_vec::<f64>().into_iter().flat_map(f64::to_le_bytes).collect()
        }
        other => panic!("no result has the type {other}"),
    };
    let shape = tensor.sizes().iter().map(|size| *size as usize).collect();
    TensorData { dtype: tensor.dtype().name().to_owned(), shape, bytes }
}

/// Type, shape and every element have to be the same.
pub fn assert_same(name: &str, actual: &Tensor, expected: &TensorData) {
    data(actual).check(expected, Tolerance::EXACT).unwrap_or_else(|why| panic!("{name}: {why}"));
}

/// The error has the kind that PyTorch raised.
pub fn assert_fails<T>(case: &Case, result: Result<T>) {
    let Err(error) = result else { panic!("{}: no error", case.name) };
    // `Internal` has the name of a Python exception too, but stands for a panic.
    assert_ne!(error.kind(), ErrorKind::Internal, "{}", case.name);
    assert_eq!(Some(error.kind().python_name()), case.error.as_deref(), "{}: {error}", case.name);
}
