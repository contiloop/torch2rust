// SPDX-License-Identifier: BSD-3-Clause

//! Tensors from the data of a suite and back.

use crate::{Case, TensorData, Tolerance};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{ErrorKind, MemoryFormat, Result, ScalarType};

/// A tensor on the CPU with the elements that PyTorch computed.
pub fn tensor(data: &TensorData) -> Tensor {
    let dtype = ScalarType::from_name(&data.dtype).expect("the type has the name of PyTorch");
    let shape: Vec<i64> = data.shape.iter().map(|size| *size as i64).collect();
    let bytes = Tensor::from_slice(&data.bytes, [data.bytes.len() as i64]);
    let make = || {
        let flat = ops::view_dtype::call(&bytes, dtype)?;
        // The copy is no view, so that a test can do with it what it wants.
        ops::clone::call(&ops::view::call(&flat, &shape)?, None)
    };
    make().expect("the suite describes its tensors correctly")
}

/// The elements in row-major order, wherever the tensor is.
pub fn data(tensor: &Tensor) -> TensorData {
    let read = || -> Result<Vec<u8>> {
        let tensor = ops::detach::call(tensor)?.try_cpu()?;
        if tensor.numel() == 0 {
            return Ok(Vec::new());
        }
        let copy = ops::clone::call(&tensor, Some(MemoryFormat::Contiguous))?;
        let flat = ops::view::call(&copy, &[-1])?;
        ops::view_dtype::call(&flat, ScalarType::Byte)?.try_to_vec()
    };
    TensorData {
        dtype: tensor.dtype().name().to_owned(),
        shape: tensor.sizes().iter().map(|size| *size as usize).collect(),
        bytes: read().unwrap_or_else(|error| panic!("cannot read a result: {error}")),
    }
}

/// Compares type, shape and elements with the reference.
#[track_caller]
pub fn assert_close(name: &str, actual: &Tensor, expected: &TensorData, tolerance: Tolerance) {
    data(actual).check(expected, tolerance).unwrap_or_else(|why| panic!("{name}: {why}"));
}

/// The call failed with the kind of error that has the name in Python.
#[track_caller]
pub fn assert_error<T>(name: &str, result: Result<T>, python_name: &str) {
    let Err(error) = result else { panic!("{name}: no {python_name}") };
    // `Internal` has the name of a Python exception too, but stands for a panic.
    assert_ne!(error.kind(), ErrorKind::Internal, "{name}: {error}");
    assert_eq!(error.kind().python_name(), python_name, "{name}: {error}");
}

/// Like [`assert_error`], with the exception that the case expects.
#[track_caller]
pub fn assert_fails<T>(case: &Case, result: Result<T>) {
    let expected = case.error.as_deref().expect("the case fails in PyTorch");
    assert_error(&case.name, result, expected);
}
