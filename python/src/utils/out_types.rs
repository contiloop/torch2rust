// SPDX-License-Identifier: BSD-3-Clause

//! What the generated functions need besides the arguments.

use crate::missing::NotInTorch2rust;
use pyo3::PyErr;
use torch2rust::{Result, Tensor};

/// The error of an overload whose dimensions have names.
#[cold]
pub fn named_dimensions(operator: &str) -> PyErr {
    NotInTorch2rust::error(&format!("named dimensions, which {operator} takes,"))
}

/// The argument `requires_grad` of a function that makes a tensor.
#[inline]
pub fn with_requires_grad(tensor: Tensor, requires_grad: bool) -> Result<Tensor> {
    if requires_grad {
        tensor.as_impl().set_requires_grad(true)?;
    }
    Ok(tensor)
}
