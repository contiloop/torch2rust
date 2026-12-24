// SPDX-License-Identifier: BSD-3-Clause

//! What the generated functions need besides the arguments.

use crate::missing::NotInTorch2rust;
use pyo3::PyErr;
use torch2rust::{Result, Tensor};
use torch2rust_c10::VariableVersion;
use torch2rust_c10::dispatch_key_set::AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW;
use torch2rust_c10::local_dispatch_key_set::ExcludeDispatchKeyGuard;

/// The error of an overload whose dimensions have names.
#[cold]
pub fn named_dimensions(operator: &str) -> PyErr {
    NotInTorch2rust::error(&format!("named dimensions, which {operator} takes,"))
}

/// Calls a function that makes a tensor. Its result has no history, whatever its arguments have.
#[inline]
pub fn below_autograd<R>(call: impl FnOnce() -> R) -> R {
    let _keys = ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW);
    call()
}

/// The argument `requires_grad` of a function that makes a tensor. Filling the new tensor was no change
/// in place for the program.
#[inline]
pub fn with_requires_grad(tensor: Tensor, requires_grad: bool) -> Result<Tensor> {
    if tensor.try_version().is_ok_and(|version| version != 0) {
        tensor.as_impl().set_version_counter(VariableVersion::new(0))?;
    }
    if requires_grad {
        tensor.as_impl().set_requires_grad(true)?;
    }
    Ok(tensor)
}
