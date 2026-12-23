// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/VariableMethodStubs.cpp (missing: operators outside selection.rs)

//! Operators that only the autograd crate can carry out.

use crate::Tensor;
use crate::core::variable_hooks_interface::get_variable_hooks;
use torch2rust_c10::Result;

pub fn requires_grad_(self_: &Tensor, requires_grad: bool) -> Result<Tensor> {
    get_variable_hooks()?.requires_grad_(self_, requires_grad)?;
    Ok(self_.shallow_clone())
}
