// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/BinaryOps.mm

//! Arithmetic with two tensors.

use super::elem::Elem;
use super::loops::{Operation, T, V, elementwise};
use cubecl::ir::Scope;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::TensorIterator;
use torch2rust_c10::{Result, Scalar};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Binary {
    Add,
    /// `a + alpha * b`
    AddScaled,
}

#[cube]
fn add(a: T, b: T) -> T {
    a + b
}

#[cube]
fn add_scaled(a: T, b: T, alpha: T) -> T {
    a + b * alpha
}

impl Operation for Binary {
    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        smallvec![match self {
            Binary::Add => add::expand(scope, x[0], x[1]),
            Binary::AddScaled => add_scaled::expand(scope, x[0], x[1], x[2]),
        }]
    }
}

pub(crate) fn add_kernel(iter: &TensorIterator, alpha: Scalar) -> Result<()> {
    let compute = Elem::computed(iter.common_dtype(), "add")?;
    if alpha.equal(1.0) {
        elementwise(iter, compute, Binary::Add, &[])
    } else {
        elementwise(iter, compute, Binary::AddScaled, &[alpha])
    }
}
