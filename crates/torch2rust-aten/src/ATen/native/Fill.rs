// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Fill.h
//   partial aten/src/ATen/native/Fill.cpp (missing: fill_diagonal_)

//! Sets every element to one number.

use crate::scalar_ops::scalar_fill;
use crate::{Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{Result, Scalar, torch_check};

/// `fill_.Scalar` with the kernel of a backend. Elements that share their place are allowed.
pub fn fill__scalar(
    self_: &Tensor,
    value: Scalar,
    kernel: impl FnOnce(&mut TensorIterator, Scalar) -> Result<()>,
) -> Result<Tensor> {
    if self_.is_cpu() && self_.numel() == 1 {
        scalar_fill(self_, value)?;
        return Ok(self_.shallow_clone());
    }
    let mut iter = TensorIteratorConfig::nullary_op(self_).check_mem_overlap(false).build()?;
    if iter.numel() > 0 {
        iter.run(|iter| kernel(iter, value))?;
    }
    Ok(self_.shallow_clone())
}

/// `fill_.Tensor` for every backend.
pub fn fill_(self_: &Tensor, value: &Tensor) -> Result<Tensor> {
    torch_check!(
        value.dim() == 0,
        "fill_ only supports 0-dimension value tensor but got tensor with {} dimensions.",
        value.dim()
    );
    if self_.device() != value.device() {
        return ops::fill__scalar::call(self_, ops::item::call(value)?);
    }
    if self_.is_alias_of(value) {
        // The number would change while it is copied.
        return ops::copy_::call(self_, &ops::clone::call(value, None)?, false);
    }
    ops::copy_::call(self_, value, false)
}

/// `zero_` for a backend without a kernel of its own.
pub fn zero_(self_: &Tensor) -> Result<Tensor> {
    ops::fill__scalar::call(self_, Scalar::Long(0))
}

fn empty_like(self_: &Tensor) -> Result<Tensor> {
    ops::empty_like::call(self_, None, None, None, None, None)
}

pub fn fill_scalar(self_: &Tensor, value: Scalar) -> Result<Tensor> {
    ops::fill__scalar::call(&empty_like(self_)?, value)
}

pub fn fill(self_: &Tensor, value: &Tensor) -> Result<Tensor> {
    ops::fill_::call(&empty_like(self_)?, value)
}
