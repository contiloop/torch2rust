// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/WrapDimUtils.h (missing: legacy_cat_wrap_dim for symbolic sizes)
//   merged  aten/src/ATen/WrapDimUtilsMulti.h

//! Negative dimensions in lists, and lists as sets.

use crate::Tensor;
use torch2rust_c10::{Result, maybe_wrap_dim, torch_check};

/// A set of dimensions. No tensor may have more than 64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DimMask(u64);

impl DimMask {
    pub const ALL: DimMask = DimMask(u64::MAX);
    const CAPACITY: i64 = 64;

    pub const fn has(self, dim: usize) -> bool {
        dim < 64 && self.0 >> dim & 1 == 1
    }
}

/// Makes every dimension positive. A tensor without dimensions counts as one with a single one.
pub fn maybe_wrap_dims(dims: &mut [i64], rank: i64) -> Result<()> {
    for dim in dims {
        *dim = maybe_wrap_dim(*dim, rank, true)?;
    }
    Ok(())
}

/// The set of the dimensions in the list, each of which may appear only once.
pub fn dim_list_to_bitset(dims: &[i64], rank: i64) -> Result<DimMask> {
    torch_check!(
        rank <= DimMask::CAPACITY,
        "only tensors with up to {} dims are supported",
        DimMask::CAPACITY
    );
    let mut mask = 0u64;
    for dim in dims {
        let dim = maybe_wrap_dim(*dim, rank, true)?;
        torch_check!(mask >> dim & 1 == 0, "dim {dim} appears multiple times in the list of dims");
        mask |= 1 << dim;
    }
    Ok(DimMask(mask))
}

/// `legacy_cat_wrap_dim`: the dimension for `cat`, which skips tensors of the shape `[0]`.
pub fn legacy_cat_wrap_dim(dim: i64, tensors: &[Tensor]) -> Result<i64> {
    for tensor in tensors {
        if *tensor.sizes() != [0] {
            return maybe_wrap_dim(dim, tensor.dim(), true);
        }
    }
    Ok(dim)
}
