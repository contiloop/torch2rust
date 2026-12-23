// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/util/strides.h

//! Strides of a tensor without gaps.

use crate::{DimVector, Result, torch_error};

/// The strides of a contiguous tensor with these sizes, or an error when a stride does not fit 64
/// bits. A size of zero counts as one, so that no stride is zero.
pub fn contiguous_strides(sizes: &[i64]) -> Result<DimVector> {
    let mut strides = DimVector::from_elem(1, sizes.len());
    for i in (1..sizes.len()).rev() {
        strides[i - 1] = strides[i]
            .checked_mul(sizes[i].max(1))
            .ok_or_else(|| torch_error!(Runtime, "Stride calculation overflowed"))?;
    }
    Ok(strides)
}
