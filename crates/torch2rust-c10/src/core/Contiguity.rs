// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/Contiguity.h (missing: variants for symbolic sizes)

//! Whether sizes and strides describe memory without gaps or overlap. The channels-last variants
//! are in `MemoryFormat.rs`, next to the order of dimensions that they share.

use smallvec::SmallVec;

pub fn compute_contiguous(sizes: &[i64], strides: &[i64], numel: i64) -> bool {
    if numel == 0 {
        return true;
    }
    let mut expected = 1i64;
    for (&size, &stride) in sizes.iter().zip(strides).rev() {
        if size == 1 {
            continue;
        }
        if stride != expected {
            return false;
        }
        expected = expected.wrapping_mul(size);
    }
    true
}

/// Whether some order of the dimensions makes the tensor contiguous.
pub fn compute_non_overlapping_and_dense(sizes: &[i64], strides: &[i64]) -> bool {
    if let ([size], [stride]) = (sizes, strides) {
        return *size < 2 || *stride == 1;
    }
    let mut dims: SmallVec<[(i64, i64); 8]> =
        strides.iter().zip(sizes).filter(|(_, size)| **size >= 2).map(|(a, b)| (*a, *b)).collect();
    dims.sort_unstable();
    let mut expected = 1i64;
    dims.iter().all(|&(stride, size)| {
        let matches = stride == expected;
        expected = expected.wrapping_mul(size);
        matches
    })
}
