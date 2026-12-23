// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/TensorGeometry.h (missing: symbolic sizes, zero_geometry_like, transpose, mutable_sizes, recompute)
//   ported  aten/src/ATen/TensorGeometry.cpp

//! The shape of a tensor without its memory.

use crate::Tensor;
use torch2rust_c10::DimVector;

/// The sizes, strides and offset that a tensor had when this was made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorGeometry {
    pub sizes: DimVector,
    pub strides: DimVector,
    pub storage_offset: i64,
}

impl TensorGeometry {
    pub fn new(tensor: &Tensor) -> TensorGeometry {
        tensor.as_impl().with_meta(|meta| TensorGeometry {
            sizes: DimVector::from_slice(meta.sizes()),
            strides: DimVector::from_slice(meta.strides()),
            storage_offset: meta.storage_offset(),
        })
    }

    pub fn sizes(&self) -> &[i64] {
        &self.sizes
    }

    pub fn strides(&self) -> &[i64] {
        &self.strides
    }

    pub fn storage_offset(&self) -> i64 {
        self.storage_offset
    }

    pub fn dim(&self) -> i64 {
        self.sizes.len() as i64
    }

    pub fn numel(&self) -> i64 {
        self.sizes.iter().product()
    }

    /// Whether a tensor with these strides has its elements in row-major order without gaps.
    pub fn is_contiguous(&self) -> bool {
        geometry_is_contiguous(&self.sizes, &self.strides)
    }
}

pub fn geometry_is_contiguous(sizes: &[i64], strides: &[i64]) -> bool {
    let mut expected = 1;
    sizes.contains(&0)
        || sizes.iter().zip(strides).rev().all(|(size, stride)| {
            let fits = *size == 1 || *stride == expected;
            expected *= size;
            fits
        })
}
