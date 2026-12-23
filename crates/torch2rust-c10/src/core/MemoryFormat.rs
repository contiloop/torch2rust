// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/MemoryFormat.h
//   ported  torch/headeronly/core/MemoryFormat.h

//! The order in which an operator lays out the dimensions of its result.

use crate::{DimVector, Result, torch_error};
use std::fmt;

/// A request to an operator, not a property of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i8)]
pub enum MemoryFormat {
    #[default]
    Contiguous,
    /// Channels last when an input is channels last.
    Preserve,
    ChannelsLast,
    ChannelsLast3d,
}

impl fmt::Display for MemoryFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// The dimensions from the innermost to the outermost, for tensors with a batch dimension.
const ORDER_2D: [usize; 4] = [1, 3, 2, 0];
const ORDER_3D: [usize; 5] = [1, 4, 3, 2, 0];

fn strides_in_order(sizes: &[i64], order: &[usize]) -> Result<DimVector> {
    let mut strides = DimVector::from_elem(1, sizes.len());
    for pair in order.windows(2) {
        strides[pair[1]] = strides[pair[0]]
            .checked_mul(sizes[pair[0]])
            .ok_or_else(|| torch_error!(Runtime, "Stride calculation overflowed"))?;
    }
    Ok(strides)
}

/// Channels-last strides of an image with (4) or without (3) a batch dimension.
pub fn get_channels_last_strides_2d(sizes: &[i64]) -> Result<DimVector> {
    match sizes.len() {
        4 => strides_in_order(sizes, &ORDER_2D),
        3 => strides_in_order(sizes, &[0, 2, 1]),
        other => Err(torch_error!(Runtime, "ChannelsLast2d doesn't support size {other}")),
    }
}

/// Channels-last strides of a volume with (5) or without (4) a batch dimension.
pub fn get_channels_last_strides_3d(sizes: &[i64]) -> Result<DimVector> {
    match sizes.len() {
        5 => strides_in_order(sizes, &ORDER_3D),
        4 => strides_in_order(sizes, &[0, 3, 2, 1]),
        other => Err(torch_error!(Runtime, "ChannelsLast3d doesn't support size {other}")),
    }
}

/// Guesses whether strides come from a channels-last tensor. Ambiguous strides count as
/// contiguous; see Note [Ambiguous is_channels_last_strides_xd] in the original.
fn is_channels_last_strides(sizes: &[i64], strides: &[i64], order: &[usize]) -> bool {
    let mut min = 0;
    // A channel dimension of size one that was expanded says nothing about the format.
    if strides[1] == 0 {
        return false;
    }
    for &d in order {
        if sizes[d] == 0 || strides[d] < min {
            return false;
        }
        // An N111 tensor has the same strides in both formats, and so has an N11W tensor that was
        // sliced along W.
        if d == 0 && min == strides[1] {
            return false;
        }
        // Tells the strides of N1H1 in both formats apart, and rejects a transposed 1C1W.
        min = strides[d].wrapping_mul(sizes[d].max(1));
    }
    true
}

pub fn is_channels_last_strides_2d(sizes: &[i64], strides: &[i64]) -> bool {
    sizes.len() == 4 && is_channels_last_strides(sizes, strides, &ORDER_2D)
}

pub fn is_channels_last_strides_3d(sizes: &[i64], strides: &[i64]) -> bool {
    sizes.len() == 5 && is_channels_last_strides(sizes, strides, &ORDER_3D)
}

fn is_contiguous_in_order(sizes: &[i64], strides: &[i64], order: &[usize]) -> bool {
    let mut expected = 1i64;
    order.iter().all(|&d| {
        let matches = sizes[d] == 1 || strides[d] == expected;
        expected = expected.wrapping_mul(sizes[d]);
        matches
    })
}

pub(crate) fn compute_channels_last_contiguous_2d(sizes: &[i64], strides: &[i64]) -> bool {
    sizes.len() == 4 && is_contiguous_in_order(sizes, strides, &ORDER_2D)
}

pub(crate) fn compute_channels_last_contiguous_3d(sizes: &[i64], strides: &[i64]) -> bool {
    sizes.len() == 5 && is_contiguous_in_order(sizes, strides, &ORDER_3D)
}
