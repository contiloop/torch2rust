// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/MemoryOverlap.h
//   ported  aten/src/ATen/MemoryOverlap.cpp

//! Whether elements of tensors share their place in memory, which most kernels do not allow for the
//! tensor that they write to.

use crate::Tensor;
use torch2rust_c10::{Result, TensorMeta, torch_check};

/// Whether two elements of one tensor have the same place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemOverlap {
    No,
    Yes,
    TooHard,
}

/// Which places two tensors have in common.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemOverlapStatus {
    /// Each element has the same place in both.
    Full,
    Partial,
    No,
    TooHard,
}

pub fn has_internal_overlap(meta: &TensorMeta) -> MemOverlap {
    if meta.is_non_overlapping_and_dense() {
        return MemOverlap::No;
    }
    let mut dims = meta.sizes().iter().zip(meta.strides());
    if dims.any(|(size, stride)| *size > 1 && *stride == 0) {
        MemOverlap::Yes
    } else {
        MemOverlap::TooHard
    }
}

pub fn assert_no_internal_overlap(meta: &TensorMeta) -> Result<()> {
    torch_check!(
        has_internal_overlap(meta) != MemOverlap::Yes,
        "unsupported operation: more than one element of the written-to tensor refers to a single \
         memory location. Please clone() the tensor before performing the operation."
    );
    Ok(())
}

/// Both must describe different tensors; a tensor overlaps itself fully.
pub fn get_overlap_status(a: &TensorMeta, b: &TensorMeta) -> MemOverlapStatus {
    if a.is_empty() || b.is_empty() {
        return MemOverlapStatus::No;
    }
    if !a.is_non_overlapping_and_dense() || !b.is_non_overlapping_and_dense() {
        return MemOverlapStatus::TooHard;
    }
    let (Ok(a_storage), Ok(b_storage)) = (a.storage(), b.storage()) else {
        return MemOverlapStatus::No;
    };
    if !a_storage.is_alias_of(b_storage) {
        return MemOverlapStatus::No;
    }
    let range = |meta: &TensorMeta| {
        let itemsize = meta.itemsize() as i64;
        let begin = meta.storage_offset() * itemsize;
        (begin, begin + meta.numel() * itemsize)
    };
    let ((a_begin, a_end), (b_begin, b_end)) = (range(a), range(b));
    if (a_begin, a_end) == (b_begin, b_end) {
        let is_same = a.strides() == b.strides();
        if is_same { MemOverlapStatus::Full } else { MemOverlapStatus::Partial }
    } else if a_begin < b_end && b_begin < a_end {
        MemOverlapStatus::Partial
    } else {
        MemOverlapStatus::No
    }
}

const OVERLAP: &str = "unsupported operation: some elements of the input tensor and the written-to \
                       tensor refer to a single memory location. Please clone() the tensor before \
                       performing the operation.";

pub fn assert_no_partial_overlap(a: &TensorMeta, b: &TensorMeta) -> Result<()> {
    torch_check!(get_overlap_status(a, b) != MemOverlapStatus::Partial, "{OVERLAP}");
    Ok(())
}

/// Fails for an output that has elements in the memory of the input, or is the input.
pub fn assert_no_overlap(output: &Tensor, input: &Tensor) -> Result<()> {
    let status = if output.is_same(input) {
        MemOverlapStatus::Full
    } else {
        get_overlap_status(&output.meta(), &input.meta())
    };
    let is_allowed = !matches!(status, MemOverlapStatus::Partial | MemOverlapStatus::Full);
    torch_check!(is_allowed, "{OVERLAP}");
    Ok(())
}
