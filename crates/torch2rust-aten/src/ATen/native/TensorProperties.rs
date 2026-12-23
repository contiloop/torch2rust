// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/TensorProperties.h
//   partial aten/src/ATen/native/TensorProperties.cpp (missing: operators outside selection.rs)

//! Tensors whose elements follow each other in memory.

use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, torch_check};

/// The tensor itself if it is contiguous already.
pub fn contiguous(self_: &Tensor, memory_format: MemoryFormat) -> Result<Tensor> {
    if self_.is_contiguous(memory_format) {
        return Ok(self_.shallow_clone());
    }
    torch_check!(
        memory_format != MemoryFormat::Preserve,
        "preserve memory format is unsupported by the contiguous operator"
    );
    ops::clone::call(self_, Some(memory_format))
}
