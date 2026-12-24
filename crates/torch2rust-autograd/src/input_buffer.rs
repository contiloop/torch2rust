// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/input_buffer.h (missing: streams)
//   partial torch/csrc/autograd/input_buffer.cpp (missing: streams, sparse gradients)

//! Adds up the gradients that arrive at a node from several others.

use crate::function::VariableList;
use crate::variable::is_tensor_stealable;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{GradMode, Result, Scalar, torch_internal_assert};

pub(crate) struct InputBuffer {
    buffer: VariableList,
}

/// Whether nobody else can see that the tensor changes.
fn can_accumulate_inplace(tensor: &Tensor) -> bool {
    is_tensor_stealable(tensor)
        && tensor.as_impl().with_meta(|meta| {
            meta.is_non_overlapping_and_dense()
                && meta.storage().is_ok_and(|storage| storage.unique())
        })
}

fn accumulate(old: Tensor, new: &Tensor) -> Result<Tensor> {
    if !GradMode::is_enabled() && can_accumulate_inplace(&old) {
        ops::add_::call(&old, new, Scalar::Long(1))
    } else {
        ops::add::call(&old, new, Scalar::Long(1))
    }
}

impl InputBuffer {
    pub fn new(size: usize) -> InputBuffer {
        InputBuffer { buffer: vec![None; size] }
    }

    /// Adds a gradient to those that are there for the same input.
    pub fn add(&mut self, input_nr: usize, grad: Option<Tensor>) -> Result<()> {
        torch_internal_assert!(input_nr < self.buffer.len());
        let Some(grad) = grad else { return Ok(()) };
        let slot = &mut self.buffer[input_nr];
        *slot = Some(match slot.take() {
            None => grad,
            Some(old) => accumulate(old, &grad)?,
        });
        Ok(())
    }

    pub fn variables(self) -> VariableList {
        self.buffer
    }
}
