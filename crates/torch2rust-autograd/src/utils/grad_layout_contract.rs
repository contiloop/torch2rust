// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/autograd/utils/grad_layout_contract.h

//! The strides that the gradient of a leaf should have, as `functions/accumulate_grad.h` of the
//! original describes them.

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result};

/// Whether the strides are those of the variable or, if that has gaps, those of a contiguous tensor.
pub(crate) fn obeys_layout_contract(grad: &Tensor, variable: &Tensor) -> bool {
    let grad = grad.as_impl();
    variable.as_impl().with_meta(|variable| {
        if !variable.is_non_overlapping_and_dense() {
            return grad.is_contiguous(MemoryFormat::Contiguous);
        }
        grad.with_meta(|grad| {
            let strides = grad.strides().iter().zip(variable.strides());
            // The stride of a dimension with one element does not matter, but 0 is the mark of an
            // expanded tensor.
            grad.sizes()
                .iter()
                .zip(strides)
                .all(|(size, (own, wanted))| if *size == 1 { *own != 0 } else { own == wanted })
        })
    })
}

/// A copy with the right strides. With gradients enabled, it is connected to the history of the
/// original.
pub(crate) fn clone_obey_contract(new_grad: &Tensor, variable: &Tensor) -> Result<Tensor> {
    let meta = variable.meta();
    if !meta.is_non_overlapping_and_dense() {
        return ops::clone::call(new_grad, Some(MemoryFormat::Contiguous));
    }
    let (dtype, layout) = (Some(new_grad.dtype()), Some(variable.layout()));
    let device = Some(meta.device());
    let copy = ops::empty_strided::call(meta.sizes(), meta.strides(), dtype, layout, device, None)?;
    ops::copy_::call(&copy, new_grad, false)
}
