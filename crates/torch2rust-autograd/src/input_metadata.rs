// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/input_metadata.h (missing: streams, nested tensors, tensor subclasses, grad_dtype)
//   partial torch/csrc/autograd/input_metadata.cpp (missing: streams, nested tensors, tensor subclasses, grad_dtype)

//! What the gradient of a tensor has to look like.

use std::fmt::Display;
use torch2rust_aten::expand_utils::is_expandable_to;
use torch2rust_aten::{Tensor, ops, sum_to};
use torch2rust_c10::{Device, DimVector, Error, Layout, Result, ScalarType, torch_error};

/// The shape, type and place of an output of an operator, and so of its gradient.
#[derive(Debug, Clone)]
pub struct InputMetadata {
    shape: DimVector,
    dtype: ScalarType,
    device: Device,
    layout: Layout,
}

impl InputMetadata {
    pub fn new(tensor: &Tensor) -> InputMetadata {
        tensor.as_impl().with_meta(|meta| InputMetadata {
            shape: DimVector::from_slice(meta.sizes()),
            dtype: meta.dtype(),
            device: meta.device(),
            layout: meta.layout().unwrap_or(Layout::Strided),
        })
    }

    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    pub fn dtype(&self) -> ScalarType {
        self.dtype
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    pub fn zeros_like(&self) -> Result<Tensor> {
        ops::zeros::call(&self.shape, Some(self.dtype), Some(self.layout), Some(self.device), None)
    }

    /// The gradient in the shape of the tensor. Where the operator repeated the elements of the
    /// tensor, their gradients are added.
    pub fn maybe_reduce(
        &self,
        index: usize,
        grad: Tensor,
        format_error: &dyn Fn(&dyn Display) -> Error,
    ) -> Result<Tensor> {
        // Nearly every gradient has the right shape, and then no copy of it is needed.
        if grad.as_impl().with_meta(|meta| *meta.sizes() == *self.shape) {
            return Ok(grad);
        }
        let sizes = grad.sizes();
        if !is_expandable_to(&self.shape, &sizes) {
            return Err(format_error(&format_args!(
                "invalid gradient at index {index} - got {sizes:?} but expected shape compatible \
                 with {:?}",
                self.shape
            )));
        }
        sum_to(&grad, &self.shape)
    }

    /// Checks a gradient and gives it the shape and type of the tensor (`validate_outputs`).
    pub(crate) fn validate(
        &self,
        index: usize,
        grad: Tensor,
        format_error: &dyn Fn(&dyn Display) -> Error,
    ) -> Result<Tensor> {
        let mut grad = self.maybe_reduce(index, grad, format_error)?;
        let (dtype, device) = grad.as_impl().with_meta(|meta| (meta.dtype(), meta.device()));
        if dtype != self.dtype {
            grad = grad.try_to(self.dtype)?;
        }
        if device != self.device {
            if grad.dim() != 0 {
                return Err(format_error(&format_args!(
                    "invalid gradient at index {index} - expected device {} but got {device}",
                    self.device
                )));
            }
            grad = grad.try_to(self.device)?;
        }
        if !(self.dtype.is_floating_type() || self.dtype.is_complex_type()) {
            return Err(torch_error!(
                Runtime,
                "a tensor of type {} cannot have a gradient",
                self.dtype
            ));
        }
        Ok(grad)
    }
}
