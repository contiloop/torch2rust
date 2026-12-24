// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code)]

pub mod gradients;
pub mod program;

use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_autograd::{Node, NodeHandle};

/// Registers autograd and the kernels with plain loops.
pub fn register() {
    torch2rust_autograd::register();
    torch2rust_parity::reference::register();
}

/// The node that computed the tensor.
pub fn grad_fn(tensor: &Tensor) -> Option<Arc<dyn Node>> {
    let grad_fn = tensor.grad_fn()?;
    Some(grad_fn.downcast_ref::<NodeHandle>().expect("a node of this crate").node().clone())
}

pub fn grad_fn_name(tensor: &Tensor) -> Option<&'static str> {
    grad_fn(tensor).map(|node| node.name())
}

/// A leaf that wants a gradient.
pub fn leaf(values: &[f64]) -> Tensor {
    Tensor::from_slice(values, [values.len() as i64]).requires_grad_()
}
