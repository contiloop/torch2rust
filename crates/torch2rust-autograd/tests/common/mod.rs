// SPDX-License-Identifier: BSD-3-Clause

//! Helpers of the integration tests.
#![allow(dead_code)]

pub mod gradients;
pub mod program;

use torch2rust_aten::Tensor;
use torch2rust_autograd::NodeHandle;

/// Registers autograd and the kernels with plain loops.
pub fn register() {
    torch2rust_autograd::register();
    torch2rust_parity::reference::register();
}

/// The name of the node that computed the tensor.
pub fn grad_fn_name(tensor: &Tensor) -> Option<&'static str> {
    let grad_fn = tensor.grad_fn()?;
    Some(grad_fn.downcast_ref::<NodeHandle>().expect("a node of this crate").node().name())
}
