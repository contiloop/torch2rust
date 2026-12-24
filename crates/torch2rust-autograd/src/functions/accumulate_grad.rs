// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/functions/accumulate_grad.h (missing: sparse, MKLDNN and nested gradients, tensor_post_acc_grad_hooks, compiled autograd)
//   partial torch/csrc/autograd/functions/accumulate_grad.cpp (missing: tensor_post_acc_grad_hooks, compiled autograd)

//! The node at the end of each path, which adds the gradient to the `grad` of a leaf.

use crate::cpp_hook::TensorPreHook;
use crate::edge::EdgeList;
use crate::function::{Node, NodeBase, VariableList};
use crate::functions::utils::check_input_variables;
use crate::utils::grad_layout_contract::{clone_obey_contract, obeys_layout_contract};
use crate::variable::{grad_fn, is_tensor_stealable, materialize_autograd_meta};
use std::sync::Arc;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{GradMode, Result, Scalar, torch_check};

pub struct AccumulateGrad {
    base: NodeBase,
    variable: Tensor,
}

impl AccumulateGrad {
    pub(crate) fn new(variable: &Tensor) -> AccumulateGrad {
        // The highest number, so that it runs as soon as it can.
        let base = NodeBase::with_sequence_nr(u64::MAX, EdgeList::new());
        base.set_input_metadata([Some(variable)]);
        AccumulateGrad { base, variable: variable.shallow_clone() }
    }

    /// The leaf to which the node belongs.
    pub fn variable(&self) -> &Tensor {
        &self.variable
    }

    /// The new value of `grad`, or `None` when the old one changed in place.
    ///
    /// The strides follow the "Gradient Layout Contract" of the original: they are those of the
    /// variable where it has no gaps, so that an optimizer can run over both at once.
    fn accumulate_grad(variable: &Tensor, new_grad: Tensor) -> Result<Option<Tensor>> {
        match variable.grad() {
            None => {
                let is_stolen = !GradMode::is_enabled()
                    && is_tensor_stealable(&new_grad)
                    && obeys_layout_contract(&new_grad, variable);
                if is_stolen {
                    ops::detach::call(&new_grad).map(Some)
                } else {
                    clone_obey_contract(&new_grad, variable).map(Some)
                }
            }
            Some(grad) if !GradMode::is_enabled() => {
                ops::add_::call(&grad, &new_grad, Scalar::Long(1))?;
                Ok(None)
            }
            Some(grad) => ops::add::call(&grad, &new_grad, Scalar::Long(1)).map(Some),
        }
    }
}

impl Node for AccumulateGrad {
    fn base(&self) -> &NodeBase {
        &self.base
    }

    fn name(&self) -> &'static str {
        "AccumulateGrad"
    }

    fn apply(self: Arc<Self>, mut grads: VariableList) -> Result<VariableList> {
        check_input_variables("AccumulateGrad", &grads, 1)?;
        torch_check!(
            grad_fn(&self.variable)?.is_none(),
            "leaf variable has been moved into the graph interior"
        );
        let Some(new_grad) = grads.pop().flatten() else { return Ok(Vec::new()) };
        if !self.variable.requires_grad() {
            return Ok(Vec::new());
        }
        let meta = materialize_autograd_meta(&self.variable);
        // Another pass may bring a gradient for the same leaf.
        let _alone = meta.accumulating.lock();
        if let Some(grad) = AccumulateGrad::accumulate_grad(&self.variable, new_grad)? {
            meta.replace_grad(Some(grad.into_impl()));
        }
        Ok(Vec::new())
    }

    /// Only the leaf knows its hooks, because this node can come and go while the leaf stays.
    fn tensor_pre_hooks(&self) -> Vec<TensorPreHook> {
        materialize_autograd_meta(&self.variable).leaf_hooks()
    }
}
