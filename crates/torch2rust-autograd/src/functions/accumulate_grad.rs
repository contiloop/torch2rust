// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/functions/accumulate_grad.h (missing: sparse, MKLDNN and nested gradients, tensor_post_acc_grad_hooks, compiled autograd)
//   partial torch/csrc/autograd/functions/accumulate_grad.cpp (missing: tensor_post_acc_grad_hooks, compiled autograd)

//! The node at the end of each path, which adds the gradient to the `grad` of a leaf.

use crate::cpp_hook::{HooksList, TensorPreHook};
use crate::edge::EdgeList;
use crate::function::{Node, NodeBase, VariableList};
use crate::functions::utils::check_input_variables;
use crate::utils::grad_layout_contract::{clone_obey_contract, obeys_layout_contract};
use crate::variable::{grad_fn, is_tensor_stealable, materialize_autograd_meta, view_info};
use parking_lot::Mutex;
use std::sync::{Arc, Weak};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{GradMode, Result, Scalar, TensorImpl, torch_check};

pub struct AccumulateGrad {
    base: NodeBase,
    variable: Mutex<Variable>,
}

/// How the node refers to its leaf.
///
/// It keeps the leaf until the gradient has arrived. But if the leaf, or the tensor of which it is a
/// view, gets a history, that history can lead to this node, and then they must not own each other.
enum Variable {
    Leaf(Tensor),
    /// Nobody can see the gradient of a view that is gone, except its hooks.
    View(Weak<TensorImpl>, Option<Arc<HooksList>>),
    /// An operator has changed the leaf. A gradient that arrives is an error now, unless the tensor
    /// became a leaf again.
    Changed(Weak<TensorImpl>),
}

impl AccumulateGrad {
    pub(crate) fn new(variable: &Tensor, hooks: Option<Arc<HooksList>>) -> AccumulateGrad {
        // The highest number, so that it runs as soon as it can.
        let base = NodeBase::with_sequence_nr(u64::MAX, EdgeList::new());
        base.set_input_metadata([Some(variable)]);
        let variable = match view_info(variable) {
            None => Variable::Leaf(variable.shallow_clone()),
            Some(_) => Variable::View(Arc::downgrade(variable.as_impl()), hooks),
        };
        AccumulateGrad { base, variable: Mutex::new(variable) }
    }

    /// The leaf to which the node belongs, or `None` if it is gone.
    pub fn variable(&self) -> Option<Tensor> {
        match &*self.variable.lock() {
            Variable::Leaf(variable) => Some(variable.shallow_clone()),
            Variable::View(variable, _) | Variable::Changed(variable) => {
                variable.upgrade().map(Tensor::from_impl)
            }
        }
    }

    /// Tells the node that its leaf is getting a history.
    pub(crate) fn let_go(&self) {
        let mut variable = self.variable.lock();
        if let Variable::Leaf(leaf) = &*variable {
            let changed = Variable::Changed(Arc::downgrade(leaf.as_impl()));
            let leaf = std::mem::replace(&mut *variable, changed);
            drop(variable);
            drop(leaf);
        }
    }

    /// Tells the node that its leaf has got its first hook.
    pub(crate) fn set_hooks(&self, new: &Arc<HooksList>) {
        if let Variable::View(_, hooks) = &mut *self.variable.lock() {
            *hooks = Some(new.clone());
        }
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
        let moved = "leaf variable has been moved into the graph interior";
        let Some(variable) = self.variable() else {
            let is_changed = matches!(&*self.variable.lock(), Variable::Changed(_));
            torch_check!(!is_changed, "{moved}");
            return Ok(Vec::new());
        };
        torch_check!(grad_fn(&variable)?.is_none(), "{moved}");
        let Some(new_grad) = grads.pop().flatten() else { return Ok(Vec::new()) };
        if !variable.requires_grad() {
            return Ok(Vec::new());
        }
        let meta = materialize_autograd_meta(&variable);
        // Another pass may bring a gradient for the same leaf.
        let _alone = meta.accumulating.lock();
        if let Some(grad) = AccumulateGrad::accumulate_grad(&variable, new_grad)? {
            meta.replace_grad(Some(grad.into_impl()));
        }
        if let Some(grad) = variable.grad()
            && !obeys_layout_contract(&grad, &variable)
        {
            torch2rust_c10::torch_warn_once!(
                "grad and param do not obey the gradient layout contract. This is not an error, but \
                 may impair performance.\ngrad.sizes() = {:?}, strides() = {:?}\nparam.sizes() = \
                 {:?}, strides() = {:?}",
                grad.sizes(),
                grad.strides(),
                variable.sizes(),
                variable.strides()
            );
        }
        drop(_alone);
        if let Some(hook) = meta.post_accumulate.get() {
            hook.call(&variable)?;
        }
        Ok(Vec::new())
    }

    /// Only the leaf knows its hooks, because this node can come and go while the leaf stays.
    fn tensor_pre_hooks(&self) -> Vec<TensorPreHook> {
        let hooks = match &*self.variable.lock() {
            Variable::Leaf(leaf) => materialize_autograd_meta(leaf).hooks(),
            Variable::View(_, hooks) => hooks.clone(),
            Variable::Changed(leaf) => {
                let leaf = leaf.upgrade().map(Tensor::from_impl);
                leaf.and_then(|leaf| materialize_autograd_meta(&leaf).hooks())
            }
        };
        hooks.map(|hooks| TensorPreHook { hooks, output_nr: 0 }).into_iter().collect()
    }
}
