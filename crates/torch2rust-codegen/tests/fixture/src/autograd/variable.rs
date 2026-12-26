// SPDX-License-Identifier: BSD-3-Clause

//! What autograd attaches to a tensor (`torch/csrc/autograd/variable.h`).

use super::function::{Edge, Node, NodeBase, VariableList};
use crate::aten::tensor::Tensor;
use parking_lot::Mutex;
use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use torch2rust_c10::{
    AutogradMetaFactory, AutogradMetaInterface, Result, TensorImpl, torch_internal_assert,
};

/// Repeats a view on another base.
pub type ViewFunc = Arc<dyn Fn(&Tensor) -> Result<Tensor> + Send + Sync>;

/// How a view came into being, which decides whether it can be changed in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreationMeta {
    Default,
    MultiOutputNode,
    NoGradMode,
    InferenceMode,
}

/// What a view knows about its origin.
#[derive(Clone)]
pub struct View {
    pub base: Tensor,
    pub view_func: Option<ViewFunc>,
    pub creation_meta: CreationMeta,
}

#[derive(Default)]
pub struct AutogradMeta {
    pub(super) tangent: Mutex<Option<Tensor>>,
    requires_grad: AtomicBool,
    grad: Mutex<Option<Arc<TensorImpl>>>,
    grad_fn: Mutex<Option<Edge>>,
    accumulator: Mutex<Option<Weak<AccumulateGrad>>>,
    view: Mutex<Option<View>>,
}

impl AutogradMetaInterface for AutogradMeta {
    fn set_requires_grad(&self, requires_grad: bool, _self_impl: &TensorImpl) -> Result<()> {
        self.requires_grad.store(requires_grad, Ordering::Relaxed);
        Ok(())
    }

    fn requires_grad(&self) -> bool {
        self.requires_grad.load(Ordering::Relaxed) || self.grad_fn.lock().is_some()
    }

    fn grad(&self) -> Option<Arc<TensorImpl>> {
        self.grad.lock().clone()
    }

    fn set_grad(&self, grad: Option<Arc<TensorImpl>>) {
        *self.grad.lock() = grad;
    }
}

pub struct Factory;

impl AutogradMetaFactory for Factory {
    fn make(&self) -> Arc<dyn AutogradMetaInterface> {
        Arc::new(AutogradMeta::default())
    }
}

/// The metadata of a tensor, made if there is none.
pub fn autograd_meta(tensor: &Tensor) -> Arc<AutogradMeta> {
    let meta: Arc<dyn Any + Send + Sync> =
        tensor.as_impl().autograd_meta_or_init(|| Factory.make()).clone();
    meta.downcast().expect("the fixture attaches only one type")
}

impl AutogradMeta {
    /// The function that computed the tensor.
    pub fn grad_fn(&self) -> Option<Arc<dyn Node>> {
        self.grad_fn.lock().as_ref().map(|edge| edge.node.clone())
    }

    pub fn set_grad_fn(&self, node: &Arc<dyn Node>, input_nr: usize) {
        *self.grad_fn.lock() = Some(Edge { node: node.clone(), input_nr });
    }

    pub fn view(&self) -> Option<View> {
        self.view.lock().clone()
    }

    pub fn set_view(&self, view: View) {
        *self.view.lock() = Some(view);
    }
}

/// Where the gradient of the tensor goes, if it needs one.
pub fn gradient_edge(tensor: &Tensor) -> Option<Edge> {
    if !tensor.requires_grad() {
        return None;
    }
    let meta = autograd_meta(tensor);
    if let Some(edge) = &*meta.grad_fn.lock() {
        return Some(edge.clone());
    }
    let mut slot = meta.accumulator.lock();
    let node = slot.as_ref().and_then(Weak::upgrade).unwrap_or_else(|| {
        let node = Arc::new(AccumulateGrad {
            base: NodeBase::new(Vec::new()),
            variable: Clone::clone(tensor),
        });
        node.base.add_input_metadata();
        *slot = Some(Arc::downgrade(&node));
        node
    });
    Some(Edge { node, input_nr: 0 })
}

/// Puts the gradient into a leaf.
pub struct AccumulateGrad {
    base: NodeBase,
    variable: Tensor,
}

impl Node for AccumulateGrad {
    fn base(&self) -> &NodeBase {
        &self.base
    }

    fn name(&self) -> &'static str {
        "AccumulateGrad"
    }

    fn apply(self: Arc<Self>, grads: VariableList) -> Result<VariableList> {
        torch_internal_assert!(grads.len() == 1);
        if let Some(grad) = &grads[0] {
            autograd_meta(&self.variable).set_grad(Some(grad.as_impl().clone()));
        }
        Ok(Vec::new())
    }
}
