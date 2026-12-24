// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/functions/basic_ops.h (missing: DelayedError, UndefinedGrad, UndefinedGradBackward, compiled autograd)
//   partial torch/csrc/autograd/functions/basic_ops.cpp (missing: DelayedError, UndefinedGrad, UndefinedGradBackward, compiled autograd)

//! Nodes that compute nothing.

use crate::edge::EdgeList;
use crate::function::{Node, NodeBase, VariableList};
use crate::graph_task;
use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_c10::{Error, ErrorKind, Result};

/// The node of an operator without a formula. It fails when a gradient reaches it.
pub struct NotImplemented {
    base: NodeBase,
    operator: &'static str,
    kind: ErrorKind,
}

impl NotImplemented {
    pub fn new(base: NodeBase, operator: &'static str) -> NotImplemented {
        // A node made by a backward pass belongs to `create_graph`, which not every formula supports.
        // Outside of one, the original reports a general error.
        let is_double = graph_task::is_running();
        let kind = if is_double { ErrorKind::NotImplemented } else { ErrorKind::Runtime };
        NotImplemented { base, operator, kind }
    }
}

impl Node for NotImplemented {
    fn base(&self) -> &NodeBase {
        &self.base
    }

    fn name(&self) -> &'static str {
        "NotImplemented"
    }

    fn apply(self: Arc<Self>, _grads: VariableList) -> Result<VariableList> {
        let message = format!("derivative for aten::{} is not implemented", self.operator);
        Err(Error::new(self.kind, message))
    }
}

/// Where a backward pass over several tensors starts.
pub(crate) struct GraphRoot {
    base: NodeBase,
    outputs: VariableList,
}

impl GraphRoot {
    pub fn new(next_edges: EdgeList, outputs: VariableList) -> GraphRoot {
        GraphRoot { base: NodeBase::new(next_edges), outputs }
    }
}

impl Node for GraphRoot {
    fn base(&self) -> &NodeBase {
        &self.base
    }

    fn name(&self) -> &'static str {
        "GraphRoot"
    }

    fn apply(self: Arc<Self>, _grads: VariableList) -> Result<VariableList> {
        // Nobody else has the root, so the gradients can move on and need no copy later.
        Ok(match Arc::try_unwrap(self) {
            Ok(mut root) => std::mem::take(&mut root.outputs),
            Err(root) => root.outputs.clone(),
        })
    }
}

/// Stands for a tensor that no gradient can reach.
pub(crate) struct Identity(NodeBase);

impl Identity {
    pub fn new() -> Identity {
        Identity(NodeBase::new(EdgeList::new()))
    }
}

impl Node for Identity {
    fn base(&self) -> &NodeBase {
        &self.0
    }

    fn name(&self) -> &'static str {
        "Identity"
    }

    fn apply(self: Arc<Self>, grads: VariableList) -> Result<VariableList> {
        Ok(grads)
    }
}

/// What a node needs to know to make zeros like a tensor (`TypeAndSize`).
pub struct TypeAndSize(crate::input_metadata::InputMetadata);

impl TypeAndSize {
    pub fn new(tensor: &Tensor) -> TypeAndSize {
        TypeAndSize(crate::input_metadata::InputMetadata::new(tensor))
    }

    pub fn zeros(&self) -> Result<Tensor> {
        self.0.zeros_like()
    }
}
