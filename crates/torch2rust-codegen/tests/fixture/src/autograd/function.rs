// SPDX-License-Identifier: BSD-3-Clause

//! Nodes of the backward graph (`torch/csrc/autograd/function.h`).

use super::functions_manual::IndexRange;
use crate::aten::tensor::Tensor;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use torch2rust_c10::{Result, torch_error};

/// Gradients. A missing one stands for zeros.
pub type VariableList = Vec<Option<Tensor>>;

/// A function that turns the gradients of the outputs of an operator into those of its inputs.
pub trait Node: Send + Sync {
    fn base(&self) -> &NodeBase;

    fn name(&self) -> &'static str;

    /// Computes one gradient per edge.
    fn apply(self: Arc<Self>, grads: VariableList) -> Result<VariableList>;

    /// Drops the saved tensors after the backward pass.
    fn release_variables(&self) {}

    /// Tells that `release_variables` follows.
    fn will_release_variables(&self) {}
}

/// Where a gradient goes: to an input of another node.
#[derive(Clone)]
pub struct Edge {
    pub node: Arc<dyn Node>,
    pub input_nr: usize,
}

/// The part that every node has.
pub struct NodeBase {
    next_edges: Vec<Option<Edge>>,
    num_inputs: AtomicUsize,
}

impl NodeBase {
    pub fn new(next_edges: Vec<Option<Edge>>) -> NodeBase {
        NodeBase { next_edges, num_inputs: AtomicUsize::new(0) }
    }

    pub fn with_sequence_nr(_: u64, next_edges: Vec<Option<Edge>>) -> NodeBase {
        Self::new(next_edges)
    }

    pub fn next_edges(&self) -> &[Option<Edge>] {
        &self.next_edges
    }

    /// Whether anybody needs the gradient of an input.
    pub fn should_compute_output(&self, index: usize) -> bool {
        self.next_edges[index].is_some()
    }

    /// Like `should_compute_output`, for a range of inputs and the current backward pass.
    pub fn task_should_compute_output(&self, range: IndexRange) -> bool {
        self.next_edges[range.start..range.end].iter().any(Option::is_some)
    }

    /// Adds an output of the operator and returns its number.
    pub fn add_input_metadata(&self) -> usize {
        self.num_inputs.fetch_add(1, Ordering::Relaxed)
    }

    pub fn num_inputs(&self) -> usize {
        self.num_inputs.load(Ordering::Relaxed)
    }
}

/// The node of an operator without a formula. It fails when a gradient reaches it.
pub struct NotImplemented {
    base: NodeBase,
    operator: &'static str,
}

impl NotImplemented {
    pub fn new(base: NodeBase, operator: &'static str) -> NotImplemented {
        NotImplemented { base, operator }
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
        Err(torch_error!(Runtime, "derivative for {} is not implemented", self.operator))
    }
}
