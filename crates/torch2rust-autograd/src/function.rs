// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/function.h (missing: pre and post hooks of a node, streams, thread_id, metadata, compiled_args, apply_with_saved, TraceableFunction)
//   partial torch/csrc/autograd/function.cpp (missing: anomaly metadata, get_current_node)

//! The nodes of the backward graph.

use crate::cpp_hook::{NodeHooks, RetainsGradHook, TensorPreHook};
use crate::edge::{Edge, EdgeList};
use crate::input_metadata::InputMetadata;
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use torch2rust_aten::Tensor;
use torch2rust_c10::{PyObjectSlot, Result};

/// Gradients in the order of the outputs or inputs of an operator. An undefined one is `None` and
/// stands for zeros.
pub type VariableList = Vec<Option<Tensor>>;

/// The inputs of an operator that belong to one argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexRange {
    pub start: usize,
    pub end: usize,
}

/// Turns the gradients of the outputs of an operator into those of its inputs.
///
/// Several threads can apply a node at once. A node that saves tensors keeps them behind a lock, takes
/// what it needs, and lets go of the lock before it calls an operator.
pub trait Node: Any + Send + Sync {
    fn base(&self) -> &NodeBase;

    /// The name in PyTorch, such as `MulBackward0`.
    fn name(&self) -> &'static str;

    /// Computes one gradient per edge.
    fn apply(self: Arc<Self>, grads: VariableList) -> Result<VariableList>;

    /// Gives back the saved tensors after a backward pass that does not keep the graph.
    fn release_variables(&self) {}

    /// Tells the node before it is applied that `release_variables` follows.
    fn will_release_variables(&self) {}

    /// The hooks of the tensors that the node computed, which see its gradients first.
    fn tensor_pre_hooks(&self) -> Vec<TensorPreHook> {
        self.base().tensor_pre_hooks()
    }
}

/// Language-specific state and callbacks of a graph node. The engine invokes
/// these with no node lock held and validates the gradients they return.
pub trait NodeHooksInterface: Any + Send + Sync {
    fn pre(&self, values: &mut VariableList) -> Result<()>;
    fn post(&self, values: &mut VariableList, inputs: &VariableList) -> Result<()>;
    fn has_post(&self) -> bool;
}

/// The part that every node has: its place in the graph and its hooks.
pub struct NodeBase {
    pub(crate) trace: Option<Arc<str>>,
    sequence_nr: u64,
    topological_nr: u64,
    next_edges: EdgeList,
    /// Set once, when the operator has computed its outputs. An undefined output is `None`.
    input_metadata: OnceLock<SmallVec<[Option<InputMetadata>; 1]>>,
    pub callbacks: OnceLock<Arc<dyn NodeHooksInterface>>,
    has_hooks: AtomicBool,
    hooks: Mutex<Option<Box<NodeHooks>>>,
    pyobj_slot: PyObjectSlot,
}

thread_local! {
    static SEQUENCE_NR: Cell<u64> = const { Cell::new(0) };
}

impl NodeBase {
    /// A node of the operator that the thread calls now.
    pub fn new(next_edges: EdgeList) -> NodeBase {
        NodeBase::with_sequence_nr(SEQUENCE_NR.replace(SEQUENCE_NR.get() + 1), next_edges)
    }

    /// Among the nodes that are ready, the one with the highest number runs first.
    pub fn with_sequence_nr(sequence_nr: u64, next_edges: EdgeList) -> NodeBase {
        let below = next_edges.iter().flatten().map(|edge| edge.function.base().topological_nr + 1);
        NodeBase {
            trace: crate::anomaly_mode::capture(),
            sequence_nr,
            topological_nr: below.max().unwrap_or(0),
            next_edges,
            input_metadata: OnceLock::new(),
            callbacks: OnceLock::new(),
            has_hooks: AtomicBool::new(false),
            hooks: Mutex::new(None),
            pyobj_slot: PyObjectSlot::default(),
        }
    }

    /// Where a binding for another language notes its object for this node.
    pub fn pyobj_slot(&self) -> &PyObjectSlot {
        &self.pyobj_slot
    }

    pub fn sequence_nr(&self) -> u64 {
        self.sequence_nr
    }

    /// The length of the longest path from here to a leaf. There is no path to a node with a higher
    /// number.
    pub fn topological_nr(&self) -> u64 {
        self.topological_nr
    }

    pub fn next_edges(&self) -> &[Option<Edge>] {
        &self.next_edges
    }

    /// Describes the outputs of the operator, whose gradients the node will get.
    ///
    /// # Panics
    /// When the outputs were described before.
    pub fn set_input_metadata<'a>(&self, outputs: impl IntoIterator<Item = Option<&'a Tensor>>) {
        let metadata = outputs.into_iter().map(|output| output.map(InputMetadata::new)).collect();
        assert!(self.input_metadata.set(metadata).is_ok(), "a node belongs to one operator");
    }

    /// The outputs of the operator.
    pub fn input_metadata(&self) -> &[Option<InputMetadata>] {
        self.input_metadata.get().map_or(&[], |metadata| metadata)
    }

    pub fn num_inputs(&self) -> usize {
        self.input_metadata().len()
    }

    pub fn num_outputs(&self) -> usize {
        self.next_edges.len()
    }

    /// Whether the gradient of an input goes anywhere.
    pub fn should_compute_output(&self, index: usize) -> bool {
        self.next_edges[index].is_some()
    }

    /// Whether the backward pass that runs now needs one of these gradients.
    pub fn task_should_compute_output(&self, range: IndexRange) -> bool {
        let mut edges = self.next_edges[range.start..range.end].iter().flatten();
        edges.any(|edge| crate::graph_task::is_needed_by_current_task(&edge.function))
    }

    pub(crate) fn has_hooks(&self) -> bool {
        self.has_hooks.load(Ordering::Acquire)
    }

    fn change_hooks<R>(&self, change: impl FnOnce(&mut NodeHooks) -> R) -> R {
        let mut hooks = self.hooks.lock();
        let result = change(hooks.get_or_insert_default());
        self.has_hooks.store(true, Ordering::Release);
        result
    }

    pub(crate) fn add_tensor_pre_hook(&self, hook: TensorPreHook) {
        self.change_hooks(|hooks| hooks.tensor_pre_hooks.push(hook));
    }

    pub(crate) fn tensor_pre_hooks(&self) -> Vec<TensorPreHook> {
        if !self.has_hooks() {
            return Vec::new();
        }
        self.hooks.lock().as_ref().map_or(Vec::new(), |hooks| hooks.tensor_pre_hooks.clone())
    }

    pub(crate) fn add_retains_grad_hook(&self, hook: RetainsGradHook) {
        self.change_hooks(|hooks| {
            hooks.retains_grad_hooks.retain(|other| other.output_nr != hook.output_nr);
            hooks.retains_grad_hooks.push(hook);
        });
    }

    pub(crate) fn pop_retains_grad_hook(&self, output_nr: u32) -> Option<RetainsGradHook> {
        self.change_hooks(|hooks| {
            let place = hooks.retains_grad_hooks.iter().position(|h| h.output_nr == output_nr)?;
            Some(hooks.retains_grad_hooks.remove(place))
        })
    }

    pub(crate) fn retains_grad_hooks(&self) -> Vec<RetainsGradHook> {
        if !self.has_hooks() {
            return Vec::new();
        }
        self.hooks.lock().as_ref().map_or(Vec::new(), |hooks| hooks.retains_grad_hooks.clone())
    }
}

impl Drop for NodeBase {
    fn drop(&mut self) {
        for edge in std::mem::take(&mut self.next_edges).into_iter().flatten() {
            release_node(edge.function);
        }
    }
}

struct Released {
    is_busy: Cell<bool>,
    waiting: RefCell<Vec<Arc<dyn Node>>>,
}

thread_local! {
    static RELEASED: Released =
        const { Released { is_busy: Cell::new(false), waiting: RefCell::new(Vec::new()) } };
}

/// Drops a reference to a node (`deleteNode`).
///
/// The last reference to a node is often held by the node before it, in a graph that can have
/// millions of them. Dropping one inside the other would overflow the stack, so nodes that become
/// free meanwhile wait until the first one is gone. Whatever holds a reference to a node and can
/// itself belong to a node has to let go of it here.
pub(crate) fn release_node(node: Arc<dyn Node>) {
    // Another thread may let go at the same moment. Then the node is dropped here without waiting,
    // but its own references still come here.
    if Arc::strong_count(&node) > 1 {
        return;
    }
    // While the thread ends, the list may be gone already; the node is then dropped with the closure.
    let _ = RELEASED.try_with(move |released| {
        if released.is_busy.get() {
            released.waiting.borrow_mut().push(node);
            return;
        }
        released.is_busy.set(true);
        drop(node);
        loop {
            let next = released.waiting.borrow_mut().pop();
            match next {
                Some(node) => drop(node),
                None => break,
            }
        }
        released.is_busy.set(false);
    });
}
