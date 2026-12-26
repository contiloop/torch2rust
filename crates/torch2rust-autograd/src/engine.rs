// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/engine.h (missing: device threads, streams, queue_callback, anomaly mode, compiled autograd, checkpoints)
//   partial torch/csrc/autograd/engine.cpp (missing: device threads, streams, queue_callback, anomaly mode, compiled autograd, checkpoints)

//! The backward pass.
//!
//! It runs on the thread that calls it, for every device. The original has a thread for each GPU,
//! because its operators wait there; here an operator only queues its command. Several threads may run
//! passes at once, also over the same nodes: everything that belongs to one pass is in its own
//! [`GraphTask`], and a node protects what it saves.

use crate::edge::{Edge, EdgeList};
use crate::function::{Node, VariableList};
use crate::functions::basic_ops::GraphRoot;
use crate::graph_task::{
    CurrentTask, ExecInfo, GraphTask, GraphTaskGuard, NodeId, NodeMap, ReadyQueue, Waiting,
    init_to_execute,
};
use crate::input_buffer::InputBuffer;
use std::cell::{Cell, RefCell};
use std::fmt::Display;
use std::rc::Rc;
use std::sync::Arc;
use torch2rust_c10::local_dispatch_key_set::{ForceDispatchKeyGuard, tls_local_dispatch_key_set};
use torch2rust_c10::{
    AutoGradMode, AutogradState, Error, Result, torch_check, torch_check_value, torch_error,
    torch_internal_assert,
};

/// How many passes may run inside each other on one stack: a hook can call `backward` again. The next
/// one gets a thread, and with it a stack, of its own.
const MAX_DEPTH: usize = 60;

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Computes the gradients behind `root_edges`, starting with `inputs`.
///
/// Without `outputs`, all leaves accumulate their gradients. With them, `accumulate_grad` tells
/// whether the gradients of the outputs are accumulated or returned.
pub(crate) fn execute(
    root_edges: &[Edge],
    mut inputs: VariableList,
    keep_graph: bool,
    create_graph: bool,
    accumulate_grad: bool,
    outputs: &[Edge],
) -> Result<VariableList> {
    validate_outputs(root_edges.iter().map(Some), &mut inputs, &|message| {
        torch_error!(Runtime, "{message}")
    })?;
    torch_check_value!(accumulate_grad || !outputs.is_empty(), "grad requires non-empty inputs.");
    let _warnings = torch2rust_c10::warnings::defer();
    if create_graph && accumulate_grad {
        torch2rust_c10::torch_warn_once!(
            "Using backward() with create_graph=True will create a reference cycle between the \
             parameter and its gradient which can cause a memory leak. We recommend using \
             autograd.grad when creating the graph to avoid this. If you have to use this function, \
             make sure to reset the .grad fields of your parameters to None after use to break the \
             cycle and avoid the leak."
        );
    }
    let run = || run(root_edges, inputs, keep_graph, create_graph, accumulate_grad, outputs);
    if DEPTH.get() < MAX_DEPTH {
        return run();
    }
    let (state, keys) = (AutogradState::get_tls_state(), tls_local_dispatch_key_set());
    std::thread::scope(|scope| {
        let thread = scope.spawn(move || {
            AutogradState::set_tls_state(state);
            let _keys = ForceDispatchKeyGuard::new(keys);
            torch2rust_c10::warnings::collect(run)
        });
        let (result, pending) =
            thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        for warning in pending {
            warning.submit();
        }
        result
    })
}

struct DepthGuard;

impl DepthGuard {
    fn new() -> DepthGuard {
        DEPTH.set(DEPTH.get() + 1);
        DepthGuard
    }
}

impl Drop for DepthGuard {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get() - 1);
    }
}

fn run(
    root_edges: &[Edge],
    mut inputs: VariableList,
    keep_graph: bool,
    create_graph: bool,
    accumulate_grad: bool,
    outputs: &[Edge],
) -> Result<VariableList> {
    let _depth = DepthGuard::new();
    let (graph_root, buffer): (Arc<dyn Node>, _) = match root_edges {
        [root] => {
            let mut buffer = InputBuffer::new(root.function.base().num_inputs());
            buffer.add(root.input_nr as usize, inputs.pop().flatten())?;
            (root.function.clone(), buffer)
        }
        _ => {
            let edges: EdgeList = root_edges.iter().cloned().map(Some).collect();
            (Arc::new(GraphRoot::new(edges, inputs)), InputBuffer::new(0))
        }
    };

    let numbers = outputs.iter().map(|output| output.function.base().topological_nr());
    let min_topological_nr = numbers.min().unwrap_or(0);
    let exec_info = (!outputs.is_empty()).then(|| {
        RefCell::new(init_to_execute(&graph_root, outputs, accumulate_grad, min_topological_nr))
    });
    let waiting = compute_dependencies(&graph_root, min_topological_nr);
    let multi = RefCell::new(crate::graph_task::MultiState::new(&graph_root, &waiting));
    let mut task = GraphTask {
        keep_graph,
        waiting,
        ready: ReadyQueue::default(),
        captured: vec![None; if accumulate_grad { 0 } else { outputs.len() }],
        current: Rc::new(CurrentTask { exec_info, multi, recomputed: Default::default() }),
    };
    let _task = GraphTaskGuard::new(task.current.clone());
    let _grad_mode = AutoGradMode::new(create_graph);
    task.ready.push(graph_root, buffer);
    while let Some(next) = task.ready.pop() {
        task.evaluate_function(next.function, next.inputs)?;
    }
    torch_check!(
        task.waiting.values().all(|waiting| waiting.inputs.is_none()),
        "could not compute gradients for some functions"
    );
    Ok(task.captured)
}

/// Counts for each node the edges that lead to it.
fn compute_dependencies(root: &Arc<dyn Node>, min_topological_nr: u64) -> NodeMap<Waiting> {
    /// Space for the graphs of small networks, so that the table need not grow.
    const NUM_NODES: usize = 14;
    let mut waiting: NodeMap<Waiting> =
        NodeMap::with_capacity_and_hasher(NUM_NODES, Default::default());
    let mut open = vec![root.base()];
    while let Some(node) = open.pop() {
        if node.topological_nr() < min_topological_nr {
            continue;
        }
        for edge in node.next_edges().iter().flatten() {
            let next = waiting.entry(NodeId::of(&edge.function)).or_default();
            next.dependencies += 1;
            if next.dependencies == 1 {
                open.push(edge.function.base());
            }
        }
    }
    waiting
}

/// Checks that there is a gradient of the right shape and type for each edge (`validate_outputs`).
pub(crate) fn validate_outputs<'a>(
    edges: impl ExactSizeIterator<Item = Option<&'a Edge>>,
    grads: &mut VariableList,
    format_error: &dyn Fn(&dyn Display) -> Error,
) -> Result<()> {
    if grads.len() != edges.len() {
        return Err(format_error(&format_args!(
            "invalid number of gradients - expected {}, but got {}",
            edges.len(),
            grads.len()
        )));
    }
    for (index, (edge, slot)) in edges.zip(grads).enumerate() {
        let Some(edge) = edge else { continue };
        let Some(grad) = slot.take() else { continue };
        let metadata = edge.function.base().input_metadata().get(edge.input_nr as usize);
        let Some(Some(metadata)) = metadata else {
            return Err(torch_error!(Runtime, "{edge:?} does not exist"));
        };
        *slot = Some(metadata.validate(index, grad, format_error)?);
    }
    Ok(())
}

/// Calls the hooks of the tensors to which the gradients belong.
///
/// The hooks of a tensor come in the order in which they were registered. `retain_grad` comes last,
/// whenever it was called, and so keeps what the hooks made of the gradient.
fn call_tensor_pre_hooks(node: &dyn Node, grads: &mut VariableList) -> Result<()> {
    for hook in node.tensor_pre_hooks() {
        hook.call(grads)?;
    }
    for hook in node.base().retains_grad_hooks() {
        hook.call(grads)?;
    }
    Ok(())
}

impl GraphTask {
    fn call_function(
        &self,
        node: &Arc<dyn Node>,
        mut inputs: VariableList,
    ) -> Result<VariableList> {
        call_tensor_pre_hooks(&**node, &mut inputs)?;
        let callbacks = node.base().callbacks.get();
        if let Some(hooks) = callbacks {
            hooks.pre(&mut inputs)?;
        }
        let original = callbacks.filter(|h| h.has_post()).map(|_| inputs.clone());
        if !self.keep_graph {
            node.will_release_variables();
        }
        let mut outputs = node.clone().apply(inputs)?;
        if let (Some(hooks), Some(original)) = (callbacks, original) {
            hooks.post(&mut outputs, &original)?;
        }
        let edges = node.base().next_edges();
        validate_outputs(edges.iter().map(Option::as_ref), &mut outputs, &|message| {
            torch_error!(Runtime, "Function {} returned an {message}", node.name())
        })?;
        Ok(outputs)
    }

    fn evaluate_function(&mut self, node: Arc<dyn Node>, inputs: InputBuffer) -> Result<()> {
        let mut inputs = inputs.variables();
        if let Some(exec_info) = &self.current.exec_info {
            let info = exec_info.borrow().get(&NodeId::of(&node)).cloned().unwrap_or_default();
            // If the node runs, `call_function` calls the hooks.
            if !info.needed {
                call_tensor_pre_hooks(&*node, &mut inputs)?;
            }
            for capture in &info.captures {
                self.captured[capture.output_index].clone_from(&inputs[capture.input_nr]);
            }
            if !info.needed {
                return Ok(());
            }
        }

        let outputs = self.call_function(&node, inputs).and_then(|outputs|{
            if crate::anomaly_mode::is_anomaly_enabled() && crate::anomaly_mode::is_anomaly_check_nan_enabled(){
                let _guard=crate::no_grad();
                for (i,value) in outputs.iter().enumerate(){
                    if let Some(t)=value && t.try_isnan()?.try_any()?.try_item()?.to::<bool>()?{
                        return Err(torch_error!(Runtime,"Function '{}' returned nan values in its {i}th output.",node.name()));
                    }
                }
            }
            Ok(outputs)
        }).inspect_err(|_|{
            if crate::anomaly_mode::is_anomaly_enabled(){
                let trace=node.base().trace.as_deref().unwrap_or("No forward pass information available.");
                torch2rust_c10::torch_warn!("Error detected in {}. Traceback of forward call that caused the error:\n{trace}",node.name());
            }
        })?;
        if !self.keep_graph {
            node.release_variables();
        }
        for (edge, output) in node.base().next_edges().iter().zip(outputs) {
            let Some(edge) = edge else { continue };
            let id = NodeId::of(&edge.function);
            let waiting = self.waiting.get_mut(&id).filter(|waiting| waiting.dependencies > 0);
            let Some(waiting) = waiting else {
                let name = edge.function.name();
                return Err(torch_error!(Runtime, "dependency not found for {name}"));
            };
            waiting.dependencies -= 1;
            if let Some(exec_info) = &self.current.exec_info
                && !exec_info.borrow().get(&id).is_some_and(ExecInfo::should_execute)
            {
                continue;
            }
            let num_inputs = edge.function.base().num_inputs();
            let buffer = waiting.inputs.get_or_insert_with(|| InputBuffer::new(num_inputs));
            buffer.add(edge.input_nr as usize, output)?;
            if waiting.dependencies == 0 {
                let buffer = waiting.inputs.take();
                torch_internal_assert!(buffer.is_some());
                self.ready.push(edge.function.clone(), buffer.unwrap_or(InputBuffer::new(0)));
            }
        }
        Ok(())
    }
}
