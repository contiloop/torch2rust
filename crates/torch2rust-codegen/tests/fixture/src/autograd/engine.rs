// SPDX-License-Identifier: BSD-3-Clause

//! A backward pass over the graph on one thread (`torch/csrc/autograd/engine.cpp`).

use super::function::{Edge, Node, VariableList};
use super::variable::gradient_edge;
use crate::aten::ops;
use crate::aten::tensor::Tensor;
use std::collections::HashMap;
use std::sync::Arc;
use torch2rust_c10::{Result, Scalar, torch_error};

/// Computes the gradients of the leaves behind `root`, starting with `grad`.
pub fn backward(root: &Tensor, grad: Tensor, retain_graph: bool) -> Result<()> {
    let edge = gradient_edge(root)
        .ok_or_else(|| torch_error!(Runtime, "element 0 does not require grad"))?;
    let mut dependencies = HashMap::new();
    count_dependencies(&edge.node, &mut dependencies);
    let mut pending: HashMap<*const (), VariableList> = HashMap::new();
    let mut ready = vec![edge.node.clone()];
    add(&mut pending, &edge, Some(grad))?;
    while let Some(node) = ready.pop() {
        let grads = pending.remove(&address(&node)).expect("a ready node has its gradients");
        if !retain_graph {
            node.will_release_variables();
        }
        let results = node.clone().apply(grads)?;
        if !retain_graph {
            node.release_variables();
        }
        for (edge, grad) in node.base().next_edges().iter().zip(results) {
            let Some(edge) = edge else { continue };
            add(&mut pending, edge, grad)?;
            let left = dependencies.get_mut(&address(&edge.node)).expect("it was counted");
            *left -= 1;
            if *left == 0 {
                ready.push(edge.node.clone());
            }
        }
    }
    Ok(())
}

fn address(node: &Arc<dyn Node>) -> *const () {
    Arc::as_ptr(node).cast()
}

fn count_dependencies(node: &Arc<dyn Node>, dependencies: &mut HashMap<*const (), usize>) {
    for edge in node.base().next_edges().iter().flatten() {
        let count = dependencies.entry(address(&edge.node)).or_insert(0);
        *count += 1;
        if *count == 1 {
            count_dependencies(&edge.node, dependencies);
        }
    }
}

fn add(
    pending: &mut HashMap<*const (), VariableList>,
    edge: &Edge,
    grad: Option<Tensor>,
) -> Result<()> {
    let count = edge.node.base().num_inputs();
    let slot =
        &mut pending.entry(address(&edge.node)).or_insert_with(|| vec![None; count])[edge.input_nr];
    *slot = match (slot.take(), grad) {
        (Some(a), Some(b)) => Some(ops::add::call(&a, &b, Scalar::Long(1))?),
        (a, b) => a.or(b),
    };
    Ok(())
}
