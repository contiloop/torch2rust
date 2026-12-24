// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/saved_variable.h (missing: hooks, forward gradients)
//   partial torch/csrc/autograd/saved_variable.cpp (missing: hooks, forward gradients)

//! Tensors that a node keeps for the backward pass.

use crate::edge::Edge;
use crate::function::{Node, release_node};
use crate::variable::{self, gradient_edge, is_leaf, set_gradient_edge, view_info};
use std::sync::{Arc, Weak};
use torch2rust_aten::Tensor;
use torch2rust_c10::{Error, GradMode, Result, torch_check, torch_error, torch_internal_assert};

/// A tensor with the version that it had when it was saved. The default stands for an undefined
/// tensor.
///
/// Except for a leaf that wants a gradient, this is not the tensor itself but another one that shares
/// its memory and version, next to the history that the tensor had at that moment. The original saves
/// the inputs of an operator themselves. If such a tensor is changed in place later and its new value
/// depends on the operator, it owns the node that owns it, and neither is ever freed.
#[derive(Default)]
pub struct SavedVariable {
    data: Option<Tensor>,
    version: u32,
    history: History,
    is_defined: bool,
}

/// How to connect the saved tensor with the graph again.
#[derive(Default)]
enum History {
    /// It has none, or `data` is the tensor itself.
    #[default]
    None,
    Input(Edge),
    /// It is an output of the node that saves it, which passes itself to `unpack`.
    Output {
        output_nr: u32,
    },
    /// The same for a view that was changed in place, whose function is another one.
    ViewOutput(Weak<dyn Node>),
}

impl SavedVariable {
    /// Saves an input of an operator, or an output that got its history already.
    pub fn new(tensor: Option<&Tensor>, is_output: bool) -> Result<SavedVariable> {
        let Some(tensor) = tensor else { return Ok(SavedVariable::default()) };
        let history = if is_leaf(tensor) && view_info(tensor).is_none() {
            History::None
        } else if is_output {
            History::Output { output_nr: variable::output_nr(tensor) }
        } else {
            gradient_edge(tensor)?.map_or(History::None, History::Input)
        };
        SavedVariable::with_history(tensor, history)
    }

    /// Saves the result of an operator that changed its argument.
    pub fn new_inplace_output(tensor: &Tensor) -> Result<SavedVariable> {
        if view_info(tensor).is_none() {
            return SavedVariable::new(Some(tensor), true);
        }
        let grad_fn = variable::grad_fn(tensor)?;
        torch_internal_assert!(grad_fn.is_some());
        let history =
            grad_fn.map_or(History::None, |node| History::ViewOutput(Arc::downgrade(&node)));
        SavedVariable::with_history(tensor, history)
    }

    fn with_history(tensor: &Tensor, history: History) -> Result<SavedVariable> {
        let tensor_impl = tensor.as_impl();
        torch_check!(
            !tensor_impl.is_inference(),
            "Inference tensors cannot be saved for backward. Please do not use Tensors created in \
             inference mode in computation tracked by autograd. To work around this, you can make a \
             clone to get a normal tensor and use it in autograd, or use `no_grad()` instead of \
             `inference_mode()`."
        );
        let is_kept = matches!(history, History::None) && tensor.requires_grad();
        let data = if is_kept {
            tensor.shallow_clone()
        } else {
            let copy = tensor_impl.shallow_copy_and_detach(tensor_impl.version_counter());
            Tensor::from_impl(Arc::new(copy))
        };
        let version = data.as_impl().current_version()?;
        Ok(SavedVariable { data: Some(data), version, history, is_defined: true })
    }

    /// The tensor, unless it changed. `node` is the node that saved it, if it is one of its outputs.
    pub fn unpack(&self, node: Option<&Arc<dyn Node>>) -> Result<Option<Tensor>> {
        if !self.is_defined {
            return Ok(None);
        }
        let data = self.data.as_ref().ok_or_else(|| {
            torch_error!(
                Runtime,
                "Trying to backward through the graph a second time (or directly access saved \
                 tensors after they have already been freed). Saved intermediate values of the graph \
                 are freed when you call backward() or grad(). Specify retain_graph=true if you \
                 need to backward through the graph a second time or if you need to access saved \
                 tensors after calling backward."
            )
        })?;
        let current = data.as_impl().current_version()?;
        if current != self.version {
            return Err(self.changed(data, current, node));
        }
        // Only the graph of a second derivative needs the history.
        if matches!(self.history, History::None) || !GradMode::is_enabled() {
            return Ok(Some(data.shallow_clone()));
        }
        let Some(edge) = self.edge(node) else {
            return Err(torch_error!(Runtime, "No grad_fn for non-leaf saved tensor"));
        };
        let version = data.as_impl().version_counter();
        let variable = Tensor::from_impl(Arc::new(data.as_impl().shallow_copy_and_detach(version)));
        set_gradient_edge(&variable, edge)?;
        Ok(Some(variable))
    }

    fn edge(&self, node: Option<&Arc<dyn Node>>) -> Option<Edge> {
        match &self.history {
            History::None => None,
            History::Input(edge) => Some(edge.clone()),
            History::Output { output_nr } => Some(Edge::new(node?.clone(), *output_nr)),
            // The view may have got yet another function meanwhile.
            History::ViewOutput(grad_fn) => {
                let grad_fn = grad_fn.upgrade().or_else(|| node.cloned())?;
                Some(Edge::new(grad_fn, 0))
            }
        }
    }

    #[cold]
    fn changed(&self, data: &Tensor, current: u32, node: Option<&Arc<dyn Node>>) -> Error {
        let edge = self.edge(node);
        let origin = edge.map_or(String::new(), |edge| {
            format!(", which is output {} of {},", edge.input_nr, edge.function.name())
        });
        torch_error!(
            Runtime,
            "one of the variables needed for gradient computation has been modified by an inplace \
             operation: [{} {:?}]{origin} is at version {current}; expected version {} instead.",
            data.dtype(),
            data.sizes(),
            self.version
        )
    }

    /// Gives back the memory. From now on `unpack` fails, unless the tensor was undefined.
    pub fn reset_data(&mut self) {
        self.data = None;
        self.release_history();
    }

    fn release_history(&mut self) {
        if let History::Input(edge) = std::mem::take(&mut self.history) {
            release_node(edge.function);
        }
    }
}

impl Drop for SavedVariable {
    fn drop(&mut self) {
        self.release_history();
    }
}

/// A list of tensors, some of which may be missing.
#[derive(Default)]
pub struct SavedVariableList(Vec<SavedVariable>);

impl SavedVariableList {
    pub fn new<'a>(
        tensors: impl IntoIterator<Item = Option<&'a Tensor>>,
        is_output: bool,
    ) -> Result<SavedVariableList> {
        let save = |tensor| SavedVariable::new(tensor, is_output);
        tensors.into_iter().map(save).collect::<Result<_>>().map(SavedVariableList)
    }

    pub fn unpack(&self, node: Option<&Arc<dyn Node>>) -> Result<Vec<Option<Tensor>>> {
        self.0.iter().map(|saved| saved.unpack(node)).collect()
    }

    pub fn reset_data(&mut self) {
        self.0.iter_mut().for_each(SavedVariable::reset_data);
    }
}
