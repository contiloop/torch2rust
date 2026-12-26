// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/saved_variable.h (missing: hooks)
//   partial torch/csrc/autograd/saved_variable.cpp (missing: hooks)

//! Tensors that a node keeps for the backward pass.

use crate::edge::Edge;
use crate::forward_ad;
use crate::function::{Node, release_node};
use crate::functions::accumulate_grad::AccumulateGrad;
use crate::variable::{self, gradient_edge, is_leaf, set_gradient_edge, view_info};
use std::any::Any;
use std::sync::{Arc, Weak};
use torch2rust_aten::Tensor;
use torch2rust_c10::{Error, GradMode, Result, torch_check, torch_error, torch_internal_assert};

/// A tensor with the version that it had when it was saved. The default stands for an undefined
/// tensor.
///
/// The node never owns the tensor itself, only another one with the same memory and version, next to
/// the history that the tensor had at that moment. The original often saves the tensor itself. If that
/// is changed in place later and its new value depends on the operator, it owns the node that owns it,
/// and neither is ever freed.
#[derive(Clone, Default)]
pub struct SavedVariable {
    data: Option<Tensor>,
    unpack_hook: Option<crate::saved_variable_hooks::Unpack>,
    tangent: Option<forward_ad::Slot>,
    version: u32,
    history: History,
    is_defined: bool,
}

/// A tensor without a history that shares the memory and the version.
fn copy_of(tensor: &Tensor) -> Tensor {
    let tensor = tensor.as_impl();
    Tensor::from_impl(Arc::new(tensor.shallow_copy_and_detach(tensor.version_counter())))
}

/// How to connect the saved tensor with the graph again.
#[derive(Clone, Default)]
enum History {
    #[default]
    None,
    /// The tensor says that it wants a gradient, but none can reach it. This is a view that was made
    /// without recording and whose base wants a gradient.
    LeadsNowhere,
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
        if is_output && !is_leaf(tensor) {
            let history = History::Output { output_nr: variable::output_nr(tensor) };
            return SavedVariable::with_history(tensor, history, copy_of);
        }
        let history = if tensor.requires_grad() {
            gradient_edge(tensor)?.map_or(History::LeadsNowhere, History::Input)
        } else {
            History::None
        };
        SavedVariable::with_history(tensor, history, variable::saved_input)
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
        SavedVariable::with_history(tensor, history, copy_of)
    }

    fn with_history(
        tensor: &Tensor,
        history: History,
        save: fn(&Tensor) -> Tensor,
    ) -> Result<SavedVariable> {
        torch_check!(
            !tensor.as_impl().is_inference(),
            "Inference tensors cannot be saved for backward. Please do not use Tensors created in \
             inference mode in computation tracked by autograd. To work around this, you can make a \
             clone to get a normal tensor and use it in autograd, or use `no_grad()` instead of \
             `inference_mode()`."
        );
        let version = tensor.as_impl().current_version()?;
        let tangent = forward_ad::save(tensor)?;
        let unpack_hook = crate::saved_variable_hooks::pack(tensor)?;
        let data = unpack_hook.is_none().then(|| save(tensor));
        Ok(SavedVariable { data, unpack_hook, tangent, version, history, is_defined: true })
    }

    /// The tensor, unless it changed. `node` is the node that saved it, if it is one of its outputs.
    pub fn unpack(&self, node: Option<&Arc<dyn Node>>) -> Result<Option<Tensor>> {
        if !self.is_defined {
            return Ok(None);
        }
        let unpacked = self.unpack_hook.as_ref().map(|hook| hook()).transpose()?;
        let data = self.data.as_ref().or(unpacked.as_ref()).ok_or_else(|| {
            torch_error!(
                Runtime,
                "Trying to backward through the graph a second time (or directly access saved \
                 tensors after they have already been freed). Saved intermediate values of the graph \
                 are freed when you call backward() or grad(). Specify retain_graph=true if you \
                 need to backward through the graph a second time or if you need to access saved \
                 tensors after calling backward."
            )
        })?;
        torch_check!(
            unpacked.is_some()
                || !(matches!(self.history, History::Input(_))
                    && variable::is_input_detached(data)),
            "Trying to use a saved tensor that has been detached in-place, i.e. with .detach_(). This \
             is not supported, please use out-of-place `.detach()` instead"
        );
        let current = data.as_impl().current_version()?;
        if unpacked.is_none() && current != self.version {
            return Err(self.changed(data, current, node));
        }
        let tangent =
            self.tangent.as_ref().and_then(|slot| slot.lock().as_ref().map(Tensor::shallow_clone));
        let restored = || -> Result<Tensor> {
            let value = copy_of(data);
            if let Some(t) = tangent {
                forward_ad::set(&value, t, false)?;
            }
            Ok(value)
        };
        // Only the graph of a second derivative needs the history.
        if matches!(self.history, History::None) || !GradMode::is_enabled() {
            return Ok(Some(if self.tangent.is_some() {
                restored()?
            } else {
                data.shallow_clone()
            }));
        }
        if unpacked.is_none()
            && let Some(leaf) = self.leaf()
        {
            return Ok(Some(leaf));
        }
        let variable = restored()?;
        if matches!(self.history, History::LeadsNowhere) {
            variable.as_impl().set_requires_grad(true)?;
            return Ok(Some(variable));
        }
        let Some(edge) = self.edge(node) else {
            return Err(torch_error!(Runtime, "No grad_fn for non-leaf saved tensor"));
        };
        set_gradient_edge(&variable, edge)?;
        Ok(Some(variable))
    }

    /// The tensor itself, if it is a leaf. It says best whether it still wants a gradient. The node
    /// that accumulates its gradient keeps it.
    fn leaf(&self) -> Option<Tensor> {
        let History::Input(Edge { function, .. }) = &self.history else { return None };
        let function: &dyn Any = &**function;
        function.downcast_ref::<AccumulateGrad>()?.variable()
    }

    fn edge(&self, node: Option<&Arc<dyn Node>>) -> Option<Edge> {
        match &self.history {
            History::None | History::LeadsNowhere => None,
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
        self.unpack_hook = None;
        self.tangent = None;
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
#[derive(Clone, Default)]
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
