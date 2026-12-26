// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/custom_function.h (missing: compiled autograd, vmap)
//   partial torch/csrc/autograd/custom_function.cpp (missing: compiled autograd, vmap)

//! User-defined nodes. One instance of the function belongs to one call.
//! A callback can enter the engine again. Only a snapshot of the saved values
//! crosses the boundary, never a guard of the mutex protecting them.

use crate::functions::utils::{compute_requires_grad, is_differentiable_type};
use crate::variable_type_utils::{check_inplace, collect_next_edges, increment_version};
use crate::{Edge, Node, NodeBase, SavedVariable, VariableList, forward_ad, variable};
use parking_lot::Mutex;
use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_c10::{Result, torch_check, torch_error};

/// A missing slot denotes a non-tensor argument, a non-tensor output or an undefined gradient.
pub trait Function: std::any::Any + Send + Sync {
    fn forward(&self, ctx: &mut FunctionCtx, inputs: &VariableList) -> Result<VariableList>;
    fn setup_context(
        &self,
        _ctx: &mut FunctionCtx,
        _inputs: &VariableList,
        _outputs: &VariableList,
    ) -> Result<()> {
        Ok(())
    }
    fn backward(&self, ctx: &FunctionCtx, grads: VariableList) -> Result<VariableList>;
    fn jvp(&self, _ctx: &FunctionCtx, _tangents: VariableList) -> Result<VariableList> {
        Err(torch_error!(
            NotImplemented,
            "You must implement the jvp function for custom autograd.Function to use it with forward mode AD."
        ))
    }
    fn once_differentiable(&self) -> bool {
        false
    }
}

#[derive(Default)]
pub struct FunctionCtx {
    pub needs_input_grad: Vec<bool>,
    saved: VariableList,
    forward: VariableList,
    dirty: Vec<Tensor>,
    non_differentiable: Vec<Tensor>,
    no_materialize: bool,
}

impl FunctionCtx {
    pub fn save_for_backward(&mut self, values: VariableList) {
        self.saved = values;
    }
    pub fn save_for_forward(&mut self, values: VariableList) {
        self.forward = values;
    }
    pub fn mark_dirty(&mut self, inputs: &[Tensor]) {
        self.dirty = inputs.to_vec();
    }
    pub fn mark_non_differentiable(&mut self, outputs: &[Tensor]) {
        self.non_differentiable = outputs.to_vec();
    }
    pub fn set_materialize_grads(&mut self, value: bool) {
        self.no_materialize = !value;
    }
    pub fn saved_tensors(&self) -> &[Option<Tensor>] {
        &self.saved
    }
}

struct CustomNode {
    base: NodeBase,
    function: Arc<dyn Function>,
    needs: Vec<bool>,
    tensor_inputs: Vec<bool>,
    materialize: bool,
    saved: Mutex<Option<Arc<Vec<SavedVariable>>>>,
}
/// A language binding can visit references held only by this output.
pub fn exclusive_function(tensor: &Tensor) -> Option<Arc<dyn Function>> {
    let node = variable::exclusive_node(tensor)?;
    let custom = (&*node as &dyn std::any::Any).downcast_ref::<CustomNode>()?;
    (Arc::strong_count(&custom.function) == 1).then(|| custom.function.clone())
}
impl Node for CustomNode {
    fn base(&self) -> &NodeBase {
        &self.base
    }
    fn name(&self) -> &'static str {
        "CustomFunctionBackward"
    }
    fn release_variables(&self) {
        let old = self.saved.lock().take();
        drop(old);
    }
    fn apply(self: Arc<Self>, mut grads: VariableList) -> Result<VariableList> {
        let vars=self.saved.lock().clone().ok_or_else(||torch_error!(Runtime,"Trying to backward through the graph a second time after saved tensors have already been freed"))?;
        let owner: Arc<dyn Node> = self.clone();
        let saved = vars.iter().map(|v| v.unpack(Some(&owner))).collect::<Result<_>>()?;
        let ctx = FunctionCtx { needs_input_grad: self.needs.clone(), saved, ..Default::default() };
        if self.materialize {
            for (g, m) in grads.iter_mut().zip(self.base.input_metadata()) {
                if g.is_none()
                    && let Some(m) = m
                {
                    *g = Some(m.zeros_like()?);
                }
            }
        }
        let once = self.function.once_differentiable();
        let delayed = once && compute_requires_grad(grads.iter().map(Option::as_ref));
        let mut outputs = {
            let _guard = once.then(crate::no_grad);
            self.function.backward(&ctx, grads)?
        };
        let count = self.needs.len();
        if outputs.len() > count && outputs[count..].iter().all(Option::is_none) {
            outputs.truncate(count);
        }
        torch_check!(
            outputs.len() == count,
            "function returned an incorrect number of gradients (expected {count}, got {})",
            outputs.len()
        );
        for (i, (t, g)) in self.tensor_inputs.iter().zip(&outputs).enumerate() {
            torch_check!(
                *t || g.is_none(),
                "function returned a gradient different than None at position {}, but the corresponding forward input was not a Variable",
                i + 1
            );
        }
        if delayed {
            for t in outputs.iter_mut().flatten() {
                *t = t.try_detach()?;
            }
            let err: Arc<dyn Node> = Arc::new(DelayedError(NodeBase::new(Default::default())));
            crate::set_history(outputs.iter().map(Option::as_ref), &err)?;
        }
        Ok(outputs)
    }
}

struct DelayedError(NodeBase);
impl Node for DelayedError {
    fn base(&self) -> &NodeBase {
        &self.0
    }
    fn name(&self) -> &'static str {
        "Error"
    }
    fn apply(self: Arc<Self>, _: VariableList) -> Result<VariableList> {
        Err(torch_error!(
            Runtime,
            "trying to differentiate twice a function that was marked with @once_differentiable"
        ))
    }
}

fn contains(values: &[Tensor], t: &Tensor) -> bool {
    values.iter().any(|x| x.is_same(t))
}

/// Run a user-defined operation. Store non-tensor arguments on the function instance.
pub fn try_apply(function: Arc<dyn Function>, inputs: VariableList) -> Result<VariableList> {
    let args = || inputs.iter().map(Option::as_ref);
    let record = compute_requires_grad(args());
    let dual = forward_ad::any(args());
    let edges = if record { collect_next_edges(args())? } else { Default::default() };
    let mut ctx = FunctionCtx {
        needs_input_grad: args().map(|x| x.is_some_and(Tensor::requires_grad)).collect(),
        ..Default::default()
    };
    let mut outputs = {
        let _reverse = crate::no_grad();
        let _forward = forward_ad::disable();
        let results = function.forward(&mut ctx, &inputs)?;
        function.setup_context(&mut ctx, &inputs, &results)?;
        results
    };
    for t in &ctx.dirty {
        torch_check!(
            outputs.iter().flatten().any(|o| o.is_same(t)),
            "Some elements marked as dirty during the forward method were not returned as output."
        );
        check_inplace(t, record)?;
        increment_version(t)?;
    }
    let mut differentiable = Vec::new();
    let mut dirty = Vec::new();
    for output in &mut outputs {
        let Some(t) = output else {
            differentiable.push(false);
            dirty.push(false);
            continue;
        };
        let changed = contains(&ctx.dirty, t);
        let diff = is_differentiable_type(t.dtype()) && !contains(&ctx.non_differentiable, t);
        differentiable.push(diff);
        dirty.push(changed);
        if !changed && inputs.iter().flatten().any(|x| x.is_same(t)) {
            let _reverse = crate::no_grad();
            let _forward = forward_ad::disable();
            *t = t.try_alias()?;
        }
        if !diff && t.requires_grad() {
            *t = t.try_detach()?;
        }
    }
    let node = record.then(|| {
        Arc::new(CustomNode {
            base: NodeBase::new(edges),
            function: function.clone(),
            needs: ctx.needs_input_grad.clone(),
            tensor_inputs: inputs.iter().map(Option::is_some).collect(),
            materialize: !ctx.no_materialize,
            saved: Mutex::new(None),
        })
    });
    if let Some(node) = &node {
        node.base.set_input_metadata(outputs.iter().map(Option::as_ref));
        for (i, t) in outputs.iter().enumerate() {
            if let Some(t) = t
                && differentiable[i]
            {
                let edge = Edge::new(node.clone(), i as u32);
                if dirty[i] {
                    variable::rebase_history(t, edge)?;
                } else {
                    variable::set_gradient_edge(t, edge)?;
                }
            }
        }
    }
    if dual {
        let _guard = forward_ad::disable();
        let mut tangents = Vec::new();
        for x in args() {
            tangents.push(match x {
                Some(x) if !ctx.no_materialize && is_differentiable_type(x.dtype()) => {
                    Some(forward_ad::tangent_or_zero(x)?)
                }
                Some(x) => forward_ad::get(x)?,
                None => None,
            });
        }
        let jctx = FunctionCtx {
            saved: ctx.forward,
            needs_input_grad: ctx.needs_input_grad,
            ..Default::default()
        };
        let values = function.jvp(&jctx, tangents)?;
        torch_check!(
            values.len() == outputs.len(),
            "Function returned an invalid number of forward gradients"
        );
        for (i, (output, value)) in outputs.iter().zip(values).enumerate() {
            if let Some(v) = value {
                torch_check!(
                    differentiable[i],
                    "Function's jvp returned a gradient for a non-differentiable output"
                );
                if let Some(t) = output {
                    forward_ad::set(t, v, dirty[i])?;
                }
            }
        }
    }
    if let Some(node) = node {
        let saved = ctx
            .saved
            .iter()
            .map(|x| {
                let output =
                    x.as_ref().is_some_and(|x| outputs.iter().flatten().any(|y| x.is_same(y)));
                SavedVariable::new(x.as_ref(), output)
            })
            .collect::<Result<Vec<_>>>()?;
        *node.saved.lock() = Some(Arc::new(saved));
    }
    Ok(outputs)
}

#[track_caller]
pub fn apply(function: Arc<dyn Function>, inputs: VariableList) -> VariableList {
    try_apply(function, inputs).unwrap_or_else(|e| panic!("{e}"))
}
