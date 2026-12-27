// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/variable.h (missing: names, grad_dtype, post_acc_grad_hooks, IN_CUSTOM_FUNCTION, reverse view functions, make_variable)
//   partial torch/csrc/autograd/variable.cpp (missing: names, grad_dtype, post_acc_grad_hooks, IN_CUSTOM_FUNCTION, reverse view functions, basic_autograd_not_implemented_fallback)
//   merged  torch/csrc/autograd/utils/error_messages.h

//! What autograd attaches to a tensor, and views that are changed in place.
//!
//! # Views
//!
//! The original explains the rules in `variable.h`, in the notes "View + Inplace update for base
//! tensor" and "View + Inplace update for view tensor". In short: a view knows its base, which is
//! never a view itself. A change of the view in place becomes a node [`CopySlices`] in the history of
//! the base. The view compares versions to notice that it or its base has changed since its own
//! history was made, and then makes a new one that starts from the base.
//!
//! # Memory
//!
//! A tensor owns its history. A node owns the nodes behind it, and an [`AccumulateGrad`] owns its leaf,
//! which only has a weak reference back. Nothing in the graph owns a tensor that comes later, so the
//! graph disappears with the last tensor that was computed by it.
//! The exception is the one of the original: after `backward` with `create_graph`, the `grad` of a
//! leaf has a history that leads to the leaf. Set the gradient to `None` to break that circle, or
//! use [`crate::autograd::grad`], which leaves nothing in the leaves.

use crate::autograd;
use crate::cpp_hook::{HooksList, RetainsGradHook, TensorPreHook};
use crate::edge::Edge;
use crate::function::{Node, NodeBase, release_node};
use crate::functions::accumulate_grad::AccumulateGrad;
use crate::functions::tensor::CopySlices;
use crate::functions::utils::is_differentiable_type;
use crate::generated::functions::AsStridedBackward0;
use parking_lot::Mutex;
use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use torch2rust_aten::{
    BackwardOpts, NodeRef, Tensor, TensorGeometry, TensorHook, VariableHooksInterface, ops,
};
use torch2rust_c10::{
    AutoGradMode, AutogradMetaFactory, AutogradMetaInterface, Error, Result, TensorImpl,
    VariableVersion, torch_check, torch_error, torch_internal_assert,
};

/// Repeats a view on another base.
pub type ViewFunc = Arc<dyn Fn(&Tensor) -> Result<Tensor> + Send + Sync>;

/// How a view came into being, which decides whether it can be changed in place while gradients are
/// recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreationMeta {
    Default,
    /// By an operator that returns several views, such as `split` or `unbind`.
    MultiOutputNode,
    NoGradMode,
    InferenceMode,
}

/// `propagate_creation_meta`: what a view of a view is.
fn propagate_creation_meta(previous: CreationMeta, new: CreationMeta) -> CreationMeta {
    if new == CreationMeta::Default || previous == CreationMeta::InferenceMode {
        previous
    } else {
        new
    }
}

/// Of what a tensor is a view (`DifferentiableViewMeta`).
pub struct ViewInfo {
    /// Never a view itself.
    pub base: Tensor,
    /// How to make the view from the base, where sizes and strides do not describe it.
    pub view_fn: Option<ViewFunc>,
    pub creation_meta: CreationMeta,
}

/// The function that makes a tensor with the sizes, strides and offset of this one.
fn view_func_matching(tensor: &Tensor) -> ViewFunc {
    let TensorGeometry { sizes, strides, storage_offset } = TensorGeometry::new(tensor);
    Arc::new(move |base| ops::as_strided::call(base, &sizes, &strides, Some(storage_offset)))
}

impl ViewInfo {
    /// Describes `tensor`, which is a view of `base`, itself described by `self`.
    fn chain(
        &self,
        base: &Tensor,
        tensor: &Tensor,
        view_fn: Option<ViewFunc>,
        creation_meta: CreationMeta,
    ) -> ViewInfo {
        let (first, second) = match (self.view_fn.clone(), view_fn) {
            (None, None) => (None, None),
            (Some(first), None) => (Some(first), Some(view_func_matching(tensor))),
            (first, Some(second)) => {
                (Some(first.unwrap_or_else(|| view_func_matching(base))), Some(second))
            }
        };
        let view_fn = first.zip(second).map(|(first, second)| -> ViewFunc {
            Arc::new(move |base: &Tensor| second(&first(base)?))
        });
        let creation_meta = propagate_creation_meta(self.creation_meta, creation_meta);
        ViewInfo { base: self.base.shallow_clone(), view_fn, creation_meta }
    }
}

/// Receives the leaf after its gradient has been accumulated.
pub trait PostAccumulateHook: Any + Send + Sync {
    fn call(&self, leaf: &Tensor) -> Result<()>;
}

/// The history and the gradient of a tensor.
///
/// What operators ask of every argument is atomic; the rest is behind a lock, which is held only
/// inside the functions of this file. While the lock of a view is held, that of its base may be
/// taken, but never the other way round.
pub struct AutogradMeta {
    pub post_accumulate: std::sync::OnceLock<Arc<dyn PostAccumulateHook>>,
    pub(crate) forward: std::sync::OnceLock<crate::forward_ad::Slot>,
    pub(crate) zero_tangent: AtomicBool,
    pub(crate) forward_boundary: AtomicBool,
    /// Whether a leaf wants a gradient.
    requires_grad: AtomicBool,
    has_grad_fn: AtomicBool,
    state: Mutex<State>,
    /// Held while a gradient is added to `grad`.
    pub(crate) accumulating: Mutex<()>,
    view: Option<Box<ViewInfo>>,
}

#[derive(Default)]
struct State {
    grad: Option<Arc<TensorImpl>>,
    grad_fn: Option<Arc<dyn Node>>,
    output_nr: u32,
    /// The version of a view for which `grad_fn` is right.
    attr_version: u32,
    grad_accumulator: Weak<AccumulateGrad>,
    hooks: Option<Arc<HooksList>>,
    retains_grad: bool,
    /// What the nodes keep that saved this tensor as an input; see [`saved_input`].
    saved: Weak<TensorImpl>,
}

impl AutogradMeta {
    fn new(view: Option<ViewInfo>, grad_fn: Option<Edge>, attr_version: u32) -> AutogradMeta {
        let has_grad_fn = AtomicBool::new(grad_fn.is_some());
        let mut state = State { attr_version, ..State::default() };
        if let Some(Edge { function, input_nr }) = grad_fn {
            (state.grad_fn, state.output_nr) = (Some(function), input_nr);
        }
        AutogradMeta {
            post_accumulate: Default::default(),
            forward: Default::default(),
            zero_tangent: AtomicBool::new(false),
            forward_boundary: AtomicBool::new(false),
            requires_grad: AtomicBool::new(false),
            has_grad_fn,
            state: Mutex::new(state),
            accumulating: Mutex::new(()),
            view: view.map(Box::new),
        }
    }

    pub fn view(&self) -> Option<&ViewInfo> {
        self.view.as_deref()
    }

    /// Whether a node computed the tensor, as far as is known without looking at the base of a view.
    fn has_grad_fn(&self) -> bool {
        self.has_grad_fn.load(Ordering::Acquire)
    }

    /// Replaces the function and returns the old one. It may be the last reference to a graph, which
    /// should disappear after the lock.
    fn replace_grad_fn(
        &self,
        state: &mut State,
        grad_fn: Option<Arc<dyn Node>>,
        output_nr: u32,
    ) -> Option<Arc<dyn Node>> {
        self.has_grad_fn.store(grad_fn.is_some(), Ordering::Release);
        state.output_nr = output_nr;
        std::mem::replace(&mut state.grad_fn, grad_fn)
    }

    pub(crate) fn replace_grad(&self, grad: Option<Arc<TensorImpl>>) {
        // The old gradient can be the last reference to a graph, so it outlives the lock.
        let old = std::mem::replace(&mut self.state.lock().grad, grad);
        drop(old);
    }

    pub(crate) fn hooks(&self) -> Option<Arc<HooksList>> {
        self.state.lock().hooks.clone()
    }
}

impl AutogradMetaInterface for AutogradMeta {
    fn set_requires_grad(&self, requires_grad: bool, self_impl: &TensorImpl) -> Result<()> {
        torch_check!(
            !requires_grad || is_differentiable_type(self_impl.dtype()),
            "Only Tensors of floating point and complex dtype can require gradients"
        );
        self.requires_grad.store(requires_grad, Ordering::Release);
        Ok(())
    }

    fn requires_grad(&self) -> bool {
        self.requires_grad.load(Ordering::Acquire)
            || self.has_grad_fn()
            || self.view.as_ref().is_some_and(|view| view.base.requires_grad())
    }

    fn grad(&self) -> Option<Arc<TensorImpl>> {
        self.state.lock().grad.clone()
    }

    fn set_grad(&self, grad: Option<Arc<TensorImpl>>) {
        self.replace_grad(grad);
    }
}

impl Drop for AutogradMeta {
    fn drop(&mut self) {
        if let Some(grad_fn) = self.state.get_mut().grad_fn.take() {
            release_node(grad_fn);
        }
    }
}

pub(crate) struct ConcreteAutogradMetaFactory;

impl AutogradMetaFactory for ConcreteAutogradMetaFactory {
    fn make(&self) -> Arc<dyn AutogradMetaInterface> {
        Arc::new(AutogradMeta::new(None, None, 0))
    }
}

fn downcast(meta: &Arc<dyn AutogradMetaInterface>) -> &AutogradMeta {
    let meta: &dyn Any = &**meta;
    meta.downcast_ref().expect("only this crate makes the metadata of tensors")
}

/// The metadata of a tensor. Without any, it is a leaf that wants no gradient.
pub fn autograd_meta(tensor: &Tensor) -> Option<&AutogradMeta> {
    tensor.as_impl().autograd_meta().map(downcast)
}

/// The metadata of a tensor, made if there is none.
pub fn materialize_autograd_meta(tensor: &Tensor) -> &AutogradMeta {
    downcast(tensor.as_impl().autograd_meta_or_init(|| ConcreteAutogradMetaFactory.make()))
}

/// The base of a view and how it was made, or `None` for a tensor that is no view.
pub fn view_info(tensor: &Tensor) -> Option<&ViewInfo> {
    autograd_meta(tensor)?.view()
}

/// Obtain a temporary reference for a binding's garbage collector. If the
/// graph has another owner, the callback is reachable outside the cycle.
pub(crate) fn exclusive_node(tensor: &Tensor) -> Option<Arc<dyn Node>> {
    let state = autograd_meta(tensor)?.state.try_lock()?;
    state.grad_fn.as_ref().filter(|n| Arc::strong_count(n) == 1).cloned()
}

/// Whether the node that computed the tensor, and with it the hooks of the tensor, belongs to nothing
/// else. The garbage collector of a binding asks this about a tensor that nobody else has.
pub fn owns_history(tensor: &Tensor) -> bool {
    autograd_meta(tensor).is_none_or(|meta| {
        let state = meta.state.lock();
        state.grad_fn.as_ref().is_none_or(|grad_fn| Arc::strong_count(grad_fn) == 1)
    })
}

/// Whether the hook was registered since the tensor has its present value, and not removed.
pub fn has_hook(tensor: &Tensor, hook: &TensorHook) -> bool {
    let hooks = autograd_meta(tensor).and_then(AutogradMeta::hooks);
    hooks.is_some_and(|hooks| {
        hooks.lock().iter().flatten().any(|registered| Arc::ptr_eq(registered, hook))
    })
}

/// Removes every hook of the present value.
pub fn clear_hooks(tensor: &Tensor) {
    if let Some(hooks) = autograd_meta(tensor).and_then(AutogradMeta::hooks) {
        let removed: Vec<_> = hooks.lock().iter_mut().map(Option::take).collect();
        drop(removed);
    }
}

/// Whether nobody else has the tensor.
pub(crate) fn is_tensor_stealable(tensor: &Tensor) -> bool {
    Arc::strong_count(tensor.as_impl()) == 1
}

/// Makes `tensor` a view of `base` (`as_view`).
pub(crate) fn make_view(
    base: &Tensor,
    tensor: Tensor,
    view_fn: Option<ViewFunc>,
    creation_meta: CreationMeta,
) -> Result<Tensor> {
    torch_check!(
        !base.is_same(&tensor),
        "View operation returned a tensor that is the same as the input base tensor. This is no \
         longer allowed; you must explicitly create a new tensor (e.g., using .detach())."
    );
    let info = match view_info(base) {
        Some(info) => info.chain(base, &tensor, view_fn, creation_meta),
        None => ViewInfo { base: base.shallow_clone(), view_fn, creation_meta },
    };
    let meta = AutogradMeta::new(Some(info), None, tensor.as_impl().current_version()?);
    tensor.as_impl().set_autograd_meta(Arc::new(meta))?;
    Ok(tensor)
}

/// The node that computed the tensor and the number of its output, for a view that is up to date.
fn grad_fn_and_output_nr(tensor: &Tensor) -> Result<Option<(Arc<dyn Node>, u32)>> {
    let Some(meta) = autograd_meta(tensor) else { return Ok(None) };
    let known = |state: &State| state.grad_fn.clone().map(|grad_fn| (grad_fn, state.output_nr));
    let Some(view) = meta.view() else {
        return Ok(if meta.has_grad_fn() { known(&meta.state.lock()) } else { None });
    };
    let mut state = meta.state.lock();
    if state.grad_fn.is_none() && !view.base.requires_grad() {
        return Ok(None);
    }
    let current_version = tensor.as_impl().current_version()?;
    if state.attr_version == current_version {
        return Ok(known(&state));
    }
    // The base or another view of it was changed in place.
    handle_view_on_rebase(view.creation_meta, &state, true)?;
    torch_internal_assert!(state.output_nr == 0);
    let new_fn: Arc<dyn Node> = if let Some(view_fn) = &view.view_fn {
        // The engine can come here while gradients are disabled.
        let _grad_mode = AutoGradMode::new(true);
        let replayed = view_fn(&view.base)?;
        let new_fn = grad_fn(&replayed)?;
        new_fn.ok_or_else(|| torch_error!(Runtime, "a repeated view has no history"))?
    } else {
        let geometry = TensorGeometry::new(tensor);
        let base = NodeBase::new([gradient_edge(&view.base)?].into_iter().collect());
        base.set_input_metadata([Some(tensor)]);
        Arc::new(AsStridedBackward0 {
            base,
            self_geometry: TensorGeometry::new(&view.base),
            size: geometry.sizes,
            stride: geometry.strides,
            storage_offset: Some(geometry.storage_offset),
        })
    };
    let old_fn = meta.replace_grad_fn(&mut state, Some(new_fn.clone()), 0);
    state.attr_version = current_version;
    state.hooks = None;
    let retains_grad = state.retains_grad;
    drop(state);
    move_retains_grad_hook(retains_grad, old_fn.as_ref(), &new_fn, 0)?;
    Ok(Some((new_fn, 0)))
}

/// The node that computed the tensor, or `None` for a leaf.
///
/// Fails for a view that lost its history, because it or its base was changed in a way that autograd
/// cannot follow.
pub fn grad_fn(tensor: &Tensor) -> Result<Option<Arc<dyn Node>>> {
    Ok(grad_fn_and_output_nr(tensor)?.map(|(grad_fn, _)| grad_fn))
}

/// Whether no node computed the tensor. For a view this ignores changes that it has not noticed yet.
pub(crate) fn is_leaf(tensor: &Tensor) -> bool {
    !autograd_meta(tensor).is_some_and(AutogradMeta::has_grad_fn)
}

pub(crate) fn output_nr(tensor: &Tensor) -> u32 {
    autograd_meta(tensor).map_or(0, |meta| meta.state.lock().output_nr)
}

/// The node that accumulates the gradient of a leaf, if somebody still has it.
pub(crate) fn try_get_grad_accumulator(tensor: &Tensor) -> Option<Arc<AccumulateGrad>> {
    autograd_meta(tensor)?.state.lock().grad_accumulator.upgrade()
}

/// The node that accumulates the gradient of a leaf, or `None` if it wants none.
fn grad_accumulator(tensor: &Tensor) -> Option<Arc<AccumulateGrad>> {
    let meta = autograd_meta(tensor)?;
    if !meta.requires_grad.load(Ordering::Acquire) {
        return None;
    }
    let mut state = meta.state.lock();
    Some(state.grad_accumulator.upgrade().unwrap_or_else(|| {
        let accumulator = Arc::new(AccumulateGrad::new(tensor, state.hooks.clone()));
        state.grad_accumulator = Arc::downgrade(&accumulator);
        accumulator
    }))
}

/// Where the gradient of the tensor goes, or `None` if it needs none.
pub fn gradient_edge(tensor: &Tensor) -> Result<Option<Edge>> {
    if let Some((function, input_nr)) = grad_fn_and_output_nr(tensor)? {
        return Ok(Some(Edge::new(function, input_nr)));
    }
    Ok(grad_accumulator(tensor).map(|function| Edge::new(function, 0)))
}

/// Makes the edge the history of the tensor.
pub(crate) fn set_gradient_edge(tensor: &Tensor, edge: Edge) -> Result<()> {
    let tensor_impl = tensor.as_impl();
    if tensor_impl.autograd_meta().is_none() {
        let meta = AutogradMeta::new(None, Some(edge), 0);
        return tensor_impl.set_autograd_meta(Arc::new(meta));
    }
    let meta = materialize_autograd_meta(tensor);
    // Says that the function of a view is right for what the view is now.
    let version = if meta.view.is_some() { tensor_impl.current_version()? } else { 0 };
    let mut state = meta.state.lock();
    state.attr_version = version;
    let old_fn = meta.replace_grad_fn(&mut state, Some(edge.function), edge.input_nr);
    let accumulator = state.grad_accumulator.upgrade();
    drop(state);
    drop(old_fn);
    if let Some(accumulator) = accumulator {
        accumulator.let_go();
    }
    Ok(())
}

/// Takes care that a tensor with a new function does not lose `retain_grad`.
fn move_retains_grad_hook(
    retains_grad: bool,
    old_fn: Option<&Arc<dyn Node>>,
    new_fn: &Arc<dyn Node>,
    output_nr: u32,
) -> Result<()> {
    if !retains_grad {
        return Ok(());
    }
    let hook = old_fn.and_then(|old_fn| old_fn.base().pop_retains_grad_hook(output_nr));
    let Some(hook) = hook else {
        return Err(torch_error!(Runtime, "the gradient of the tensor is not retained"));
    };
    new_fn.base().add_retains_grad_hook(RetainsGradHook { output_nr, ..hook });
    Ok(())
}

/// The hooks that are registered from now on belong to the new function; the old one keeps its own.
fn update_tensor_hooks_on_new_gradfn(
    tensor: &Tensor,
    old_fn: Option<&Arc<dyn Node>>,
    new_fn: &Arc<dyn Node>,
) -> Result<()> {
    let meta = materialize_autograd_meta(tensor);
    let mut state = meta.state.lock();
    state.hooks = None;
    let (retains_grad, output_nr) = (state.retains_grad, state.output_nr);
    drop(state);
    move_retains_grad_hook(retains_grad, old_fn, new_fn, output_nr)
}

/// Makes a node the history of a tensor that its operator changed in place.
pub(crate) fn rebase_history(tensor: &Tensor, edge: Edge) -> Result<()> {
    let Some(view) = view_info(tensor) else {
        let old_fn = autograd_meta(tensor).and_then(|meta| meta.state.lock().grad_fn.clone());
        let new_fn = edge.function.clone();
        set_gradient_edge(tensor, edge)?;
        return update_tensor_hooks_on_new_gradfn(tensor, old_fn.as_ref(), &new_fn);
    };
    // `check_inplace` has made sure of the first two.
    torch_internal_assert!(view.creation_meta == CreationMeta::Default);
    torch_internal_assert!(edge.input_nr == 0);
    torch_check!(
        edge.function.base().num_inputs() == 1,
        "Functions which modify views in-place must return a single Variable"
    );
    let base = &view.base;
    let requires_grad = tensor.requires_grad();
    let geometry = TensorGeometry::new(tensor);
    let copy_slices: Arc<dyn Node> =
        Arc::new(CopySlices::new(base, geometry, view.view_fn.clone(), edge.function)?);
    if requires_grad {
        // Otherwise there are no hooks to move.
        update_tensor_hooks_on_new_gradfn(base, grad_fn(base)?.as_ref(), &copy_slices)?;
    }
    set_gradient_edge(base, Edge::new(copy_slices, 0))?;
    grad_fn(tensor)?; // Gives the view its new function.
    Ok(())
}

/// The tensor that a node keeps when it saves this one as an input.
///
/// It shares the memory and the version, but knows no history, so that no node owns a tensor whose
/// history may lead to the node. All nodes get the same one. That is how they notice what the
/// original shows them because it saves the tensor itself: other memory ([`Tensor::set_data`]) and
/// `detach_`.
pub(crate) fn saved_input(tensor: &Tensor) -> Tensor {
    let own = tensor.as_impl();
    let mut state = materialize_autograd_meta(tensor).state.lock();
    let looks_same = |saved: &Arc<TensorImpl>| {
        own.with_meta(|own| {
            saved.with_meta(|saved| {
                own.sizes() == saved.sizes()
                    && own.strides() == saved.strides()
                    && own.storage_offset() == saved.storage_offset()
            })
        })
    };
    // An operator such as `unsqueeze_` may have changed the shape since. The nodes that saved the old
    // one will fail because of the version.
    let saved = state.saved.upgrade().filter(looks_same).unwrap_or_else(|| {
        let copy = Arc::new(own.shallow_copy_and_detach(own.version_counter()));
        state.saved = Arc::downgrade(&copy);
        copy
    });
    Tensor::from_impl(saved)
}

/// Whether `detach_` was called for the tensor for which [`saved_input`] returned this one.
pub(crate) fn is_input_detached(saved: &Tensor) -> bool {
    saved.as_impl().autograd_meta().is_some()
}

/// Turns the tensor into a leaf that wants no gradient (`detach_`).
pub(crate) fn detach_in_place(tensor: &Tensor) -> Result<()> {
    let meta = materialize_autograd_meta(tensor);
    meta.set_requires_grad(false, tensor.as_impl())?;
    let mut state = meta.state.lock();
    let old_fn = meta.replace_grad_fn(&mut state, None, 0);
    let saved = std::mem::take(&mut state.saved).upgrade();
    drop(state);
    if let Some(saved) = saved.filter(|_| old_fn.is_some()) {
        // Otherwise it never has metadata, so this is the mark.
        saved.autograd_meta_or_init(|| ConcreteAutogradMetaFactory.make());
    }
    drop(old_fn);
    Ok(())
}

/// Fails when a view was made in a way that a change in place cannot be recorded for.
pub(crate) fn check_view_on_rebase(tensor: &Tensor, view: &ViewInfo) -> Result<()> {
    if view.creation_meta == CreationMeta::Default {
        return Ok(());
    }
    let meta = materialize_autograd_meta(tensor);
    handle_view_on_rebase(view.creation_meta, &meta.state.lock(), false)
}

fn handle_view_on_rebase(
    creation_meta: CreationMeta,
    state: &State,
    is_indirect: bool,
) -> Result<()> {
    if creation_meta == CreationMeta::Default {
        return Ok(());
    }
    Err(view_on_rebase_error(creation_meta, state, is_indirect))
}

#[cold]
fn view_on_rebase_error(creation_meta: CreationMeta, state: &State, is_indirect: bool) -> Error {
    let modified =
        if is_indirect { "its base or another view of its base has been" } else { "is being" };
    let output = state.grad_fn.as_ref().map(|grad_fn| (state.output_nr, grad_fn.name()));
    let ambiguous = |mode: &str| {
        format!(
            "Given that this use case is ambiguous and error-prone, it is forbidden. You can \
             clarify your code by moving both the view and the inplace either both inside the \
             {mode} block (if you don't want the inplace to be tracked) or both outside (if you \
             want the inplace to be tracked)."
        )
    };
    let in_mode = |mode: &str| match output {
        Some((number, name)) => {
            format!("Output {number} of {name} is a view of a view which was created in {mode}")
        }
        None => format!("A view was created in {mode}"),
    };
    match (creation_meta, output) {
        (CreationMeta::InferenceMode, _) => torch_error!(
            Runtime,
            "{} mode and {modified} modified inplace in normal mode. {}",
            in_mode("inference"),
            ambiguous("inference_mode")
        ),
        (CreationMeta::MultiOutputNode, Some((number, name))) => torch_error!(
            Runtime,
            "Output {number} of {name} is a view and {modified} modified inplace. This view is the \
             output of a function that returns multiple views. Such functions do not allow the \
             output views to be modified inplace. You should replace the inplace operation by an \
             out-of-place one."
        ),
        // A view without a function was made without recording, whatever made it.
        _ => torch_error!(
            Runtime,
            "{} mode and {modified} modified inplace with grad mode enabled. {}",
            in_mode("no_grad"),
            ambiguous("no_grad")
        ),
    }
}

/// A node as [`Tensor::grad_fn`] returns it.
///
/// ```
/// # use torch2rust_autograd::NodeHandle;
/// # use torch2rust_aten::Tensor;
/// # torch2rust_autograd::register();
/// # torch2rust_parity::reference::register();
/// let x = Tensor::from_slice(&[1f32], [1]).requires_grad_();
/// let grad_fn = (&x * &x).grad_fn().unwrap();
/// let node = grad_fn.downcast_ref::<NodeHandle>().unwrap().node();
/// assert_eq!(node.name(), "MulBackward0");
/// ```
pub struct NodeHandle(Arc<dyn Node>);

impl NodeHandle {
    pub fn node(&self) -> &Arc<dyn Node> {
        &self.0
    }
}

/// What the methods of [`Tensor`] need.
pub(crate) struct VariableHooks;

impl VariableHooksInterface for VariableHooks {
    fn has_forward_grad(&self, tensor: &Tensor) -> bool {
        crate::forward_ad::any([Some(tensor)])
    }

    fn variable_data(&self, tensor: &Tensor) -> Result<Tensor> {
        let copy = tensor.as_impl().shallow_copy_and_detach(VariableVersion::new(0));
        Ok(Tensor::from_impl(Arc::new(copy)))
    }

    fn set_data(&self, tensor: &Tensor, data: &Tensor) -> Result<()> {
        let old = tensor.meta();
        let new = data.meta();
        torch_check!(
            tensor.as_impl().has_compatible_shallow_copy_type(new.key_set()),
            "Attempted to call `variable.set_data(tensor)`, but `variable` and `tensor` have \
             incompatible tensor type."
        );
        torch_check!(
            !tensor.requires_grad() || is_differentiable_type(new.dtype()),
            "data set to a tensor that requires gradients must be floating point or complex dtype"
        );
        // An accumulator knows the type and the device that the gradient must have.
        if let Some(meta) = autograd_meta(tensor)
            && (old.dtype() != new.dtype() || old.device() != new.device())
        {
            meta.state.lock().grad_accumulator = Weak::new();
        }
        tensor.as_impl().shallow_copy_from(data.as_impl())?;
        let saved = autograd_meta(tensor).and_then(|meta| meta.state.lock().saved.upgrade());
        saved.map_or(Ok(()), |saved| saved.shallow_copy_from(data.as_impl()))
    }

    fn requires_grad_(&self, tensor: &Tensor, requires_grad: bool) -> Result<()> {
        torch_check!(
            requires_grad || is_leaf(tensor),
            "you can only change requires_grad flags of leaf variables. If you want to use a \
             computed variable in a subgraph that doesn't require differentiation use \
             var_no_grad = var.detach()."
        );
        tensor.as_impl().set_requires_grad(requires_grad)
    }

    fn backward(&self, tensor: &Tensor, opts: BackwardOpts) -> Result<()> {
        let BackwardOpts { gradient, retain_graph, create_graph, inputs } = opts;
        let grad_tensors = [gradient.map(Tensor::shallow_clone)];
        let opts = autograd::BackwardOpts {
            grad_tensors: Some(&grad_tensors),
            retain_graph,
            create_graph,
            inputs,
        };
        autograd::try_backward_opts(std::slice::from_ref(tensor), opts)
    }

    fn grad_fn(&self, tensor: &Tensor) -> Result<Option<NodeRef>> {
        Ok(grad_fn(tensor)?.map(|node| -> NodeRef { Arc::new(NodeHandle(node)) }))
    }

    fn grad_fn_name(&self, tensor: &Tensor) -> Result<Option<&'static str>> {
        Ok(grad_fn(tensor)?.map(|node| node.name()))
    }

    fn is_leaf(&self, tensor: &Tensor) -> bool {
        // As in Python, a view first looks whether its base has changed.
        grad_fn(tensor).map_or_else(|_| is_leaf(tensor), |grad_fn| grad_fn.is_none())
    }

    fn output_nr(&self, tensor: &Tensor) -> usize {
        output_nr(tensor) as usize
    }

    fn is_view(&self, tensor: &Tensor) -> bool {
        view_info(tensor).is_some()
    }

    fn base(&self, tensor: &Tensor) -> Result<Tensor> {
        let view = view_info(tensor)
            .ok_or_else(|| torch_error!(Runtime, "Can't get base of non-view Tensor"))?;
        Ok(view.base.shallow_clone())
    }

    fn retain_grad(&self, tensor: &Tensor) -> Result<()> {
        torch_check!(
            tensor.requires_grad(),
            "can't retain_grad on Tensor that has requires_grad=False"
        );
        // A leaf keeps its gradient anyway.
        if is_leaf(tensor) || self.retains_grad(tensor) {
            return Ok(());
        }
        let Some((grad_fn, output_nr)) = grad_fn_and_output_nr(tensor)? else { return Ok(()) };
        materialize_autograd_meta(tensor).state.lock().retains_grad = true;
        let hook = RetainsGradHook { tensor: Arc::downgrade(tensor.as_impl()), output_nr };
        grad_fn.base().add_retains_grad_hook(hook);
        Ok(())
    }

    fn retains_grad(&self, tensor: &Tensor) -> bool {
        autograd_meta(tensor).is_some_and(|meta| meta.state.lock().retains_grad)
    }

    fn register_hook(&self, tensor: &Tensor, hook: TensorHook) -> Result<usize> {
        torch_check!(
            tensor.requires_grad(),
            "cannot register a hook on a variable that doesn't require gradient"
        );
        let grad_fn = grad_fn_and_output_nr(tensor)?;
        let meta = materialize_autograd_meta(tensor);
        let mut state = meta.state.lock();
        if state.hooks.is_none() {
            let hooks = Arc::new(HooksList::default());
            state.hooks = Some(hooks.clone());
            // The node calls the hooks.
            if let Some((grad_fn, output_nr)) = grad_fn {
                grad_fn.base().add_tensor_pre_hook(TensorPreHook { hooks, output_nr });
            } else if let Some(accumulator) = state.grad_accumulator.upgrade() {
                accumulator.set_hooks(&hooks);
            }
        }
        let hooks = state.hooks.clone();
        drop(state);
        let mut hooks = hooks.as_ref().expect("they were just made").lock();
        hooks.push(Some(hook));
        Ok(hooks.len() - 1)
    }

    fn remove_hook(&self, tensor: &Tensor, id: usize) -> Result<()> {
        let hooks = autograd_meta(tensor).and_then(|meta| meta.state.lock().hooks.clone());
        let removed = hooks.and_then(|hooks| hooks.lock().get_mut(id).map(Option::take));
        torch_check!(removed.is_some(), "Invalid index, no hook at position {id}");
        Ok(())
    }
}
