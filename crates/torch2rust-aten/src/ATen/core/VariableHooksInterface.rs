// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/core/VariableHooksInterface.h (missing: name, basic_autograd_not_implemented_fallback, grad_dtype, set_grad_dtype)
//   ported  aten/src/ATen/core/VariableHooksInterface.cpp

//! What the methods of [`Tensor`] need from the autograd crate, which builds on this one.
//!
//! The gradient itself needs nothing from here: [`Tensor::grad`] and [`Tensor::requires_grad`] ask
//! the metadata of the tensor ([`torch2rust_c10::AutogradMetaInterface`]).
//!
//! At the start of the program, the autograd crate calls
//!
//! - [`torch2rust_c10::set_autograd_meta_factory`] with what makes its metadata,
//! - [`set_variable_hooks`], and
//! - [`crate::backend::register_kernels`] with the function that registers its kernels for the keys
//!   `Autograd` and `ADInplaceOrView`. The operators then call these before the kernel of the
//!   backend, for every tensor that is not an inference tensor. Without them, the keys are skipped.
//!
//! What this crate does and leaves to autograd:
//!
//! - The kernels of views let the result share the version of the tensor. `detach` does so too, and
//!   [`Tensor::data`] gives it a new one.
//! - No kernel for a change in place raises the version; the `ADInplaceOrView` kernel does. Only
//!   [`Tensor::with_data_mut`], which calls no operator, raises it itself.
//! - Kernels never look at the history of a tensor, and their results have none. The wrapper that an
//!   operator returns for a change in place is the same tensor ([`Tensor::is_same`]).
//! - A gradient of a broadcast argument has the shape of the result. The engine reduces it with
//!   [`crate::sum_to`].

use crate::Tensor;
use std::any::Any;
use std::sync::{Arc, OnceLock};
use torch2rust_c10::{Result, ensure_registered, torch_error};

/// A node of the graph. The autograd crate defines the type and converts it back.
pub type NodeRef = Arc<dyn Any + Send + Sync>;

/// Sees a gradient while `backward` runs, and may return another one instead.
pub type TensorHook = Arc<dyn Fn(&Tensor) -> Result<Option<Tensor>> + Send + Sync>;

/// The arguments of `backward` that are usually missing.
#[derive(Clone, Copy, Default)]
pub struct BackwardOpts<'a> {
    /// The gradient of the tensor itself. It may be missing only for a tensor with one element.
    pub gradient: Option<&'a Tensor>,
    /// Whether the saved values stay for another pass. The default is `create_graph`.
    pub retain_graph: Option<bool>,
    /// Whether the gradients can be differentiated again.
    pub create_graph: bool,
    /// The leaves that get a gradient. The default is all of them.
    pub inputs: Option<&'a [Tensor]>,
}

pub trait VariableHooksInterface: Send + Sync {
    /// `x.data`: the same memory without a history and with a version of its own.
    fn variable_data(&self, tensor: &Tensor) -> Result<Tensor>;

    /// `x.data = data`: other memory for the same variable.
    fn set_data(&self, tensor: &Tensor, data: &Tensor) -> Result<()>;

    fn requires_grad_(&self, tensor: &Tensor, requires_grad: bool) -> Result<()>;

    /// Whether forward mode is on and the tensor, or the one of which it is a view, has a tangent.
    fn has_forward_grad(&self, tensor: &Tensor) -> bool;

    fn backward(&self, tensor: &Tensor, opts: BackwardOpts) -> Result<()>;

    /// The node that computed the tensor, or `None` for a leaf.
    fn grad_fn(&self, tensor: &Tensor) -> Result<Option<NodeRef>>;

    /// The name of that node, such as `MulBackward0`.
    fn grad_fn_name(&self, tensor: &Tensor) -> Result<Option<&'static str>>;

    fn is_leaf(&self, tensor: &Tensor) -> bool;

    /// Which output of its node the tensor is.
    fn output_nr(&self, tensor: &Tensor) -> usize;

    /// Whether the tensor is a view that autograd follows.
    fn is_view(&self, tensor: &Tensor) -> bool;

    /// The tensor of which this one is a view.
    fn base(&self, tensor: &Tensor) -> Result<Tensor>;

    /// Keeps the gradient of a tensor that is not a leaf.
    fn retain_grad(&self, tensor: &Tensor) -> Result<()>;

    fn retains_grad(&self, tensor: &Tensor) -> bool;

    /// Returns a number with which the hook can be removed.
    fn register_hook(&self, tensor: &Tensor, hook: TensorHook) -> Result<usize>;

    fn remove_hook(&self, tensor: &Tensor, id: usize) -> Result<()>;
}

static HOOKS: OnceLock<&'static dyn VariableHooksInterface> = OnceLock::new();

/// The autograd crate calls this once when the program starts. Later calls change nothing.
pub fn set_variable_hooks(hooks: &'static dyn VariableHooksInterface) {
    let _ = HOOKS.set(hooks);
}

pub fn get_variable_hooks() -> Result<&'static dyn VariableHooksInterface> {
    ensure_registered();
    HOOKS.get().copied().ok_or_else(|| {
        torch_error!(
            Runtime,
            "Support for autograd has not been loaded; the torch2rust crate registers it"
        )
    })
}

/// Whether the autograd crate is there.
pub fn has_variable_hooks() -> bool {
    ensure_registered();
    HOOKS.get().is_some()
}
