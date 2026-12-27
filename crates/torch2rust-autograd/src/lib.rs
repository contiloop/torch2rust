// SPDX-License-Identifier: BSD-3-Clause

//! Reverse-mode automatic differentiation.
//!
//! This crate corresponds to `torch/csrc/autograd` in PyTorch. An operator whose arguments need a
//! gradient makes a node that knows how to turn the gradient of the result into those of the
//! arguments. The nodes form a graph from the results back to the leaves, over which [`backward`] and
//! [`grad`] run.
//!
//! - [`backward()`], [`grad()`] and the guards of [`grad_mode`] are for users, next to the methods of
//!   [`torch2rust_aten::Tensor`] such as `backward`, `register_hook` and `retain_grad`.
//! - [`register`] connects all of it with the operators.
//! - [`Node`] is a step of the graph. Most nodes and the kernels that make them are generated from
//!   `derivatives.yaml` ([`generated`]), and [`functions_manual`] has the longer formulas.
//!
//! # Adding an operator
//!
//! Add its name to its family in `src/selection/` of `torch2rust-codegen`. If its formula in `derivatives.yaml` calls
//! a function that is not in [`functions_manual`] yet, the compiler names it with its signature.
//! `tests/parity/suites/autograd_ops.py` compares the gradients of all calls in `aten_ops` with
//! PyTorch, so calls of the operator there test its formula too.
#![forbid(unsafe_code)]

pub mod anomaly_mode;
pub mod autograd;
mod cpp_hook;
pub mod custom_function;
mod decompositions_for_jvp;
mod edge;
mod engine;
#[path = "forward_grad.rs"]
pub mod forward_ad;
mod function;
pub mod functions;
#[path = "FunctionsManual.rs"]
pub mod functions_manual;
pub mod grad_mode;
mod graph_task;
#[path = "_lobpcg.rs"]
pub mod lobpcg;
pub use graph_task::{MultiHook, checkpoint_valid, recomputed};
mod input_buffer;
mod input_metadata;
mod saved_variable;
pub mod saved_variable_hooks;
mod utils;
mod variable;
#[path = "VariableTypeManual.rs"]
#[allow(non_snake_case, reason = "the kernels have the names of the operators")]
mod variable_type_manual;
#[path = "VariableTypeUtils.rs"]
mod variable_type_utils;
mod zero_grad;

/// The nodes and kernels from `derivatives.yaml`.
///
/// The generated code finds everything that it does not define itself by the names here.
pub mod generated {
    use crate::forward_ad;
    use crate::function::{Node, NodeBase, VariableList};
    use crate::functions::basic_ops::{NotImplemented, TypeAndSize};
    use crate::functions_manual;
    use crate::saved_variable::{SavedVariable, SavedVariableList};
    use crate::variable::{CreationMeta, ViewFunc};
    use crate::variable_type_utils::*;
    use torch2rust_aten::{Generator, KernelFunction, Tensor, TensorGeometry, ops, sum_to};

    include!(concat!(env!("OUT_DIR"), "/autograd.rs"));
}

pub use autograd::{
    BackwardOpts, GradOpts, backward, backward_opts, grad, grad_opts, try_backward,
    try_backward_opts, try_grad, try_grad_opts,
};
pub use cpp_hook::TensorPreHook;
pub use edge::{Edge, EdgeList};
pub use function::{IndexRange, Node, NodeBase, NodeHooksInterface, VariableList};
pub use functions::utils::{compute_requires_grad, set_history};
pub use grad_mode::{
    enable_grad, inference_mode, is_grad_enabled, is_inference_mode_enabled, no_grad,
    set_grad_enabled,
};
pub use input_metadata::InputMetadata;
pub use saved_variable::{SavedVariable, SavedVariableList};
pub use variable::{
    AutogradMeta, CreationMeta, NodeHandle, PostAccumulateHook, ViewInfo, clear_hooks, grad_fn,
    gradient_edge, has_hook, materialize_autograd_meta, owns_history, view_info,
};
pub use zero_grad::ZeroGradOpts;

/// Connects autograd with tensors and operators.
///
/// The top crate calls it when the program starts, before the first operator runs. Later calls do
/// nothing.
pub fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        torch2rust_c10::set_autograd_meta_factory(&variable::ConcreteAutogradMetaFactory);
        torch2rust_aten::set_variable_hooks(&variable::VariableHooks);
        torch2rust_aten::register_kernels(|| {
            generated::register(
                variable_type_manual::AUTOGRAD,
                variable_type_manual::AD_INPLACE_OR_VIEW,
            );
            variable_type_manual::register_more();
        });
    });
}
