// SPDX-License-Identifier: BSD-3-Clause

//! What `torch2rust-autograd` provides around the generated code.

pub mod engine;
pub mod forward_ad;
pub mod function;
pub mod functions_manual;
pub mod kernels;
pub mod saved_variable;
pub mod variable;
pub mod variable_type_utils;

/// The generated code finds everything that it does not define itself by the names here.
mod generated {
    use super::forward_ad;
    use super::function::{Node, NodeBase, NotImplemented, VariableList};
    use super::functions_manual;
    use super::saved_variable::{SavedVariable, SavedVariableList, TypeAndSize};
    use super::variable::{CreationMeta, ViewFunc};
    use super::variable_type_utils::*;
    use crate::aten::dispatch::KernelFunction;
    use crate::aten::ops;
    use crate::aten::tensor::{Generator, Tensor, TensorGeometry, sum_to};

    include!(concat!(env!("OUT_DIR"), "/autograd.rs"));
}

pub use generated::{ManualADInplaceOrViewKernels, ManualAutogradKernels, functions, register};
