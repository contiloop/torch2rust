// SPDX-License-Identifier: BSD-3-Clause

//! Tensors, the operators, the dispatcher and the interface of backends.
//!
//! This crate corresponds to `ATen` in PyTorch without its kernels. It has everything about an
//! operator that does not depend on a device: which arguments it accepts, what its result looks
//! like, and how it consists of others. It computes no numbers.
//!
//! - [`Tensor`] is what users hold. Its methods and [`functions`] are generated from the operator
//!   definitions of PyTorch, and [`ops`] has the same operators in the form in which other operators
//!   and kernels call them.
//! - [`backend`] describes what a CPU or GPU crate provides, with the structures of [`kernels`] to
//!   fill in. [`TensorIterator`] and [`KernelOperands`] give kernels their memory.
//! - [`IValue`] and [`Dict`] hold what a file or a `state_dict` contains.
//! - [`variable_hooks_interface`] is what the autograd crate provides.
//! - [`native`] has the operators themselves.
//!
//! Operators that take the device of a tensor for `Meta` compute only the shape of their result.
//!
//! Every function that can fail returns [`torch2rust_c10::Result`]. The methods of [`Tensor`] exist
//! twice: `x.add(&y)` panics with the message, and `x.try_add(&y)` returns the error.
#![forbid(unsafe_code)]

#[path = "ATen/mod.rs"]
mod aten;
#[path = "_lowrank.rs"]
pub mod lowrank;
pub mod random;
#[path = "_tensor_str.rs"]
pub mod tensor_str;

/// The generated code finds everything that it does not define itself by the names here.
mod generated {
    use crate::arguments::{
        ExpandingArray, IntArrayRef, OptionalExpandingArray, OptionalIntArrayRef,
    };
    use crate::operands::with_arguments;
    use crate::operator_entry::{KernelFunction, OperatorHandle, StructuredHandle};
    use crate::{Generator, StructuredOutputs, Tensor, TensorIterator};

    include!(concat!(env!("OUT_DIR"), "/aten.rs"));
}

pub(crate) use aten::core;
pub use aten::core::{
    distributions_helper, generator, ivalue, mt19937_rng_engine, operator_entry, reduction, tensor,
    variable_hooks_interface,
};
pub use aten::{
    arguments, backend, context, cpu_generator_impl, dispatch_macros, empty_tensor, expand_utils,
    infer_size, loop_nest, memory_overlap, native, operands, scalar_ops, tensor_geometry,
    tensor_indexing, tensor_iterator, tensor_meta, tensor_utils, to, wrap_dim_utils,
};
pub use generated::{functions, kernels, ops, options, torch};
pub use generator::{Generator, GeneratorOpts};

pub use arguments::{ExpandingArray, IntArrayRef, OptionalExpandingArray, OptionalIntArrayRef};
pub use backend::{Backend, observe, register_backend, register_kernels, synchronize};
pub use context::{default_generator, make_generator};
pub use cpu_generator_impl::{CPUGeneratorImpl, with_cpu_generator};
pub use expand_utils::sum_to;
pub use ivalue::{Dict, DictKey, IValue};
pub use loop_nest::LoopNest;
pub use operands::{KernelOperands, LockedOperands};
pub use operator_entry::{KernelFunction, OperatorHandle, StructuredHandle};
pub use random::{
    get_rng_state, initial_seed, manual_seed, seed, set_rng_state, try_get_rng_state,
    try_manual_seed, try_seed, try_set_rng_state,
};
pub use reduction::Reduction;
pub use tensor::Tensor;
pub use tensor_geometry::TensorGeometry;
pub use tensor_indexing::{Ellipsis, NewAxis, Slice, TensorIndex};
pub use tensor_iterator::{LockedIterator, TensorIterator, TensorIteratorConfig};
pub use tensor_meta::StructuredOutputs;
pub use tensor_str::{PrintOpts, get_printoptions, set_printoptions};
pub use to::ToOpts;
pub use variable_hooks_interface::{
    BackwardOpts, NodeRef, TensorHook, VariableHooksInterface, set_variable_hooks,
};
