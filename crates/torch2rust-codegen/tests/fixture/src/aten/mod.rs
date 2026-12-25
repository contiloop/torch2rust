// SPDX-License-Identifier: BSD-3-Clause

//! What `torch2rust-aten` provides around the generated code.

pub mod arguments;
pub mod dispatch;
pub mod kernels;
pub mod tensor;

/// The generated code finds everything that it does not define itself by the names here.
mod generated {
    use super::arguments::{
        ExpandingArray, IntArrayRef, OptionalExpandingArray, OptionalIntArrayRef, with_arguments,
    };
    use super::dispatch::{KernelFunction, OperatorHandle, StructuredHandle};
    use super::tensor::{Generator, StructuredOutputs, Tensor, TensorIterator};

    include!(concat!(env!("OUT_DIR"), "/aten.rs"));
}

pub use generated::{functions, kernels as registration, ops, options, torch};
