// SPDX-License-Identifier: BSD-3-Clause

//! `aten/src/ATen`.

pub mod arguments;
pub mod backend;
#[path = "Context.rs"]
pub mod context;
pub mod core;
#[path = "CPUGeneratorImpl.rs"]
pub mod cpu_generator_impl;
#[path = "Dispatch.rs"]
pub mod dispatch_macros;
#[path = "EmptyTensor.rs"]
pub mod empty_tensor;
#[path = "ExpandUtils.rs"]
pub mod expand_utils;
#[path = "InferSize.rs"]
pub mod infer_size;
pub mod loop_nest;
#[path = "MemoryOverlap.rs"]
pub mod memory_overlap;
#[allow(non_snake_case, reason = "the overloads of in-place operators have two underscores")]
pub mod native;
pub mod operands;
#[path = "ScalarOps.rs"]
pub mod scalar_ops;
#[path = "TensorGeometry.rs"]
pub mod tensor_geometry;
#[path = "TensorIndexing.rs"]
pub mod tensor_indexing;
#[path = "TensorIterator.rs"]
pub mod tensor_iterator;
#[path = "TensorMeta.rs"]
pub mod tensor_meta;
#[path = "TensorOperators.rs"]
mod tensor_operators;
#[path = "TensorUtils.rs"]
pub mod tensor_utils;
pub mod to;
#[path = "WrapDimUtils.rs"]
pub mod wrap_dim_utils;
