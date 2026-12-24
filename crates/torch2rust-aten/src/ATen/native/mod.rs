// SPDX-License-Identifier: BSD-3-Clause

//! `aten/src/ATen/native`: what operators do that does not depend on a device.
//!
//! The functions have the names of the operators. Those that take a `kernel` as their last argument
//! are for backends ([`crate::backend`]): they check the arguments, convert types, create the output
//! and describe the loops, and call the kernel only when there is something to compute.

#[path = "Activation.rs"]
pub mod activation;
#[path = "BinaryOps.rs"]
pub mod binary_ops;
#[path = "Copy.rs"]
pub mod copy;
#[path = "Distributions.rs"]
pub mod distributions;
#[path = "Dropout.rs"]
pub mod dropout;
#[path = "Embedding.rs"]
pub mod embedding;
#[path = "Fill.rs"]
pub mod fill;
#[path = "ForeachUtils.rs"]
pub mod foreach_utils;
#[path = "FusedAdam.rs"]
#[allow(non_snake_case, reason = "the functions have the names of the operators")]
pub mod fused_adam;
#[path = "FusedSGD.rs"]
#[allow(non_snake_case, reason = "the functions have the names of the operators")]
pub mod fused_sgd;
pub mod group_norm;
#[path = "IndexingUtils.rs"]
pub mod indexing_utils;
pub mod layer_norm;
#[path = "Lerp.rs"]
pub mod lerp;
#[path = "Linear.rs"]
pub mod linear;
#[path = "LinearAlgebra.rs"]
pub mod linear_algebra;
#[path = "Loss.rs"]
pub mod loss;
#[path = "LossNLL.rs"]
pub mod loss_nll;
#[path = "LossNLL2d.rs"]
pub mod loss_nll2d;
#[path = "Onehot.rs"]
pub mod onehot;
#[path = "PointwiseOps.rs"]
pub mod pointwise_ops;
#[path = "Pow.rs"]
pub mod pow;
#[path = "RangeFactories.rs"]
pub mod range_factories;
#[path = "ReduceOps.rs"]
pub mod reduce_ops;
#[path = "ReduceOpsUtils.rs"]
pub mod reduce_ops_utils;
pub mod registration;
#[path = "Resize.rs"]
pub mod resize;
#[path = "Scalar.rs"]
pub mod scalar;
#[path = "SoftMax.rs"]
pub mod soft_max;
#[path = "Sorting.rs"]
pub mod sorting;
#[path = "TensorAdvancedIndexing.rs"]
pub mod tensor_advanced_indexing;
#[path = "TensorCompare.rs"]
pub mod tensor_compare;
#[path = "TensorConversions.rs"]
pub mod tensor_conversions;
#[path = "TensorFactories.rs"]
pub mod tensor_factories;
#[path = "TensorProperties.rs"]
pub mod tensor_properties;
#[path = "TensorShape.rs"]
pub mod tensor_shape;
#[path = "TensorTransformations.rs"]
pub mod tensor_transformations;
pub mod transformers;
#[path = "TriangularOps.rs"]
pub mod triangular_ops;
#[path = "TypeProperties.rs"]
pub mod type_properties;
#[path = "UnaryOps.rs"]
pub mod unary_ops;
#[path = "UnfoldBackward.rs"]
pub mod unfold_backward;
#[path = "VariableMethodStubs.rs"]
pub mod variable_method_stubs;
