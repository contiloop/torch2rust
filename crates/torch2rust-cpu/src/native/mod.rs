// SPDX-License-Identifier: BSD-3-Clause

//! The computation of the operators.
//!
//! The kernels of the original are in `native/cpu/` as far as they use vectors, and in the files of
//! the operators in `native/` otherwise. Here they are at the same places.

#[path = "ConvolutionMM2d.rs"]
pub mod convolution_mm2d;
pub mod cpu;
#[path = "Embedding.rs"]
pub mod embedding;
#[path = "LinearAlgebra.rs"]
pub mod linear_algebra;
#[path = "LossNLL.rs"]
pub mod loss_nll;
pub mod registration;
#[path = "TensorAdvancedIndexing.rs"]
pub mod tensor_advanced_indexing;
#[path = "TensorShape.rs"]
pub mod tensor_shape;
#[path = "TriangularOps.rs"]
pub mod triangular_ops;
