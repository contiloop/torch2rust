// SPDX-License-Identifier: BSD-3-Clause

//! The kernels of `aten/src/ATen/native/cpu/` and what they share.
//!
//! # Adding a kernel
//!
//! - One that computes each element from those at the same place in other tensors: write the function
//!   with [`crate::vec_op`] for `f32` and `f64`, or as a closure for other types, and run it with
//!   [`loops::cpu_kernel_vec`] or [`loops::unary_kernel`] and its siblings.
//! - One that combines the elements of dimensions: [`reduce::reduce`] with a [`reduce::Fold`].
//! - One that does something to every line along a dimension: [`lines::Lines`].
//! - One that updates a parameter with the state of its optimizer: [`fused::update_parameter`].
//! - One with loops of its own: a [`vec::Kernel`] that [`vec::with_isa`] runs, with the rows from
//!   [`vec::functional`], and [`crate::engine::parallel_for`] around it.
//!
//! In each case the operands are locked first, by [`torch2rust_aten::TensorIterator::lock`] or
//! [`torch2rust_aten::KernelOperands`].

#[path = "Activation.rs"]
pub mod activation;
#[path = "AvgPoolKernel.rs"]
pub mod avg_pool_kernel;
pub mod batch_norm_kernel;
#[path = "BinaryOpsKernel.rs"]
pub mod binary_ops_kernel;
#[path = "CopyKernel.rs"]
pub mod copy_kernel;
#[path = "DepthwiseConvKernel.rs"]
pub mod depthwise_conv_kernel;
#[path = "DistributionKernels.rs"]
pub mod distribution_kernels;
#[path = "FillKernel.rs"]
pub mod fill_kernel;
#[path = "FlashAttentionKernel.rs"]
pub mod flash_attention_kernel;
pub mod fused;
#[path = "FusedAdamKernel.rs"]
pub mod fused_adam_kernel;
#[path = "FusedSGDKernel.rs"]
pub mod fused_sgd_kernel;
pub mod group_norm_kernel;
#[path = "IndexKernel.rs"]
pub mod index_kernel;
#[path = "LerpKernel.rs"]
pub mod lerp_kernel;
pub mod lines;
#[path = "Loops.rs"]
pub mod loops;
#[path = "MaxPoolKernel.rs"]
pub mod max_pool_kernel;
#[path = "MultinomialKernel.rs"]
pub mod multinomial_kernel;
#[path = "PointwiseOpsKernel.rs"]
pub mod pointwise_ops_kernel;
#[path = "PowKernel.rs"]
pub mod pow_kernel;
#[path = "RangeFactoriesKernel.rs"]
pub mod range_factories_kernel;
#[path = "Reduce.rs"]
pub mod reduce;
#[path = "ReduceAllOpsKernel.rs"]
pub mod reduce_all_ops_kernel;
#[path = "ReduceOpsKernel.rs"]
pub mod reduce_ops_kernel;
#[path = "ScatterGatherKernel.rs"]
pub mod scatter_gather_kernel;
#[path = "SoftMaxKernel.rs"]
pub mod soft_max_kernel;
#[path = "SortingKernel.rs"]
pub mod sorting_kernel;
#[path = "SumKernel.rs"]
pub mod sum_kernel;
#[path = "TensorCompareKernel.rs"]
pub mod tensor_compare_kernel;
pub(crate) mod transpose;
#[path = "UnaryOpsKernel.rs"]
pub mod unary_ops_kernel;
pub mod vec;
