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

pub mod fused;
pub mod lines;
#[path = "Loops.rs"]
pub mod loops;
pub(crate) mod opmath;
#[path = "Reduce.rs"]
pub mod reduce;
pub(crate) mod transpose;
pub mod vec;

include!("modules/pointwise.rs");
include!("modules/reductions.rs");
include!("modules/shapes.rs");
include!("modules/random.rs");
include!("modules/linalg.rs");
include!("modules/fft.rs");
include!("modules/convolution.rs");
include!("modules/layers.rs");
include!("modules/optim.rs");
include!("modules/sparse.rs");
include!("modules/amp.rs");
include!("modules/core.rs");
