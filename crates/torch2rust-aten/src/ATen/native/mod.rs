// SPDX-License-Identifier: BSD-3-Clause

//! `aten/src/ATen/native`: what operators do that does not depend on a device.
//!
//! The functions have the names of the operators. Those that take a `kernel` as their last argument
//! are for backends ([`crate::backend`]): they check the arguments, convert types, create the output
//! and describe the loops, and call the kernel only when there is something to compute.

pub mod registration;
pub mod transformers;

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
