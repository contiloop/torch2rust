// SPDX-License-Identifier: BSD-3-Clause

//! The computation of the operators.
//!
//! The kernels of the original are in `native/cpu/` as far as they use vectors, and in the files of
//! the operators in `native/` otherwise. Here they are at the same places.

pub mod cpu;
pub mod registration;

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
