// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/functional.py (missing: the functions of modules that do not exist yet, and in Rust size_average and reduce)
//   merged  torch/nn/_reduction.py
//   merged  torch/nn/functional.pyi.in
//   merged  torch/csrc/api/include/torch/nn/functional/activation.h
//   merged  torch/csrc/api/include/torch/nn/functional/batchnorm.h
//   merged  torch/csrc/api/include/torch/nn/functional/conv.h
//   merged  torch/csrc/api/include/torch/nn/functional/distance.h
//   merged  torch/csrc/api/include/torch/nn/functional/dropout.h
//   merged  torch/csrc/api/include/torch/nn/functional/embedding.h
//   merged  torch/csrc/api/include/torch/nn/functional/linear.h
//   merged  torch/csrc/api/include/torch/nn/functional/loss.h
//   merged  torch/csrc/api/include/torch/nn/functional/normalization.h
//   merged  torch/csrc/api/include/torch/nn/functional/pooling.h

//! The functions behind the modules, for models that keep no module for them.
//!
//! Like the operators, a function has up to four forms: `cross_entropy` takes the required arguments,
//! `cross_entropy_opts` also the optional ones, and `try_cross_entropy` and `try_cross_entropy_opts`
//! return the error instead of panicking.

#[doc(hidden)]
pub mod adaptive;

use crate::modules::conv::Padding;
use crate::modules::utils::{OutputSize, Size};
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{
    Result, Scalar, ScalarType, torch_check, torch_check_not_implemented, torch_check_value,
    torch_check_with, torch_error,
};

pub use torch2rust_aten::Reduction;

/// Defines the forms of a function from the one with optional arguments that returns the error.
macro_rules! functions {
    ($(
        $(#[$doc:meta])*
        fn $name:ident, $try_name:ident, $name_opts:ident, $try_name_opts:ident(
            $($argument:ident: $ty:ty),*; $opts:ident: $opts_ty:ident
        ) $body:block
    )*) => { $(
        $(#[$doc])*
        #[track_caller]
        pub fn $name($($argument: $ty),*) -> Tensor {
            $name_opts($($argument,)* $opts_ty::default())
        }

        #[doc = concat!("Like [`", stringify!($name), "`], but returns the error.")]
        pub fn $try_name($($argument: $ty),*) -> Result<Tensor> {
            $try_name_opts($($argument,)* $opts_ty::default())
        }

        #[doc = concat!("[`", stringify!($name), "`] with optional arguments.")]
        #[track_caller]
        pub fn $name_opts($($argument: $ty,)* $opts: $opts_ty) -> Tensor {
            $try_name_opts($($argument,)* $opts).unwrap_or_else(|error| panic!("{error}"))
        }

        #[doc = concat!("Like [`", stringify!($name_opts), "`], but returns the error.")]
        pub fn $try_name_opts($($argument: $ty,)* $opts: $opts_ty) -> Result<Tensor> $body
    )* };
}

include!("functional/pointwise.rs");
include!("functional/activation.rs");
include!("functional/reductions.rs");
include!("functional/shapes.rs");
include!("functional/random.rs");
include!("functional/linalg.rs");
include!("functional/fft.rs");
include!("functional/convolution.rs");
include!("functional/layers.rs");
include!("functional/embedding_bag.rs");
include!("functional/loss.rs");
mod ctc;
pub use ctc::*;
include!("functional/optim.rs");
include!("functional/sparse.rs");
include!("functional/amp.rs");
include!("functional/core.rs");
#[path = "functional/RNN.rs"]
pub(crate) mod rnn;
