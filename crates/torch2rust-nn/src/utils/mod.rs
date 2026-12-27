// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/utils/__init__.py (missing: everything but clip_grad_norm_)

//! Functions that work on the parameters of a model.

pub mod clip_grad;

pub use clip_grad::{
    ClipGradNormOpts, clip_grad_norm_, clip_grad_norm__opts, try_clip_grad_norm_,
    try_clip_grad_norm__opts,
};
pub mod rnn;
