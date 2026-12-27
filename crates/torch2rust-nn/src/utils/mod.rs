// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/utils/__init__.py (missing: utilities other than gradient clipping and rnn)

//! Functions that work on the parameters of a model.

pub mod clip_grad;

pub use clip_grad::*;
pub mod rnn;
