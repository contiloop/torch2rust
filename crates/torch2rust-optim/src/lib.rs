// SPDX-License-Identifier: BSD-3-Clause

//! Optimizers.
//!
//! This crate corresponds to `torch/optim` in PyTorch, with its names, defaults, results and errors.
//! [`SGD`], [`Adam`] and [`AdamW`] are the type [`Optimizer`] with their options, and the parameters
//! can be divided into [`ParamGroup`]s with different ones.
//!
//! Each update is one operator of PyTorch, such as `_fused_adam_`, which computes everything in one pass
//! over the parameter and makes no temporary tensors.
//!
//! # Adding an optimizer
//!
//! Write a structure with its options, give it [`Algorithm`], and name `Optimizer<TheOptions>`. Add its
//! options to `tests/parity/suites/optim_steps.py`.
#![forbid(unsafe_code)]

pub mod adam;
pub mod adamw;
pub mod optimizer;
pub mod sgd;

pub use adam::{Adam, AdamOpts};
pub use adamw::{AdamW, AdamWOpts};
pub use optimizer::{Algorithm, IntoParamGroups, Optimizer, ParamGroup};
pub use sgd::{SGD, SGDOpts};
pub use torch2rust_autograd::ZeroGradOpts;
