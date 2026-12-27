// SPDX-License-Identifier: BSD-3-Clause

//! `torch.optim` for Python.
//!
//! The crate `torch2rust_optim` is a port of the same files, so `port/map.csv` lists them there, with what only this
//! package has.

mod algorithms;
mod functional;
mod lbfgs;
pub mod lr_scheduler;
mod optimizer;
mod sgd_adam;
mod swa_utils;

use pyo3::prelude::*;

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let optim = crate::add_module(module, "_optim")?;
    crate::nn::global_hooks::optimizers(&optim)?;
    optimizer::init_class(&optim)?;
    algorithms::init_classes(&optim)?;
    lbfgs::init_class(&optim)?;
    functional::init(&optim)?;
    sgd_adam::init(&optim)?;
    lr_scheduler::init_classes(&optim)?;
    swa_utils::init_classes(&optim)
}
