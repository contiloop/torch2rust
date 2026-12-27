// SPDX-License-Identifier: BSD-3-Clause

//! `torch.nn` for Python. [`module`] has the class `Module`, and [`layers`] explains how a layer of Rust
//! becomes a class.
//!
//! The crate `torch2rust_nn` is a port of the same files, so `port/map.csv` lists them there, with what only this
//! package has.

pub mod adaptive;
pub mod attention;
mod clip_grad;
pub mod container;
pub mod functional;
pub mod global_hooks;
mod grad;
mod helpers;
pub mod hooks;
pub mod init;
pub mod layers;
mod lazy;
pub mod module;
pub mod settings;
pub mod transformer;

use pyo3::prelude::*;

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    attention::init(module)?;
    functional::init(module)?;
    grad::init(module)?;
    init::init(module)?;
    let modules = crate::add_module(module, "_modules")?;
    global_hooks::init(&modules)?;
    self::module::init_class(&modules)?;
    layers::init(&modules)?;
    lazy::init(&modules)?;
    container::init(&modules)?;
    adaptive::init(&modules)?;
    transformer::init(&modules)
}
