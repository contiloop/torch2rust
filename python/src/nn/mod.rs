// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/nn/__init__.py
//   merged  torch/nn/modules/__init__.py

//! `torch.nn` for Python. [`module`] has the class `Module`, and [`layers`] explains how a layer of Rust
//! becomes a class.

pub mod container;
pub mod functional;
pub mod hooks;
pub mod init;
pub mod layers;
pub mod module;
pub mod settings;
pub mod transformer;

use pyo3::prelude::*;

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    functional::init(module)?;
    init::init(module)?;
    let modules = crate::add_module(module, "_modules")?;
    self::module::init_class(&modules)?;
    layers::init(&modules)?;
    container::init(&modules)?;
    transformer::init(&modules)
}
