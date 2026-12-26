// SPDX-License-Identifier: BSD-3-Clause

//! `torch/csrc/autograd`: tensors with their gradients.

mod _contextlib;
mod forward_ad;
mod graph;
mod init;
pub mod properties;
pub mod python_cpp_function;
mod python_function;
pub mod python_hook;
pub mod python_variable;
pub mod python_variable_indexing;
pub mod python_variable_methods;
pub mod slots;

use pyo3::prelude::*;

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    init::init(module)?;
    python_cpp_function::init(module)?;
    python_hook::init(module)?;
    let py = module.py();
    let functions = crate::add_module(module, "_autograd")?;
    forward_ad::init(&functions)?;
    graph::init(&functions)?;
    python_function::init(&functions)?;
    for binding in init::autograd_bindings() {
        functions.add(binding.name(), binding.function(py, "torch2rust.autograd")?)?;
    }
    Ok(())
}
