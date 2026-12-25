// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/optim/__init__.py

//! `torch.optim` for Python.

mod algorithms;
mod optimizer;

use pyo3::prelude::*;

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let optim = crate::add_module(module, "_optim")?;
    optimizer::init_class(&optim)?;
    algorithms::init_classes(&optim)
}
