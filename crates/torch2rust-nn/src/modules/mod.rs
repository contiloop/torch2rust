// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/__init__.py (missing: what the headers of the other files miss)

//! The modules, in files with the names of those in Python.

pub mod activation;
pub mod batchnorm;
pub mod container;
pub mod conv;
pub mod dropout;
pub mod flatten;
pub mod linear;
pub mod loss;
pub mod module;
pub mod pooling;
pub mod utils;

/// How Python prints a `bool`, for the settings of a module.
fn python_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}
