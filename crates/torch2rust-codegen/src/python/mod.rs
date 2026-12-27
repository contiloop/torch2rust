// SPDX-License-Identifier: BSD-3-Clause

//! The Python side of the generator: the functions that turn Python objects into the arguments of
//! operators, and the type hints.
//!
//! Which functions there are, and in which order Python tries their overloads, is decided in
//! [`crate::tools::autograd::gen_python_functions`]. The crate `torch2rust-python` includes the code and
//! documents what it expects.

pub mod bindings;

use crate::tools::autograd::gen_python_functions::{Module, PythonFunction, python_functions};
use crate::{Codegen, DEPRECATED, Result};

pub(crate) const MODULES: [Module; 6] =
    [Module::Tensor, Module::Torch, Module::Nn, Module::Linalg, Module::Fft, Module::Special];

impl Codegen<'_> {
    /// The code of the bindings.
    pub fn python(&self) -> Result<String> {
        bindings::write(&self.python_functions()?, &self.operators)
    }

    /// Every function that Python gets from an operator, module by module.
    pub fn python_functions(&self) -> Result<Vec<PythonFunction<'_>>> {
        let mut functions = Vec::new();
        for module in MODULES {
            // The public Python wrapper always calls stft.center. Keep the older ATen
            // overload in torchgen's inventory without shadowing the public signature.
            let operators =
                self.operators.iter().filter(|op| op.rust_name != "_stft").map(|op| op.f);
            functions.extend(python_functions(operators, DEPRECATED, module)?);
        }
        Ok(functions)
    }
}
