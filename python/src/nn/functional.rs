// SPDX-License-Identifier: BSD-3-Clause

//! `torch.nn.functional`: the functions of `torch2rust_nn::functional` with the arguments of Python.
//!
//! Some functions of the original are operators, such as `linear` and `conv2d`. The Python file takes them
//! from where the operators are.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::warn;
use crate::nn::settings::{Optional, Options, Setting, default_of, options, signature_with};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use torch2rust::ScalarType;
use torch2rust::nn::functional::{self, *};
use torch2rust::nn::{OutputSize, Reduction, Size};
use torch2rust_c10::DimVector;

macro_rules! with_options {
    ($($name:ident: $function:ident;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let (input, opts) = (r.tensor(0)?, Options::read(r, 1)?);
            r.call(|| functional::$function(&input, opts))
        }
    )* };
}

include!("functional/pointwise.rs");
include!("functional/activation.rs");
include!("functional/reductions.rs");
include!("functional/shapes.rs");
include!("functional/random.rs");
include!("functional/linalg.rs");
include!("functional/fft.rs");
include!("functional/convolution.rs");
include!("functional/layers.rs");
include!("functional/optim.rs");
include!("functional/sparse.rs");
include!("functional/amp.rs");
include!("functional/core.rs");

fn bindings() -> Vec<&'static Binding> {
    [
        pointwise_bindings(),
        activation_bindings(),
        reductions_bindings(),
        random_bindings(),
        convolution_bindings(),
        layers_bindings(),
        super::layers::embedding_bag::bindings(),
        super::layers::loss::bindings(),
        shapes_bindings(),
        linalg_bindings(),
        fft_bindings(),
        optim_bindings(),
        sparse_bindings(),
        amp_bindings(),
        core_bindings(),
    ]
    .concat()
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let functions = crate::add_module(module, "_nn_functional")?;
    for (name, entries) in [
        ("GRID_SAMPLE_INTERPOLATION_MODES", functional::GRID_SAMPLE_INTERPOLATION_MODES),
        ("GRID_SAMPLE_PADDING_MODES", functional::GRID_SAMPLE_PADDING_MODES),
    ] {
        let mapping = pyo3::types::PyDict::new(module.py());
        for (key, value) in entries {
            mapping.set_item(key, value)?;
        }
        functions.add(name, mapping)?;
    }
    super::helpers::init(module, &functions)?;
    for binding in bindings() {
        let function = binding.function(module.py(), "torch2rust.nn.functional")?;
        functions.add(binding.name(), function)?;
    }
    Ok(())
}
