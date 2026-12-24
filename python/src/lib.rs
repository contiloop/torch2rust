// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/Module.cpp (missing: settings of backends that torch2rust does not have, the parts of the interpreter that the profiler, the compiler and distributed training use)

//! The Python package `torch2rust`: the native module `torch2rust._C`.
#![allow(non_snake_case, reason = "Python wants the name of the library in the names here")]

mod autograd;
mod binding;
mod cuda;
#[path = "Device.rs"]
mod device;
#[path = "Dtype.rs"]
mod dtype;
#[path = "Exceptions.rs"]
mod exceptions;
mod files;
mod functional;
#[path = "Generator.rs"]
mod generator;
#[path = "Layout.rs"]
mod layout;
#[path = "MemoryFormat.rs"]
mod memory_format;
mod missing;
mod mps;
mod parameter;
mod random;
mod serialization;
mod settings;
#[path = "Size.rs"]
mod size;
#[path = "Storage.rs"]
mod storage;
mod utils;

use autograd::python_variable;
use binding::{Binding, Place};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use python_variable::{Class, remember, tensor_base_class};

/// The functions that call operators.
mod generated {
    use crate::binding::{Binding, Object, binding};
    use crate::utils::out_types::{below_autograd, named_dimensions, with_requires_grad};
    use crate::utils::python_arg_parser::PythonArgs;
    use crate::utils::wrap_outputs::ReturnType;
    use pyo3::PyResult;
    use std::sync::OnceLock;
    use torch2rust::{Device, Generator, Layout, MemoryFormat, Scalar, ScalarType, Tensor};
    use torch2rust_aten::ops;
    use torch2rust_c10::DimVector;

    include!(concat!(env!("OUT_DIR"), "/python.rs"));
}

/// Makes the class `Tensor`. Its methods are in `TensorBase`, as in the original.
fn make_tensor(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let base = tensor_base_class(py);
    // A method that is written by hand takes the place of a generated one.
    let methods = generated::bindings().iter().copied().filter(|b| b.place == Place::Tensor);
    for binding in methods.chain(autograd::python_variable_methods::bindings()) {
        binding.add_to_class(&base)?;
    }
    for binding in autograd::python_variable_methods::static_bindings() {
        base.setattr(binding.name(), binding.function(py, "torch2rust")?)?;
    }
    autograd::slots::add_iadd(&base)?;
    missing::add_missing_members(&base, "torch.Tensor")?;
    let namespace = PyDict::new(py);
    namespace.set_item("__module__", "torch2rust")?;
    // NumPy then leaves `array + tensor` to the tensor.
    namespace.set_item("__array_priority__", 1000)?;
    let function = wrap_pyfunction!(utils::disable_torch_function::default_torch_function, module)?;
    namespace.set_item(
        "__torch_function__",
        utils::disable_torch_function::class_method(py, function.into_any())?,
    )?;
    let class = py.get_type::<PyType>().call1(("Tensor", (base,), namespace))?;
    let class = class.cast_into::<PyType>()?;
    module.add("Tensor", &class)?;
    remember(class, Class::Tensor);
    Ok(())
}

/// Makes a module inside of this one, which `import` finds as well.
pub fn add_module<'py>(
    parent: &Bound<'py, PyModule>,
    name: &str,
) -> PyResult<Bound<'py, PyModule>> {
    let py = parent.py();
    let full_name = format!("torch2rust._C.{name}");
    let module = PyModule::new(py, &full_name)?;
    parent.add(name, &module)?;
    py.import("sys")?.getattr("modules")?.set_item(full_name, &module)?;
    Ok(module)
}

/// Adds the functions of a module to an object that holds them.
fn add_functions(
    parent: &Bound<'_, PyModule>,
    name: &str,
    place: Place,
    more: Vec<&'static Binding>,
) -> PyResult<()> {
    let py = parent.py();
    let module = add_module(parent, name)?;
    let generated = generated::bindings().iter().copied().filter(|b| b.place == place);
    for binding in generated.chain(more) {
        module.add(binding.name(), binding.function(py, "torch2rust")?)?;
    }
    Ok(())
}

#[pymodule]
fn _C(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("OutOfMemoryError", py.get_type::<exceptions::OutOfMemoryError>())?;
    missing::init(module)?;
    dtype::init(module)?;
    layout::init(module)?;
    memory_format::init(module)?;
    module.add_class::<device::PyDevice>()?;
    size::init(module)?;
    storage::init(module)?;
    python_variable::init(module)?;
    utils::disable_torch_function::init(module)?;
    make_tensor(module)?;
    parameter::init(module)?;
    generator::init(module)?;
    autograd::init(module)?;
    random::init(module)?;
    settings::init(module)?;
    serialization::init(module)?;
    files::init(module)?;
    for name in ["UntypedStorage", "Generator", "Size", "device", "dtype"] {
        let class = module.getattr(name)?.cast_into::<PyType>()?;
        missing::add_missing_members(&class, &format!("torch.{name}"))?;
    }
    mps::init(module)?;
    cuda::init(module)?;
    let mut functions = utils::tensor_new::bindings();
    functions.extend(functional::bindings());
    add_functions(module, "_VariableFunctions", Place::Torch, functions)?;
    add_functions(module, "_nn", Place::Nn, Vec::new())?;
    add_functions(module, "_linalg", Place::Linalg, Vec::new())?;
    let functions = module.getattr("_VariableFunctions")?.cast_into::<PyModule>()?;
    functional::init(module)?;
    utils::tensor_numpy::init(&functions)?;
    let types = add_module(module, "_return_types")?;
    for ty in &generated::RETURN_TYPES {
        types.add(ty.name(), ty.class(py)?)?;
    }
    Ok(())
}
