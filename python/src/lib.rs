// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/Module.cpp (missing: settings of backends that torch2rust does not have, the parts of the interpreter that the profiler, the compiler and distributed training use)

//! The Python package `torch2rust`: the native module `torch2rust._C`.
//!
//! `cargo xtask python` builds it into `target/python`, for `PYTHONPATH`. The Python files in
//! `python/torch2rust` only say where each name is. The stubs next to them and the list of missing names
//! come from the scripts in `python/tools`.
//!
//! # A call
//!
//! `torch.add(x, y)` arrives at a [`binding::Binding`]: the name of a function, its signatures and its
//! code. The [parser](utils::python_arg_parser) finds the signature that fits the arguments. The code,
//! which `torch2rust_codegen` generates from `native_functions.yaml`, takes them from the parser and calls
//! the operator, and [`utils::wrap_outputs`] turns the results into objects. What PyTorch writes by hand
//! is written by hand here as well, as a `binding!` with the signatures of the original. An argument with
//! `__torch_function__` gets the call instead.
//!
//! # Locks
//!
//! A thread that holds the lock of the interpreter must not wait for one of ours, because the thread that
//! has it may want the interpreter. So everything that computes, waits or takes a lock runs in
//! [`exceptions::without_gil`], which gives the lock up. The other way round, nothing asks for the
//! interpreter while it has a lock of ours: hooks run between the nodes of the graph, and the memory of an
//! array is given back after the lock of the storage. `without_gil` also turns errors and panics into
//! exceptions, and brings an exception of a hook back as it was.
//!
//! # Tensors
//!
//! [`autograd::python_variable`] explains how a tensor and its object belong together. In short: `wrap`
//! returns the object that a tensor already has, so a tensor can go through Rust and come back as itself.
//!
//! # Modules and optimizers
//!
//! **The state belongs to Python.** Programs write `self.weight = Parameter(...)`, tie weights with
//! `a.weight = b.weight`, replace a layer, look into `_parameters` and change `group["lr"]`. So a module is an
//! object with the dictionaries `_parameters`, `_buffers` and `_modules`, and an optimizer one with
//! `param_groups` and `state`. They hold the objects themselves, and nothing in Rust keeps a copy.
//!
//! **Python makes the classes that programs inherit from**, by a call of `type()` ([`class`]) with methods from
//! this library. A class of PyO3 has its own layout in memory, so two of them cannot be the bases of one class,
//! and `pickle` and `copy` need extra code for each. The classes here are like those of a Python file.
//!
//! **A layer lends its attributes to Rust for one call.** `Linear.__init__` lets `torch2rust_nn` make the
//! layer and stores its fields as attributes. `forward`, `extra_repr` and `reset_parameters` put the attributes
//! of that moment back into the structure of Rust and call it ([`nn::layers`]). So defaults, checks and
//! formulas exist only there, and an attribute that a program has changed counts. What modules do with each
//! other, such as `state_dict` and hooks, follows the rules of Python and is in [`nn::module`].
//!
//! **An optimizer does the same**: `step` reads the options and the states from the dictionaries, lets
//! `torch2rust_optim` compute without the interpreter, and stores the tensors that are new
//! ([`optim::optimizer`]).
//!
//! # Worker processes
//!
//! [`utils::data::dataloader`] says how batches come from other processes, and [`torch2rust_c10::fork`] what
//! makes a copy of this process safe. For that, `without_gil` and [`exceptions::detached`] tell when a thread
//! may have a lock of ours.
#![allow(non_snake_case, reason = "Python wants the name of the library in the names here")]

mod accelerator;
mod autograd;
mod binding;
mod class;
mod cpu;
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
mod nn;
mod optim;
mod parameter;
mod random;
mod serialization;
mod settings;
#[path = "Size.rs"]
mod size;
#[path = "Storage.rs"]
mod storage;
#[path = "TypeInfo.rs"]
mod type_info;
mod utils;
mod windows;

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
    // Before the first tensor, so that a process that is copied later knows what it is.
    torch2rust_cpu::engine::fork::register();
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("_LinAlgError", py.get_type::<exceptions::_LinAlgError>())?;
    module.add("AcceleratorError", py.get_type::<exceptions::AcceleratorError>())?;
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
    module.add_class::<type_info::FloatInfo>()?;
    module.add_class::<type_info::IntegerInfo>()?;
    serialization::init(module)?;
    files::init(module)?;
    for name in [
        "UntypedStorage",
        "Generator",
        "Size",
        "device",
        "dtype",
        "no_grad",
        "enable_grad",
        "set_grad_enabled",
        "inference_mode",
    ] {
        let class = module.getattr(name)?.cast_into::<PyType>()?;
        missing::add_missing_members(&class, &format!("torch.{name}"))?;
    }
    for (name, path) in [
        ("Node", "torch.autograd.graph.Node"),
        ("RemovableHandle", "torch.utils.hooks.RemovableHandle"),
    ] {
        missing::add_missing_members(&module.getattr(name)?.cast_into::<PyType>()?, path)?;
    }
    mps::init(module)?;
    cuda::init(module)?;
    cpu::init(module)?;
    accelerator::init(module)?;
    let mut functions = utils::tensor_new::bindings();
    functions.extend(functional::bindings());
    add_functions(module, "_VariableFunctions", Place::Torch, functions)?;
    add_functions(module, "_nn", Place::Nn, Vec::new())?;
    add_functions(module, "_special", Place::Special, Vec::new())?;
    add_functions(module, "_linalg", Place::Linalg, Vec::new())?;
    add_functions(module, "_fft", Place::Fft, Vec::new())?;
    let functions = module.getattr("_VariableFunctions")?.cast_into::<PyModule>()?;
    functional::init(module)?;
    windows::init(module)?;
    utils::tensor_numpy::init(&functions)?;
    utils::dlpack::init(&functions)?;
    nn::init(module)?;
    let attention = module.getattr("_modules")?.getattr("MultiheadAttention")?;
    missing::add_missing_members(&attention.cast_into::<PyType>()?, "torch.nn.MultiheadAttention")?;
    optim::init(module)?;
    utils::data::init(module)?;
    let types = add_module(module, "_return_types")?;
    for ty in &generated::RETURN_TYPES {
        types.add(ty.name(), ty.class(py)?)?;
    }
    Ok(())
}
