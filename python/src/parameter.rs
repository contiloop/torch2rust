// SPDX-License-Identifier: BSD-3-Clause

//! `torch.nn.Parameter`: a tensor that a module lists among its parameters.
//!
//! The class is made here and not in Rust alone, because a slot of a tensor keeps the class of its
//! object. So a parameter that comes back from an optimizer or a file is a `Parameter` again.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::without_gil;
use crate::python_variable::{Class, parameter_class, remember, tensor_class, wrap_with_class};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};
use torch2rust::nn::{Parameter, ParameterOpts};
use torch2rust::{Tensor, try_empty};

/// `Parameter(data=None, requires_grad=True)`.
fn new<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let class = r.required(0)?;
    let class = class.cast::<PyType>()?;
    let data = r.optional_tensor(1)?;
    let opts = ParameterOpts { requires_grad: r.get(2)? };
    let parameter = without_gil(r.py(), || {
        let data =
            data.as_deref().map_or_else(|| try_empty(&[0i64][..]), |d| Ok(d.shallow_clone()))?;
        Parameter::try_new_opts(data, opts).map(Tensor::from)
    })?;
    wrap_with_class(parameter, &class)
}

/// `Parameter.__repr__`.
fn repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let text = crate::autograd::python_variable_methods::repr(r.self_object())?;
    Ok(format!("Parameter containing:\n{text}").into_pyobject(r.py())?.into_any())
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let new: &'static Binding = binding!(
        Torch,
        c"__new__",
        ["__new__(PyObject* cls, Tensor? data=None, bool requires_grad=True)"],
        new
    );
    let repr: &'static Binding =
        binding!(Tensor, c"__repr__", ["__repr__(*, std::string? tensor_contents=None)"], repr);
    let namespace = PyDict::new(py);
    namespace.set_item("__module__", "torch2rust.nn.parameter")?;
    namespace.set_item("__slots__", PyTuple::empty(py))?;
    let new = new.function(py, "torch2rust.nn.parameter")?;
    namespace.set_item("__new__", new)?;
    namespace.set_item("__torch_function__", module.getattr("_disabled_torch_function_impl")?)?;
    let class = py.get_type::<PyType>().call1(("Parameter", (tensor_class(py),), namespace))?;
    let class = class.cast_into::<PyType>()?;
    repr.add_to_class(&class)?;
    module.add("Parameter", &class)?;
    remember(class, Class::Parameter);
    let _ = parameter_class;
    Ok(())
}
