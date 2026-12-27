// SPDX-License-Identifier: BSD-3-Clause

//! `torch.nn.Parameter`: a tensor that a module lists among its parameters. `torch.nn.Buffer` marks a
//! tensor that the module shall list among its buffers.
//!
//! The class is made here and not in Rust alone, because a slot of a tensor keeps the class of its
//! object. So a parameter that comes back from an optimizer or a file is a `Parameter` again.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::without_gil;
use crate::python_variable::{Class, is_tensor, remember, tensor_class, wrap, wrap_with_class};
use crate::utils::disable_torch_function::method;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use torch2rust::nn::{Parameter, ParameterOpts};
use torch2rust::{MemoryFormat, Tensor, try_empty};
use torch2rust_aten::ops;

/// `Parameter(data=None, requires_grad=True)`.
fn new<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let class = r.required(0)?;
    let class = crate::autograd::python_variable_methods::check_subtype(&class)?;
    let data = r.optional_tensor(1)?;
    let opts = ParameterOpts { requires_grad: r.get(2)? };
    let parameter = without_gil(r.py(), || {
        let data =
            data.as_deref().map_or_else(|| try_empty(&[0i64][..]), |d| Ok(d.shallow_clone()))?;
        Parameter::try_new_opts(data, opts).map(Tensor::from)
    })?;
    wrap_with_class(parameter, class)
}

/// `Parameter.__repr__`.
fn repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let text = crate::autograd::python_variable_methods::repr(r.self_object())?;
    Ok(format!("Parameter containing:\n{text}").into_pyobject(r.py())?.into_any())
}

/// `Parameter.__deepcopy__`, which copies neither the gradient nor attributes.
fn deepcopy<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (object, tensor) = (r.self_object(), r.self_tensor());
    let memo = r.required(0)?;
    let id = object.as_ptr() as usize;
    if memo.contains(id)? {
        return memo.get_item(id);
    }
    let data = without_gil(r.py(), || {
        ops::clone::call(&ops::detach::call(tensor)?, Some(MemoryFormat::Preserve))
    })?;
    let copy = object.get_type().call1((wrap(r.py(), data)?, tensor.requires_grad()))?;
    memo.set_item(id, &copy)?;
    Ok(copy)
}

/// `Buffer(data=None, *, persistent=True)`: a tensor with the mark that `Module.__setattr__` looks for.
fn new_buffer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let data = r.optional_tensor(1)?;
    let tensor = without_gil(r.py(), || {
        let Some(data) = data.as_deref() else { return try_empty(&[0i64][..]) };
        ops::requires_grad_::call(&ops::detach::call(data)?, data.requires_grad())
    })?;
    let buffer = wrap(r.py(), tensor)?;
    buffer.setattr("persistent", r.truth(2)?)?;
    buffer.setattr("_is_buffer", true)?;
    Ok(buffer)
}

/// `isinstance(x, Buffer)`.
#[pyfunction]
fn is_buffer(class: &Bound<'_, PyAny>, object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let _ = class;
    let mark = if is_tensor(object) { object.getattr_opt("_is_buffer")? } else { None };
    mark.map_or(Ok(false), |mark| mark.is_truthy())
}

fn init_buffer(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let check = method(py, wrap_pyfunction!(is_buffer, module)?.into_any())?;
    let namespace = PyDict::new(py);
    namespace.set_item("__module__", "torch2rust.nn.parameter")?;
    namespace.set_item("__instancecheck__", check)?;
    let ty = py.get_type::<PyType>();
    let meta = ty.call1(("_BufferMeta", (&ty,), namespace))?;
    let new: &'static Binding = binding!(
        Torch,
        c"__new__",
        ["__new__(PyObject* cls, Tensor? data=None, *, PyObject* persistent=True)"],
        new_buffer
    );
    let namespace = PyDict::new(py);
    namespace.set_item("__module__", "torch2rust.nn.parameter")?;
    let doc = "A tensor that becomes a buffer of the module to which it is assigned.\n\nWith \
               `persistent=False`, the `state_dict` does not have it.\n";
    namespace.set_item("__doc__", doc)?;
    namespace.set_item("__new__", new.function(py, "torch2rust.nn.parameter")?)?;
    module.add("Buffer", meta.call1(("Buffer", (tensor_class(py),), namespace))?)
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
    let doc = "A tensor that a module learns. Assigned to an attribute of a module, it belongs to its \
               `parameters()`.\n";
    namespace.set_item("__doc__", doc)?;
    let new = new.function(py, "torch2rust.nn.parameter")?;
    namespace.set_item("__new__", new)?;
    namespace.set_item("__torch_function__", module.getattr("_disabled_torch_function_impl")?)?;
    let class = py.get_type::<PyType>().call1(("Parameter", (tensor_class(py),), namespace))?;
    let class = class.cast_into::<PyType>()?;
    repr.add_to_class(&class)?;
    let copy: &'static Binding =
        binding!(Tensor, c"__deepcopy__", ["__deepcopy__(PyObject* memo)"], deepcopy);
    copy.add_to_class(&class)?;
    module.add("Parameter", &class)?;
    remember(class, Class::Parameter);
    init_buffer(module)?;
    uninitialized::init(module)
}

pub(crate) mod uninitialized;
