// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/utils/disable_torch_function.h
//   partial torch/csrc/utils/disable_torch_function.cpp (missing: modes, __torch_dispatch__)
//   replaced torch/csrc/utils/python_torch_function_mode.h

//! `__torch_function__`: a class that takes the place of tensors can bring its own versions of the
//! functions.
//!
//! When an argument of a function belongs to such a class, the parser does not call the operator but the
//! method `__torch_function__` of the class, with the function that the user has called. A subclass of
//! `Tensor` inherits the one of `Tensor`, which calls the function as usual and gives the results the
//! class. `Parameter` has a marked one that nobody calls.

use crate::python_variable::{as_tensor, tensor_class};
use crate::utils::python_arg_parser::{CallArguments, Overloaded};
use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyDict, PyEllipsis, PyFloat, PyInt, PyList, PyNone, PySlice,
    PyString, PyTuple, PyType,
};
use std::cell::Cell;

thread_local! {
    /// Set while the `__torch_function__` of `Tensor` runs the function itself.
    static IS_DISABLED: Cell<bool> = const { Cell::new(false) };

    /// Set for the same time. The context manager does not change it.
    static IS_RUNNING: Cell<bool> = const { Cell::new(false) };
}

/// A tensor of PyTorch among ours, or one of ours in a function of PyTorch. Both have a
/// `__torch_function__` that calls the same function again, which would never end.
fn two_packages() -> PyErr {
    PyTypeError::new_err(
        "torch2rust and PyTorch cannot compute with the tensors of each other. Convert them with \
         `torch2rust.from_numpy(x.numpy())` or `torch.from_numpy(x.numpy())`.",
    )
}

/// Whether the object is a tensor of PyTorch, if the program has imported that.
fn is_tensor_of_pytorch(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = object.py();
    let modules = py.import(intern!(py, "sys"))?.getattr(intern!(py, "modules"))?;
    let Ok(torch) = modules.get_item(intern!(py, "torch")) else { return Ok(false) };
    match torch.getattr_opt(intern!(py, "Tensor"))? {
        // A program may have given torch2rust this name.
        Some(class) if !class.is(tensor_class(py)) => object.is_instance(&class),
        _ => Ok(false),
    }
}

/// `torch._C.DisableTorchFunctionSubclass`: within the context, the functions ignore the class of their
/// arguments.
#[pyclass(name = "DisableTorchFunctionSubclass", module = "torch2rust._C")]
#[derive(Default)]
pub struct DisableTorchFunction {
    previous: Option<bool>,
}

#[pymethods]
impl DisableTorchFunction {
    #[new]
    fn new() -> DisableTorchFunction {
        DisableTorchFunction::default()
    }

    fn __enter__(&mut self) {
        self.previous = Some(IS_DISABLED.replace(true));
    }

    fn __exit__(
        &mut self,
        _type: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) {
        IS_DISABLED.set(self.previous.take().unwrap_or(false));
    }
}

/// The one that `Parameter` has: it is never called.
#[pyfunction]
#[pyo3(signature = (func, types, args=None, kwargs=None))]
fn _disabled_torch_function_impl<'py>(
    func: &Bound<'py, PyAny>,
    types: &Bound<'py, PyAny>,
    args: Option<Bound<'py, PyTuple>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = types;
    let args = args.unwrap_or_else(|| PyTuple::empty(func.py()));
    let previous = (IS_DISABLED.replace(true), IS_RUNNING.replace(true));
    let result = func.call(args, kwargs);
    IS_DISABLED.set(previous.0);
    IS_RUNNING.set(previous.1);
    result
}

fn disabled_implementation(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static IMPLEMENTATION: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let make =
        || PyResult::Ok(wrap_pyfunction!(_disabled_torch_function_impl, py)?.into_any().unbind());
    Ok(IMPLEMENTATION.get_or_try_init(py, make)?.bind(py))
}

/// Whether the object is of a class of Python itself, which has no functions for tensors.
fn is_basic_python_type(object: &Bound<'_, PyAny>) -> bool {
    object.is_exact_instance_of::<PyInt>()
        || object.is_exact_instance_of::<PyFloat>()
        || object.is_exact_instance_of::<PyList>()
        || object.is_exact_instance_of::<PyTuple>()
        || object.is_exact_instance_of::<PyString>()
        || object.is_exact_instance_of::<PyBool>()
        || object.is_exact_instance_of::<PyNone>()
        || object.is_exact_instance_of::<PyDict>()
        || object.is_exact_instance_of::<PySlice>()
        || object.is_exact_instance_of::<PyEllipsis>()
        || object.is_exact_instance_of::<PyBytes>()
        || object.is_exact_instance_of::<PyComplex>()
}

/// `check_has_torch_function`. The caller has looked for a plain tensor before, because that is the
/// usual argument.
#[inline]
pub fn has_torch_function(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    if is_basic_python_type(object) || IS_DISABLED.get() {
        return Ok(false);
    }
    has_own_functions(object)
}

fn has_own_functions(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = object.py();
    if object.is_instance_of::<PyType>() {
        return Ok(false);
    }
    let class = object.get_type();
    let Some(method) = class.getattr_opt(intern!(py, "__torch_function__"))? else {
        return Ok(false);
    };
    Ok(!method.is(disabled_implementation(py)?))
}

/// Calls the `__torch_function__` of the arguments instead of the function.
pub fn handle_torch_function<'py>(
    function: &Bound<'py, PyAny>,
    self_: Option<&Bound<'py, PyAny>>,
    call: &CallArguments<'_, 'py>,
    overloaded: &Overloaded,
) -> PyResult<Bound<'py, PyAny>> {
    let py = function.py();
    let mut args: Vec<Bound<'py, PyAny>> = self_.into_iter().cloned().collect();
    args.extend(call.positional().map(|object| object.to_owned()));
    let args = PyTuple::new(py, args)?;
    let kwargs = PyDict::new(py);
    for (name, value) in call.keywords() {
        kwargs.set_item(name, value)?;
    }
    dispatch(function, &args, &kwargs, overloaded)
}

/// `handle_torch_function_no_python_arg_parser`.
pub fn dispatch<'py>(
    function: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    kwargs: &Bound<'py, PyDict>,
    overloaded: &Overloaded,
) -> PyResult<Bound<'py, PyAny>> {
    let py = function.py();
    let types = PyTuple::new(
        py,
        overloaded.iter().map(|object| object.bind(py).get_type()).collect::<Vec<_>>(),
    )?;
    for object in overloaded.iter() {
        if is_tensor_of_pytorch(object.bind(py))? {
            return Err(two_packages());
        }
    }
    for object in overloaded.iter() {
        let method = object.bind(py).getattr(intern!(py, "__torch_function__"))?;
        let result = if kwargs.is_empty() {
            method.call1((function, &types, args))?
        } else {
            method.call1((function, &types, args, kwargs))?
        };
        if !result.is(py.NotImplemented()) {
            return Ok(result);
        }
    }
    let names: Vec<String> = types.iter().map(|class| class.to_string()).collect();
    Err(PyTypeError::new_err(format!(
        "no implementation found for '{function}' on types that implement __torch_function__: [{}]",
        names.join(", ")
    )))
}

/// `Tensor.__torch_function__`: calls the function and gives the resulting tensors the class.
#[pyfunction]
#[pyo3(
    signature = (cls, func, types, args=None, kwargs=None),
    text_signature = "(cls, func, types, args=(), kwargs=None)"
)]
pub fn default_torch_function<'py>(
    cls: &Bound<'py, PyType>,
    func: &Bound<'py, PyAny>,
    types: &Bound<'py, PyAny>,
    args: Option<Bound<'py, PyTuple>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    // None of our functions gets here while one of them runs.
    if IS_RUNNING.get() {
        return Err(two_packages());
    }
    for class in types.try_iter()? {
        if !cls.is_subclass(&class?)? {
            return Ok(py.NotImplemented().into_bound(py));
        }
    }
    let result = _disabled_torch_function_impl(func, types, args, kwargs)?;
    if is_nowrap(func)? { Ok(result) } else { convert(result, cls) }
}

/// A function whose first argument is the class through which a program found it.
pub fn class_method<'py>(
    py: Python<'py>,
    function: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(Bound::new(py, ClassMethod(function.unbind()))?.into_any())
}

/// Makes a function of the library a method, which the methods of Python can be without help.
pub fn method<'py>(py: Python<'py>, function: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    Ok(Bound::new(py, Method(function.unbind()))?.into_any())
}

#[pyclass(frozen)]
struct Method(Py<PyAny>);

#[pymethods]
impl Method {
    fn __get__<'py>(
        &self,
        object: Option<&Bound<'py, PyAny>>,
        _class: Option<&Bound<'py, PyAny>>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(object) = object else { return Ok(self.0.bind(py).clone()) };
        py.import("types")?.getattr("MethodType")?.call1((self.0.bind(py), object))
    }
}

/// `classmethod` of Python does not bind the functions of a library.
#[pyclass(frozen)]
struct ClassMethod(Py<PyAny>);

#[pymethods]
impl ClassMethod {
    fn __get__<'py>(
        &self,
        object: Option<&Bound<'py, PyAny>>,
        class: Option<Bound<'py, PyAny>>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let class = match (class, object) {
            (Some(class), _) => class,
            (None, Some(object)) => object.get_type().into_any(),
            (None, None) => return Err(PyTypeError::new_err("the method needs a class")),
        };
        py.import("types")?.getattr("MethodType")?.call1((self.0.bind(py), class))
    }
}

/// Properties whose tensors keep their own class (`get_default_nowrap_functions`).
fn is_nowrap(function: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = function.py();
    let Some(owner) = function.getattr_opt(intern!(py, "__self__"))? else { return Ok(false) };
    for name in ["_base", "grad", "_grad"] {
        if let Some(property) = tensor_class(py).getattr_opt(name)?
            && owner.is(&property)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `_convert`.
fn convert<'py>(
    result: Bound<'py, PyAny>,
    class: &Bound<'py, PyType>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = result.py();
    if class.is(tensor_class(py)) {
        return Ok(result);
    }
    if as_tensor(&result).is_some() {
        if result.is_instance(class)? {
            return Ok(result);
        }
        return result.call_method1(intern!(py, "as_subclass"), (class,));
    }
    if result.is_instance_of::<PyTuple>() || result.is_instance_of::<PyList>() {
        let items = result.try_iter()?.map(|item| convert(item?, class));
        let items = PyList::new(py, items.collect::<PyResult<Vec<_>>>()?)?;
        return result.get_type().call1((items,));
    }
    Ok(result)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<DisableTorchFunction>()?;
    module.add("_disabled_torch_function_impl", disabled_implementation(module.py())?)
}
