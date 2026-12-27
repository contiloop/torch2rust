// SPDX-License-Identifier: BSD-3-Clause

//! `torch.nn.Module`.
//!
//! A module is an object of Python with the dictionaries `_parameters`, `_buffers` and `_modules`, which
//! have the objects themselves. Programs look into them, change them and override nearly every method. So
//! the methods here follow those of the original step by step, and call each other through Python where it
//! does. What does not depend on Python, such as copying an entry of a `state_dict` or the layout of
//! `repr`, comes from `torch2rust_nn`.

use crate::binding::{Binding, Object, binding};
use crate::class::{KnownClass, NewClass};
use crate::exceptions::{OrRaise, without_gil};
use crate::missing::{NotInTorch2rust, is_missing_member};
use crate::nn::hooks::{self, WrappedHook, new_handle};
use crate::python_variable::{as_tensor, is_tensor, parameter_class, tensor_of, wrap};
use crate::settings::typename;
use crate::utils::python_arg_parser::{CallArguments, PythonArgs};
use pyo3::exceptions::{
    PyAttributeError, PyException, PyFutureWarning, PyKeyError, PyNotImplementedError,
    PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PySet, PyString, PyTuple, PyType};
use pyo3::{IntoPyObjectExt, intern};
use std::ffi::CString;
use std::ptr::null_mut;
use torch2rust::nn::modules::module::{
    Conversion, IncompatibleKeys, copy_entry, fit_entry, no_tensor, repr_of_parts,
};
use torch2rust::{Device, DeviceType, ScalarType, Tensor, ToOpts};
use torch2rust_aten::to::ToOptions;
use torch2rust_autograd::no_grad;

pub static MODULE: KnownClass = KnownClass::new();

/// The place of a class in `torch.nn`, for the errors about names that are missing.
const PLACE: &str = "torch.nn.Module";

/// The end of the key under which a module saves what is no tensor.
const EXTRA_STATE_KEY: &str = "_extra_state";

/// The hooks and the like that a new module has, each in a dictionary with an order.
const HOOKS: [&str; 11] = [
    "_backward_pre_hooks",
    "_backward_hooks",
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
];

type Unit = PyResult<()>;

pub fn is_module(object: &Bound<'_, PyAny>) -> bool {
    MODULE.has(object)
}

pub fn is_parameter(object: &Bound<'_, PyAny>) -> bool {
    is_tensor(object) && object.is_instance(&parameter_class(object.py())).unwrap_or(false)
}

/// The attributes of an object (`self.__dict__`).
#[inline]
pub fn dict_of<'py>(object: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    // SAFETY: the function takes any object and returns a new reference or an error.
    unsafe {
        let dict = ffi::PyObject_GenericGetDict(object.as_ptr(), null_mut());
        Ok(Bound::from_owned_ptr_or_err(object.py(), dict)?.cast_into::<PyDict>()?)
    }
}

/// One of the dictionaries of a module, or `None` before `Module.__init__`.
fn find_place<'py>(
    dict: &Bound<'py, PyDict>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    Ok(dict.get_item(name)?.and_then(|place| place.cast_into::<PyDict>().ok()))
}

/// One of the dictionaries of a module.
pub fn place<'py>(slf: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    Ok(slf.getattr(name)?.cast_into::<PyDict>()?)
}

/// The entries of a dictionary as they are now, because what follows can change it.
pub fn entries<'py>(
    dict: &Bound<'py, PyDict>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    if dict.is_exact_instance_of::<PyDict>() {
        return Ok(dict.iter().collect());
    }
    // An `OrderedDict` has an order of its own, which only its methods know.
    dict.call_method0(intern!(dict.py(), "items"))?
        .try_iter()?
        .map(|item| item?.extract())
        .collect()
}

/// The modules directly in this one, without those that are `None`.
pub fn submodules<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    let modules = entries(&place(slf, "_modules")?)?;
    let modules = modules.into_iter().filter(|(_, module)| !module.is_none());
    modules.map(|(name, module)| Ok((name.extract()?, module))).collect()
}

fn warn(slf: &Bound<'_, PyAny>, class: &Bound<'_, PyType>, message: &str) -> Unit {
    PyErr::warn(slf.py(), class.as_any(), &CString::new(message)?, 1)
}

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

/// Calls something with the arguments of another call.
pub fn forward_call<'py>(
    function: &Bound<'py, PyAny>,
    call: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    let (args, kwargs) = pack(call)?;
    function.call(args, kwargs.as_ref())
}

/// The arguments as a tuple and a dictionary.
fn pack<'py>(
    call: CallArguments<'_, 'py>,
) -> PyResult<(Bound<'py, PyTuple>, Option<Bound<'py, PyDict>>)> {
    let positional: Vec<_> = call.positional().collect();
    let args = PyTuple::new(call.py(), positional)?;
    let mut kwargs = None;
    for (name, value) in call.keywords() {
        kwargs.get_or_insert_with(|| PyDict::new(call.py())).set_item(name, value)?;
    }
    Ok((args, kwargs))
}

/// Calls the method of the class that comes after `Module` in the order in which Python looks for methods
/// (`super().__setattr__`). Mostly that is `object`, for which there is a shorter way.
fn call_super<'py>(
    slf: &Bound<'py, PyAny>,
    method: &str,
    args: impl pyo3::call::PyCallArgs<'py>,
    of_object: impl FnOnce() -> Unit,
) -> Unit {
    let py = slf.py();
    let module = MODULE.get(py);
    let order = slf.get_type().getattr(intern!(py, "__mro__"))?.cast_into::<PyTuple>()?;
    let position = order.iter_borrowed().position(|class| class.is(module));
    if position.is_some_and(|position| position + 2 == order.len()) {
        return of_object();
    }
    let next = py.import("builtins")?.getattr("super")?.call1((module, slf))?;
    next.getattr(method)?.call1(args).map(drop)
}

/// Sets an attribute without the rules of modules.
fn set_plain<'py>(
    slf: &Bound<'py, PyAny>,
    name: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> Unit {
    call_super(slf, "__setattr__", (name, value), || {
        // SAFETY: all three pointers are those of living objects.
        let failed = unsafe {
            ffi::PyObject_GenericSetAttr(slf.as_ptr(), name.as_ptr(), value.as_ptr()) != 0
        };
        if failed { Err(PyErr::fetch(slf.py())) } else { Ok(()) }
    })
}

// Making a module.

/// `Module.__init__`.
fn init<'py>(slf: &Bound<'py, PyAny>, call: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let calls_super = slf.getattr(intern!(py, "call_super_init"))?.is_truthy()?;
    let name = || slf.get_type().name();
    if !calls_super {
        if let Some((keyword, _)) = call.keywords().next() {
            let message = format!("{}.__init__() got an unexpected keyword argument", name()?);
            return Err(PyTypeError::new_err(format!("{message} '{keyword}'")));
        }
        let count = call.positional().count();
        if count > 0 {
            return Err(PyTypeError::new_err(format!(
                "{}.__init__() takes 1 positional argument but {} were given",
                name()?,
                count + 1
            )));
        }
    }
    init_state(slf)?;
    if calls_super {
        let next = py.import("builtins")?.getattr("super")?.call1((MODULE.get(py), slf))?;
        forward_call(&next.getattr("__init__")?, call)?;
    }
    none(py)
}

/// Gives a new module its dictionaries.
pub fn init_state(slf: &Bound<'_, PyAny>) -> Unit {
    let py = slf.py();
    let ordered_dict = py.import("collections")?.getattr("OrderedDict")?;
    let dict = dict_of(slf)?;
    dict.set_item(intern!(py, "training"), true)?;
    dict.set_item(intern!(py, "_parameters"), PyDict::new(py))?;
    dict.set_item(intern!(py, "_buffers"), PyDict::new(py))?;
    dict.set_item(intern!(py, "_non_persistent_buffers_set"), PySet::empty(py)?)?;
    for (i, name) in HOOKS.into_iter().enumerate() {
        dict.set_item(name, ordered_dict.call0()?)?;
        if i == 1 {
            dict.set_item(intern!(py, "_is_full_backward_hook"), py.None())?;
        }
    }
    dict.set_item(intern!(py, "_modules"), PyDict::new(py))
}

/// Fails for a name under which nothing can be registered.
fn check_name<'py>(
    slf: &Bound<'py, PyAny>,
    kind: &str,
    name: &Bound<'py, PyAny>,
    known: &Bound<'py, PyDict>,
) -> Unit {
    let Ok(text) = name.extract::<String>() else {
        let given = typename(name)?;
        let message = format!("{kind} name should be a string. Got {given}");
        return Err(PyTypeError::new_err(message));
    };
    if text.contains('.') {
        return Err(PyKeyError::new_err(if kind == "module" {
            format!("module name can't contain \".\", got: {text}")
        } else {
            format!("{kind} name can't contain \".\"")
        }));
    }
    if text.is_empty() {
        return Err(PyKeyError::new_err(format!("{kind} name can't be empty string \"\"")));
    }
    if slf.hasattr(name.cast::<PyString>()?)? && !known.contains(name)? {
        return Err(PyKeyError::new_err(format!("attribute '{text}' already exists")));
    }
    Ok(())
}

fn before_init(what: &str) -> PyErr {
    PyAttributeError::new_err(format!("cannot assign {what} before Module.__init__() call"))
}

/// `Module.register_buffer`.
fn register_buffer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let (name, tensor) = (r.required(0)?, r.object(1).map(|tensor| tensor.to_owned()));
    let is_persistent = r.truth(2)?;
    let tensor = tensor.map_or_else(|| none(py), Ok)?;
    let buffers = find_place(&dict_of(slf)?, intern!(py, "_buffers"))?;
    let buffers = buffers.ok_or_else(|| before_init("buffer"))?;
    check_name(slf, "buffer", &name, &buffers)?;
    if !tensor.is_none() && !is_tensor_like(&tensor)? {
        return Err(PyTypeError::new_err(format!(
            "cannot assign '{}' object to buffer '{name}' (torch Tensor or None required)",
            typename(&tensor)?
        )));
    }
    let tensor = super::global_hooks::replace("_buffer_registration_hooks", slf, &name, tensor)?;
    buffers.set_item(&name, tensor)?;
    let hidden = slf.getattr(intern!(py, "_non_persistent_buffers_set"))?;
    hidden.call_method1(if is_persistent { "discard" } else { "add" }, (name,))?;
    none(py)
}

/// A tensor, or an object that brings its own versions of the functions.
fn is_tensor_like(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(is_tensor(object) || object.hasattr(intern!(object.py(), "__torch_function__"))?)
}

/// `Module.register_parameter`.
fn register_parameter<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let (name, param) = (r.required(0)?, r.object(1));
    let parameters = find_place(&dict_of(slf)?, intern!(py, "_parameters"))?;
    let parameters = parameters.ok_or_else(|| before_init("parameter"))?;
    check_name(slf, "parameter", &name, &parameters)?;
    if let Some(param) = param.filter(|param| !param.is_none()) {
        if !is_parameter(&param) {
            return Err(PyTypeError::new_err(format!(
                "cannot assign '{}' object to parameter '{name}' (torch.nn.Parameter or None required)",
                typename(&param)?
            )));
        }
        let tensor = tensor_of(&param);
        if !without_gil(py, || Ok(tensor.is_leaf()))? {
            return Err(PyValueError::new_err(format!(
                "Cannot assign non-leaf Tensor to parameter '{name}'. Model parameters must be created \
                 explicitly. To express '{name}' as a function of another Tensor, compute the value in \
                 the forward() method."
            )));
        }
        let param = super::global_hooks::replace(
            "_parameter_registration_hooks",
            slf,
            &name,
            param.to_owned(),
        )?;
        parameters.set_item(name, param)?;
    } else {
        parameters.set_item(name, py.None())?;
    }
    none(py)
}

/// `Module.add_module`.
fn add_module<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let (name, module) = (r.required(0)?, r.object(1));
    if let Some(module) = module.filter(|module| !module.is_none() && !is_module(module)) {
        let message = format!("{} is not a Module subclass", typename(&module)?);
        return Err(PyTypeError::new_err(message));
    }
    let modules = place(slf, "_modules")?;
    check_name(slf, "module", &name, &modules)?;
    let value = module.map_or_else(|| none(py), |module| Ok(module.to_owned()))?;
    let value = super::global_hooks::replace("_module_registration_hooks", slf, &name, value)?;
    modules.set_item(name, value)?;
    none(py)
}

/// `Module.register_module`.
fn register_module<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let module = r.object(1).map(|module| module.to_owned());
    r.self_object().call_method1(intern!(r.py(), "add_module"), (r.required(0)?, module))
}

// Attributes.

/// `Module.__getattr__`, which Python calls for a name that it does not find elsewhere.
fn get_attribute<'py>(
    slf: &Bound<'py, PyAny>,
    call: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let Some(name) = call.positional().next() else {
        return Err(PyTypeError::new_err("__getattr__() needs a name"));
    };
    let dict = dict_of(slf)?;
    for place in [intern!(py, "_parameters"), intern!(py, "_buffers"), intern!(py, "_modules")] {
        if let Some(place) = find_place(&dict, place)?
            && let Some(value) = place.get_item(name)?
        {
            return Ok(value);
        }
    }
    Err(no_attribute(slf, &name.to_string())?)
}

#[cold]
fn no_attribute(slf: &Bound<'_, PyAny>, name: &str) -> PyResult<PyErr> {
    if is_missing_member(PLACE, name) {
        return Ok(NotInTorch2rust::error(&format!("{PLACE}.{name}")));
    }
    let class = slf.get_type().name()?;
    let place = format!("torch.nn.{class}");
    if is_missing_member(&place, name) {
        return Ok(NotInTorch2rust::error(&format!("{place}.{name}")));
    }
    Ok(PyAttributeError::new_err(format!("'{class}' object has no attribute '{name}'")))
}

/// `Module.__setattr__`.
fn set_attribute<'py>(
    slf: &Bound<'py, PyAny>,
    call: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let mut args = call.positional();
    let (Some(name), Some(value)) = (args.next(), args.next()) else {
        return Err(PyTypeError::new_err("__setattr__() needs a name and a value"));
    };
    let (name, value) = (&*name, &*value);
    let dict = dict_of(slf)?;
    let parameters = find_place(&dict, intern!(py, "_parameters"))?;
    // Takes the name from the places where something else could have it.
    let remove = |others: [&str; 2]| -> Unit {
        for place in [dict.clone(), place(slf, others[0])?, place(slf, others[1])?] {
            if place.contains(name)? {
                place.del_item(name)?;
            }
        }
        let hidden = slf.getattr(intern!(py, "_non_persistent_buffers_set"))?;
        hidden.call_method1(intern!(py, "discard"), (name,)).map(drop)
    };
    let refuse = |what: &str, wanted: &str| -> PyResult<PyErr> {
        let given = typename(value)?;
        Ok(PyTypeError::new_err(format!("cannot assign '{given}' as {what} '{name}' ({wanted})")))
    };
    if is_parameter(value) {
        if parameters.is_none() {
            return Err(before_init("parameters"));
        }
        remove(["_buffers", "_modules"])?;
        return slf.call_method1(intern!(py, "register_parameter"), (name, value));
    }
    if let Some(parameters) = &parameters
        && parameters.contains(name)?
    {
        if !value.is_none() {
            return Err(refuse("parameter", "torch.nn.Parameter or None expected")?);
        }
        return slf.call_method1(intern!(py, "register_parameter"), (name, value));
    }
    let modules = find_place(&dict, intern!(py, "_modules"))?;
    if is_module(value) {
        let modules = modules.ok_or_else(|| before_init("module"))?;
        remove(["_parameters", "_buffers"])?;
        let value =
            super::global_hooks::replace("_module_registration_hooks", slf, name, value.clone())?;
        modules.set_item(name, value)?;
        return none(py);
    }
    if let Some(modules) = &modules
        && modules.contains(name)?
    {
        if !value.is_none() {
            return Err(refuse("child module", "torch.nn.Module or None expected")?);
        }
        let value =
            super::global_hooks::replace("_module_registration_hooks", slf, name, value.clone())?;
        modules.set_item(name, value)?;
        return none(py);
    }
    // An `nn.Buffer`, which becomes one by being assigned.
    let new_buffer =
        if is_tensor(value) { value.getattr_opt(intern!(py, "_is_buffer"))? } else { None };
    let new_buffer = new_buffer.map_or(Ok(false), |mark| mark.is_truthy())?;
    if let Some(buffers) = find_place(&dict, intern!(py, "_buffers"))?
        && (new_buffer || buffers.contains(name)?)
    {
        if !value.is_none() && !is_tensor_like(value)? {
            return Err(refuse("buffer", "torch.nn.Buffer, torch.Tensor or None expected")?);
        }
        let hidden = slf.getattr(intern!(py, "_non_persistent_buffers_set"))?;
        let is_persistent = if new_buffer {
            value.getattr(intern!(py, "persistent"))?.is_truthy()?
        } else {
            !hidden.contains(name)?
        };
        let register = slf.getattr(intern!(py, "register_buffer"))?;
        // An override can lack the argument, which only matters if it is not the default.
        return if is_persistent && !is_own_method(slf, "register_buffer")? {
            register.call1((name, value))
        } else {
            register.call1((name, value, is_persistent))
        };
    }
    set_plain(slf, name, value)?;
    none(py)
}

/// Whether the class of the object has not overridden a method of `Module`.
fn is_own_method(slf: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    Ok(slf.get_type().getattr(name)?.is(&MODULE.get(slf.py()).getattr(name)?))
}

/// `Module.__delattr__`.
fn delete_attribute<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, name) = (r.py(), r.self_object(), r.required(0)?);
    for (i, place_name) in ["_parameters", "_buffers", "_modules"].into_iter().enumerate() {
        let place = place(slf, place_name)?;
        if place.contains(&name)? {
            place.del_item(&name)?;
            if i == 1 {
                let hidden = slf.getattr(intern!(py, "_non_persistent_buffers_set"))?;
                hidden.call_method1(intern!(py, "discard"), (&name,))?;
            }
            return none(py);
        }
    }
    call_super(slf, "__delattr__", (&name,), || {
        // SAFETY: both pointers are those of living objects, and a null value deletes the attribute.
        let failed =
            unsafe { ffi::PyObject_GenericSetAttr(slf.as_ptr(), name.as_ptr(), null_mut()) != 0 };
        if failed { Err(PyErr::fetch(py)) } else { Ok(()) }
    })?;
    none(py)
}

/// `Module.__dir__`.
pub fn dir<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let class_names = slf.get_type().dir()?;
    let mut names: Vec<String> =
        class_names.iter().map(|name| name.extract()).collect::<PyResult<_>>()?;
    let mut add = |place: &Bound<'py, PyDict>| -> Unit {
        for name in place.keys() {
            names.push(name.extract()?);
        }
        Ok(())
    };
    add(&dict_of(slf)?)?;
    for name in ["_parameters", "_modules", "_buffers"] {
        add(&place(slf, name)?)?;
    }
    // Names such as `0` cannot be written after a dot.
    names.retain(|name| !name.starts_with(|c: char| c.is_ascii_digit()));
    names.sort();
    names.into_bound_py_any(r.py())
}

// Finding what is in a module.

/// `Module.get_submodule`.
fn get_submodule<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let target: String = r.text(0)?;
    let mut module = r.self_object().clone();
    for name in target.split('.').filter(|_| !target.is_empty()) {
        module = attribute_of(&module, name)?;
        if !is_module(&module) {
            return Err(PyAttributeError::new_err(format!("`{name}` is not an nn.Module")));
        }
    }
    Ok(module)
}

fn attribute_of<'py>(module: &Bound<'py, PyAny>, name: &str) -> PyResult<Object<'py>> {
    match module.getattr_opt(name)? {
        Some(value) => Ok(value),
        None => {
            let class = module.call_method0("_get_name")?;
            Err(PyAttributeError::new_err(format!("{class} has no attribute `{name}`")))
        }
    }
}

/// The module that has the target, and the last part of its name.
fn owner_of<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<(Object<'py>, String)> {
    let target: String = r.text(0)?;
    let (path, name) = target.rsplit_once('.').unwrap_or(("", &target));
    let module = r.self_object().call_method1(intern!(r.py(), "get_submodule"), (path,))?;
    Ok((module, name.to_owned()))
}

/// `Module.set_submodule`.
fn set_submodule<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let module = r.required(1)?;
    if r.text(0)?.is_empty() {
        return Err(PyValueError::new_err("Cannot set the submodule without a target name!"));
    }
    if !is_module(&module) {
        let message = format!("`module` is not an nn.Module, found {}", module.get_type());
        return Err(PyValueError::new_err(message));
    }
    let (parent, name) = owner_of(r)?;
    match parent.getattr_opt(&*name)? {
        None if r.truth(2)? => {
            attribute_of(&parent, &name)?;
        }
        Some(old) if !is_module(&old) => {
            return Err(PyAttributeError::new_err(format!("`{name}` is not an nn.Module")));
        }
        _ => {}
    }
    parent.setattr(&*name, module)?;
    none(r.py())
}

/// `Module.get_parameter`.
fn get_parameter<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (module, name) = owner_of(r)?;
    let parameter = attribute_of(&module, &name)?;
    if !is_parameter(&parameter) {
        return Err(PyAttributeError::new_err(format!("`{name}` is not an nn.Parameter")));
    }
    Ok(parameter)
}

/// `Module.get_buffer`.
fn get_buffer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (module, name) = owner_of(r)?;
    let buffer = attribute_of(&module, &name)?;
    if !place(&module, "_buffers")?.contains(&*name)? {
        return Err(PyAttributeError::new_err(format!("`{name}` is not a buffer")));
    }
    Ok(buffer)
}

fn iterator<'py, T: IntoPyObject<'py>>(py: Python<'py>, items: Vec<T>) -> PyResult<Object<'py>> {
    Ok(PyList::new(py, items)?.try_iter()?.into_any())
}

fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() { name.to_owned() } else { format!("{prefix}.{name}") }
}

/// `Module._named_members` for one of the dictionaries. `None` and what has come before is left out.
fn named_members<'py>(r: &PythonArgs<'_, 'py>, dict: &str) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let prefix: String = r.text(0)?;
    let (recurse, remove_duplicate) = (r.truth(1)?, r.truth(2)?);
    let modules: Vec<(String, Bound<'py, PyAny>)> = if recurse {
        let options = PyDict::new(py);
        options.set_item(intern!(py, "prefix"), &prefix)?;
        options.set_item(intern!(py, "remove_duplicate"), remove_duplicate)?;
        let modules = slf.call_method(intern!(py, "named_modules"), (), Some(&options))?;
        modules.try_iter()?.map(|item| item?.extract()).collect::<PyResult<_>>()?
    } else {
        vec![(prefix, slf.clone())]
    };
    let mut seen = std::collections::HashSet::new();
    let mut members = Vec::new();
    for (prefix, module) in modules {
        for (name, value) in entries(&place(&module, dict)?)? {
            if value.is_none() || (remove_duplicate && !seen.insert(value.as_ptr() as usize)) {
                continue;
            }
            members.push((join(&prefix, &name.extract::<String>()?), value));
        }
    }
    iterator(py, members)
}

fn named_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    named_members(r, "_parameters")
}

fn named_buffers<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    named_members(r, "_buffers")
}

/// The second parts of what another method lists.
fn values_of<'py>(r: &PythonArgs<'_, 'py>, method: &str, option: &str) -> PyResult<Object<'py>> {
    let options = PyDict::new(r.py());
    options.set_item(option, r.truth(0)?)?;
    let items = r.self_object().call_method(method, (), Some(&options))?;
    let values = items.try_iter()?.map(|item| item?.get_item(1));
    iterator(r.py(), values.collect::<PyResult<Vec<_>>>()?)
}

fn parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    values_of(r, "named_parameters", "recurse")
}

fn buffers<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    values_of(r, "named_buffers", "recurse")
}

fn modules<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    values_of(r, "named_modules", "remove_duplicate")
}

fn named_children<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let mut seen = std::collections::HashSet::new();
    let mut children = submodules(r.self_object())?;
    children.retain(|(_, child)| seen.insert(child.as_ptr() as usize));
    iterator(r.py(), children)
}

/// What `children` lists.
fn children_of<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Vec<Object<'py>>> {
    let children = slf.call_method0(intern!(slf.py(), "named_children"))?;
    children.try_iter()?.map(|item| item?.get_item(1)).collect()
}

fn children<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    iterator(r.py(), children_of(r.self_object())?)
}

/// `Module.named_modules`. `memo` is a set of those that have come before.
fn named_modules<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let memo = match r.object(0) {
        Some(memo) => memo.to_owned(),
        None => PySet::empty(py)?.into_any(),
    };
    let (prefix, remove_duplicate) = (r.text(1)?, r.truth(2)?);
    if memo.contains(slf)? {
        return iterator(py, Vec::<Object<'py>>::new());
    }
    if remove_duplicate {
        memo.call_method1(intern!(py, "add"), (slf,))?;
    }
    let mut modules = vec![(&prefix, slf).into_bound_py_any(py)?];
    for (name, module) in submodules(slf)? {
        let args = (&memo, join(&prefix, &name), remove_duplicate);
        let inner = module.call_method1(intern!(py, "named_modules"), args)?;
        for item in inner.try_iter()? {
            modules.push(item?);
        }
    }
    iterator(py, modules)
}

// Changing all of a module.

/// `Module.apply`.
fn apply<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, function) = (r.self_object(), r.required(0)?);
    for child in children_of(slf)? {
        child.call_method1(intern!(r.py(), "apply"), (&function,))?;
    }
    function.call1((slf,))?;
    Ok(slf.clone())
}

/// Replaces the memory of a tensor by that of another one, so that its object stays.
fn set_data(object: &Bound<'_, PyAny>, data: &Bound<'_, PyAny>) -> Unit {
    let tensor = tensor_of(object);
    let Some(data) = as_tensor(data) else {
        let message = format!("Variable data has to be a tensor, but got {}", typename(data)?);
        return Err(PyTypeError::new_err(message));
    };
    without_gil(object.py(), || tensor.try_set_data(data))
}

fn compatible_data(original: &Tensor, converted: &Bound<'_, PyAny>) -> PyResult<bool> {
    let data = as_tensor(converted).ok_or_else(|| PyTypeError::new_err("expected a Tensor"))?;
    without_gil(converted.py(), || {
        Ok(original.as_impl().has_compatible_shallow_copy_type(data.key_set()))
    })
}

/// `Module._apply`: gives every parameter, its gradient and every buffer what the function returns.
fn apply_to_tensors<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, function) = (r.py(), r.self_object(), r.required(0)?);
    if r.truth(1)? {
        for child in children_of(slf)? {
            child.call_method1(intern!(py, "_apply"), (&function,))?;
        }
    }
    let convert = |tensor: &Bound<'py, PyAny>| {
        let _guard = no_grad();
        function.call1((tensor,))
    };
    let parameters = place(slf, "_parameters")?;
    for (name, parameter) in entries(&parameters)? {
        if parameter.is_none() {
            continue;
        }
        let converted = convert(&parameter)?;
        let original = tensor_of(&parameter);
        let grad = original.grad();
        // Moving to or from meta changes the tensor implementation. In that case
        // PyTorch replaces the parameter instead of assigning incompatible data.
        let target = if compatible_data(original, &converted)? {
            set_data(&parameter, &converted)?;
            parameter
        } else {
            let replacement = parameter_class(py).call1((converted, original.requires_grad()))?;
            parameters.set_item(name, &replacement)?;
            replacement
        };
        if let Some(grad) = grad {
            let grad = wrap(py, grad)?;
            let applied = convert(&grad)?;
            if compatible_data(tensor_of(&grad), &applied)? {
                set_data(&grad, &applied)?;
            } else {
                let requires_grad = tensor_of(&grad).requires_grad();
                target
                    .setattr("grad", applied.call_method1("requires_grad_", (requires_grad,))?)?;
            }
        }
    }
    let buffers = place(slf, "_buffers")?;
    for (name, buffer) in entries(&buffers)? {
        if !buffer.is_none() {
            let converted = function.call1((&buffer,))?;
            if crate::parameter::uninitialized::is_lazy(&buffer) {
                set_data(&buffer, &converted)?;
            } else {
                buffers.set_item(name, converted)?;
            }
        }
    }
    Ok(slf.clone())
}

/// The function that `Module.to` and the like give to `_apply`.
#[pyclass(frozen)]
struct Converter(Transform);

enum Transform {
    Convert(Conversion),
    Cast(ToOptions),
    Empty(Option<Device>),
    Share,
}

#[pymethods]
impl Converter {
    fn __call__<'py>(&self, tensor: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        let py = tensor.py();
        let Some(source) = as_tensor(tensor) else {
            return Err(PyTypeError::new_err(format!(
                "expected a tensor, not {}",
                typename(tensor)?
            )));
        };
        if crate::parameter::uninitialized::is_lazy(tensor) {
            match self.0 {
                Transform::Share => return tensor.call_method0("share_memory_"),
                Transform::Cast(_) | Transform::Empty(_) => {
                    return Err(PyValueError::new_err(
                        "Attempted to use an uninitialized parameter",
                    ));
                }
                Transform::Convert(_) => {}
            }
        }
        let converted = without_gil(py, || match &self.0 {
            Transform::Convert(conversion) => conversion.apply(source),
            Transform::Cast(target) => source.try_to(*target),
            Transform::Empty(device) => {
                torch2rust_aten::ops::empty_like::call(source, None, None, *device, None, None)
            }
            Transform::Share => {
                crate::utils::data::share_storage(source)?;
                Ok(source.shallow_clone())
            }
        })?;
        // `Tensor.to` returns the tensor itself if there is nothing to do.
        if converted.is_same(source) { Ok(tensor.clone()) } else { wrap(py, converted) }
    }
}

fn convert_with<'py>(
    slf: &Bound<'py, PyAny>,
    target: ToOptions,
    opts: ToOpts,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let conversion = without_gil(py, || Conversion::try_new(target, opts))?;
    slf.call_method1(
        intern!(py, "_apply"),
        (Bound::new(py, Converter(Transform::Convert(conversion)))?,),
    )
}

fn share_memory<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let function = Bound::new(r.py(), Converter(Transform::Share))?;
    r.self_object().call_method1("_apply", (function,))
}

fn to_empty<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let function = Bound::new(r.py(), Converter(Transform::Empty(r.get(0)?)))?;
    let kwargs = PyDict::new(r.py());
    kwargs.set_item("recurse", r.truth(1)?)?;
    r.self_object().call_method("_apply", (function,), Some(&kwargs))
}

/// A dtype leaves the device unchanged. A legacy tensor name specifies both.
fn type_target(value: &Bound<'_, PyAny>) -> PyResult<ToOptions> {
    if let Ok(dtype) = value.cast_exact::<crate::dtype::PyDtype>() {
        return Ok(dtype.get().0.into());
    }
    let name = if value.is_instance_of::<PyString>() {
        value.extract::<String>()?
    } else if value.is_instance_of::<PyType>() {
        typename(value)?
    } else {
        return Err(PyTypeError::new_err("dtype must be a type, str, or dtype object"));
    };
    let invalid = || PyValueError::new_err(format!("invalid type: '{name}'"));
    let stem = name.strip_suffix("Tensor").ok_or_else(invalid)?;
    let (device, scalar) = if let Some(scalar) = stem.strip_prefix("torch.cuda.") {
        (DeviceType::CUDA, scalar)
    } else {
        (DeviceType::CPU, stem.strip_prefix("torch.").ok_or_else(invalid)?)
    };
    let dtype =
        ScalarType::ALL.iter().copied().find(|t| t.to_string() == scalar).ok_or_else(invalid)?;
    Ok((device, dtype).into())
}

fn cast_type<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let target = type_target(&r.required(0)?)?;
    let function = Bound::new(r.py(), Converter(Transform::Cast(target)))?;
    r.self_object().call_method1("_apply", (function,))
}

/// `Module.to`.
fn to<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (target, opts) = crate::autograd::python_variable_methods::parse_to(r)?;
    // The last argument copies even if nothing changes, which modules never do.
    convert_with(r.self_object(), target, ToOpts { copy: false, ..opts })
}

fn cpu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let target = ToOptions { device: Some(DeviceType::CPU.into()), dtype: None };
    convert_with(r.self_object(), target, ToOpts::default())
}

fn cuda<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let device = r.get::<Option<Device>>(0)?.unwrap_or(DeviceType::CUDA.into());
    if !device.is_cuda() {
        return Err(PyRuntimeError::new_err("Invalid device, must be cuda device"));
    }
    let target = ToOptions { device: Some(device), dtype: None };
    convert_with(r.self_object(), target, ToOpts::default())
}

/// `Module.float` and the like. They leave integers as they are, and complex numbers too.
macro_rules! conversions {
    ($($name:ident: $dtype:ident;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let target = ToOptions { device: None, dtype: Some(ScalarType::$dtype) };
            convert_with(r.self_object(), target, ToOpts::default())
        }
    )* };
}

conversions! {
    bfloat16: BFloat16;
    double: Double;
    float: Float;
    half: Half;
}

/// `Module.train`.
fn train<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, mode) = (r.py(), r.self_object(), r.truth(0)?);
    if r.object(0).is_some_and(|mode| !mode.is_exact_instance_of::<PyBool>()) {
        return Err(PyValueError::new_err("training mode is expected to be boolean"));
    }
    slf.setattr(intern!(py, "training"), mode)?;
    for child in children_of(slf)? {
        child.call_method1(intern!(py, "train"), (mode,))?;
    }
    Ok(slf.clone())
}

fn eval<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().call_method1(intern!(r.py(), "train"), (false,))
}

/// The parameters that the method `parameters` lists.
fn list_parameters<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Vec<Object<'py>>> {
    slf.call_method0(intern!(slf.py(), "parameters"))?.try_iter()?.collect()
}

fn requires_grad_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let requires_grad = r.truth(0)?;
    for parameter in list_parameters(r.self_object())? {
        parameter.call_method1(intern!(r.py(), "requires_grad_"), (requires_grad,))?;
    }
    Ok(r.self_object().clone())
}

fn zero_grad<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let set_to_none = r.truth(0)?;
    zero_gradients(r.py(), list_parameters(r.self_object())?, set_to_none)?;
    none(r.py())
}

/// Removes the gradients of tensors, or sets them to zero.
pub fn zero_gradients<'py>(
    py: Python<'py>,
    parameters: impl IntoIterator<Item = Object<'py>>,
    set_to_none: bool,
) -> Unit {
    let tensors: Vec<Tensor> =
        parameters.into_iter().filter_map(|p| as_tensor(&p).map(Tensor::shallow_clone)).collect();
    let opts = torch2rust::nn::ZeroGradOpts { set_to_none };
    without_gil(py, || tensors.iter().try_for_each(|tensor| opts.zero_grad(tensor)))
}

// Calling a module.

/// Fails with the message of the original for a module without `forward`.
fn forward_unimplemented<'py>(
    slf: &Bound<'py, PyAny>,
    _: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    Err(PyNotImplementedError::new_err(format!(
        "Module [{}] is missing the required \"forward\" function",
        slf.get_type().name()?
    )))
}

/// `Module.__call__`.
fn call<'py>(slf: &Bound<'py, PyAny>, call: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let dict = dict_of(slf)?;
    for hooks in [
        intern!(py, "_backward_hooks"),
        intern!(py, "_backward_pre_hooks"),
        intern!(py, "_forward_hooks"),
        intern!(py, "_forward_pre_hooks"),
    ] {
        let global = super::global_hooks::active(py, hooks.to_str()?)?
            || super::global_hooks::active(py, "_legacy_backward_hooks")?;
        let hooks = match dict.get_item(hooks)? {
            Some(hooks) => hooks,
            // A module whose `__init__` has not called that of `Module`.
            None => slf.getattr(hooks)?,
        };
        if global || hooks.is_truthy()? {
            let (args, kwargs) = pack(call)?;
            return hooks::call_with_hooks(slf, args, kwargs.unwrap_or_else(|| PyDict::new(py)));
        }
    }
    forward_call(&slf.getattr(intern!(py, "forward"))?, call)
}

/// Adds a hook to one of the dictionaries. `marks` are other dictionaries that note something about it.
fn register_hook<'py>(
    r: &PythonArgs<'_, 'py>,
    dict: &str,
    prepend: Option<usize>,
    marks: &[(&str, usize)],
) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let hooks = slf.getattr(dict)?;
    let extra: Vec<_> =
        marks.iter().map(|(name, _)| slf.getattr(*name)).collect::<PyResult<_>>()?;
    let (handle, id) = new_handle(&hooks, &extra)?;
    hooks.set_item(id, r.required(0)?)?;
    for ((_, argument), dict) in marks.iter().zip(&extra) {
        if r.truth(*argument)? {
            dict.set_item(id, true)?;
        }
    }
    if let Some(argument) = prepend
        && r.truth(argument)?
    {
        let options = PyDict::new(py);
        options.set_item("last", false)?;
        hooks.call_method("move_to_end", (id,), Some(&options))?;
    }
    Ok(handle)
}

fn register_forward_pre_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    register_hook(r, "_forward_pre_hooks", Some(1), &[("_forward_pre_hooks_with_kwargs", 2)])
}

fn register_forward_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let marks = [("_forward_hooks_with_kwargs", 2), ("_forward_hooks_always_called", 3)];
    register_hook(r, "_forward_hooks", Some(1), &marks)
}

fn register_full_backward_pre_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    register_hook(r, "_backward_pre_hooks", Some(1), &[])
}

fn register_backward_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let module = r.self_object();
    if module.getattr("_is_full_backward_hook")?.is_truthy()? {
        return Err(PyRuntimeError::new_err(
            "Cannot use both regular backward hooks and full backward hooks on a single Module.",
        ));
    }
    module.setattr("_is_full_backward_hook", false)?;
    register_hook(r, "_backward_hooks", None, &[])
}

fn register_full_backward_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let flag = r.self_object().getattr("_is_full_backward_hook")?;
    if !flag.is_none() && !flag.is_truthy()? {
        return Err(PyRuntimeError::new_err(
            "Cannot use both regular backward hooks and full backward hooks on a single Module.",
        ));
    }
    r.self_object().setattr("_is_full_backward_hook", true)?;
    register_hook(r, "_backward_hooks", Some(1), &[])
}

fn register_state_dict_pre_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    register_hook(r, "_state_dict_pre_hooks", None, &[])
}

/// Marks a hook that the public method has registered, because its result must be `None`.
const FROM_PUBLIC_API: &str = "_from_public_api";

fn is_from_public_api(hook: &Bound<'_, PyAny>) -> PyResult<bool> {
    hook.getattr_opt(FROM_PUBLIC_API)?.map_or(Ok(false), |mark| mark.is_truthy())
}

fn register_state_dict_post_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.required(0)?.setattr(FROM_PUBLIC_API, true)?;
    register_hook(r, "_state_dict_hooks", None, &[])
}

/// `Module._register_state_dict_hook`, whose hooks can return another `state_dict`.
fn register_state_dict_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    if is_from_public_api(&r.required(0)?)? {
        return Err(PyRuntimeError::new_err(
            "Cannot register the same function as the state dict post hook that was previously \
             registered via register_state_dict_post_hook",
        ));
    }
    register_hook(r, "_state_dict_hooks", None, &[])
}

fn register_load_state_dict_post_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    register_hook(r, "_load_state_dict_post_hooks", None, &[])
}

fn add_load_hook<'py>(r: &PythonArgs<'_, 'py>, with_module: bool) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let hooks = slf.getattr("_load_state_dict_pre_hooks")?;
    let (handle, id) = new_handle(&hooks, &[])?;
    let hook = WrappedHook::new(r.required(0)?, with_module.then_some(slf))?;
    hooks.set_item(id, Bound::new(py, hook)?)?;
    Ok(handle)
}

fn register_load_state_dict_pre_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    add_load_hook(r, true)
}

/// `Module._register_load_state_dict_pre_hook`.
fn register_own_load_state_dict_pre_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    add_load_hook(r, r.truth(1)?)
}

// Saving and loading.

/// Whether the class overrides `get_extra_state` or `set_extra_state`.
fn has_extra_state(slf: &Bound<'_, PyAny>, method: &str) -> PyResult<bool> {
    is_own_method(slf, method).map(|is_own| !is_own)
}

fn no_extra_state<'py>(_: &Bound<'py, PyAny>, _: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyRuntimeError::new_err(
        "this module has no extra state; a class that has some overrides this method",
    ))
}

/// The parameters and persistent buffers of a module itself.
fn local_state<'py>(
    slf: &Bound<'py, PyAny>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let hidden = slf.getattr(intern!(slf.py(), "_non_persistent_buffers_set"))?;
    let mut state = entries(&place(slf, "_parameters")?)?;
    for (name, buffer) in entries(&place(slf, "_buffers")?)? {
        if !hidden.contains(&name)? {
            state.push((name, buffer));
        }
    }
    state.retain(|(_, tensor)| !tensor.is_none());
    Ok(state)
}

/// `Module._save_to_state_dict`.
fn save_to_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let (destination, prefix) = (r.required(0)?, r.text(1)?);
    let keep_vars = r.truth(2)?;
    for (name, tensor) in local_state(slf)? {
        let tensor = if keep_vars || crate::parameter::uninitialized::is_lazy(&tensor) {
            tensor
        } else {
            tensor.call_method0(intern!(py, "detach"))?
        };
        destination.set_item(format!("{prefix}{name}"), tensor)?;
    }
    if has_extra_state(slf, "get_extra_state")? {
        let state = slf.call_method0("get_extra_state")?;
        destination.set_item(format!("{prefix}{EXTRA_STATE_KEY}"), state)?;
    }
    none(py)
}

/// `Module.state_dict(*args, destination=None, prefix='', keep_vars=False)`.
fn state_dict<'py>(slf: &Bound<'py, PyAny>, call: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let mut options: [Option<Object<'py>>; 3] = [None, None, None];
    const NAMES: [&str; 3] = ["destination", "prefix", "keep_vars"];
    for (name, value) in call.keywords() {
        let name: String = name.extract()?;
        let Some(place) = NAMES.iter().position(|known| *known == name) else {
            let message = format!("state_dict() got an unexpected keyword argument '{name}'");
            return Err(PyTypeError::new_err(message));
        };
        options[place] = Some(value.to_owned()).filter(|value| !value.is_none());
    }
    if call.positional().next().is_some() {
        let message = "Positional args are being deprecated, use kwargs instead. Refer to \
                       https://pytorch.org/docs/main/generated/torch.nn.Module.html#torch.nn.Module.state_dict \
                       for details.";
        warn(slf, &py.get_type::<PyFutureWarning>(), message)?;
        for (option, value) in options.iter_mut().zip(call.positional()) {
            if option.is_none() && !value.is_none() {
                *option = Some(value.to_owned());
            }
        }
    }
    let [destination, prefix, keep_vars] = options;
    let prefix: String = prefix.map_or(Ok(String::new()), |prefix| prefix.extract())?;
    let keep_vars = keep_vars.map_or(Ok(false), |keep_vars| keep_vars.is_truthy())?;
    let mut destination = match destination {
        Some(destination) => destination,
        None => {
            let ordered_dict = py.import("collections")?.getattr("OrderedDict")?;
            let destination = ordered_dict.call0()?;
            destination.setattr("_metadata", ordered_dict.call0()?)?;
            destination
        }
    };
    let metadata = PyDict::new(py);
    metadata.set_item("version", slf.getattr("_version")?)?;
    if let Some(all) = destination.getattr_opt("_metadata")? {
        all.set_item(prefix.strip_suffix('.').unwrap_or(&prefix), &metadata)?;
    }
    for (_, hook) in entries(&place(slf, "_state_dict_pre_hooks")?)? {
        hook.call1((slf, &prefix, keep_vars))?;
    }
    slf.call_method1("_save_to_state_dict", (&destination, &prefix, keep_vars))?;
    for (name, module) in submodules(slf)? {
        let options = PyDict::new(py);
        options.set_item("destination", &destination)?;
        options.set_item("prefix", format!("{prefix}{name}."))?;
        options.set_item("keep_vars", keep_vars)?;
        module.call_method("state_dict", (), Some(&options))?;
    }
    for (_, hook) in entries(&place(slf, "_state_dict_hooks")?)? {
        let result = hook.call1((slf, &destination, &prefix, &metadata))?;
        if result.is_none() {
            continue;
        }
        if is_from_public_api(&hook)? {
            return Err(PyRuntimeError::new_err("state_dict post-hook must return None"));
        }
        destination = result;
    }
    Ok(destination)
}

/// `Module._load_from_state_dict`, for the entries of the module itself.
pub fn load_from_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let state_dict = r.required(0)?;
    let prefix: String = r.text(1)?;
    let local_metadata = r.required(2)?;
    let strict = r.required(3)?;
    let (missing_keys, unexpected_keys) = (r.required(4)?, r.required(5)?);
    let error_msgs = r.required(6)?;
    let append = |list: &Bound<'py, PyAny>, text: String| -> Unit {
        list.call_method1(intern!(py, "append"), (text,)).map(drop)
    };
    for (_, hook) in entries(&place(slf, "_load_state_dict_pre_hooks")?)? {
        hook.call1((
            &state_dict,
            &prefix,
            &local_metadata,
            &strict,
            &missing_keys,
            &unexpected_keys,
            &error_msgs,
        ))?;
    }
    let strict = strict.is_truthy()?;
    let assign = local_metadata.call_method1("get", ("assign_to_params_buffers", false))?;
    let assign = assign.is_truthy()?;
    let state = local_state(slf)?;
    for (name, target) in &state {
        let key = format!("{prefix}{name}");
        if !state_dict.contains(&*key)? {
            if strict {
                append(&missing_keys, key)?;
            }
            continue;
        }
        let input = state_dict.get_item(&*key)?;
        let error = match as_tensor(&input) {
            Some(_) => load_entry(slf, name, &key, target, input, assign)?,
            None => Some(no_tensor(&key, &input.get_type().to_string())),
        };
        if let Some(error) = error {
            append(&error_msgs, error)?;
        }
    }
    let extra_key = format!("{prefix}{EXTRA_STATE_KEY}");
    let has_extra = state_dict.contains(&*extra_key)?;
    if has_extra_state(slf, "set_extra_state")? {
        if has_extra {
            slf.call_method1("set_extra_state", (state_dict.get_item(&*extra_key)?,))?;
        } else if strict {
            append(&missing_keys, extra_key.clone())?;
        }
    } else if strict && has_extra {
        append(&unexpected_keys, extra_key.clone())?;
    }
    if strict {
        let modules = place(slf, "_modules")?;
        let known: Vec<String> =
            state.iter().map(|(name, _)| name.extract()).collect::<PyResult<_>>()?;
        for key in state_dict.try_iter()? {
            let key: String = key?.extract()?;
            let Some(rest) = key.strip_prefix(&prefix).filter(|_| key != extra_key) else {
                continue;
            };
            let is_known = match rest.split_once('.') {
                Some((module, _)) => modules.contains(module)?,
                None => known.iter().any(|name| name == rest),
            };
            if !is_known {
                append(&unexpected_keys, key)?;
            }
        }
    }
    none(py)
}

/// Copies an entry into a parameter or buffer, or puts it there. Returns what is wrong with it.
fn load_entry<'py>(
    slf: &Bound<'py, PyAny>,
    name: &Bound<'py, PyAny>,
    key: &str,
    target: &Bound<'py, PyAny>,
    input: Bound<'py, PyAny>,
    assign: bool,
) -> PyResult<Option<String>> {
    let py = slf.py();
    let (tensor, source) = (tensor_of(target), tensor_of(&input));
    let fitting = match without_gil(py, || Ok(fit_entry(key, tensor, source)))? {
        Ok(fitting) => fitting,
        Err(error) => return Ok(Some(error)),
    };
    if !assign {
        return Ok(without_gil(py, || Ok(copy_entry(key, tensor, &fitting)))?.err());
    }
    let input = if fitting.is_same(source) { input } else { wrap(py, fitting)? };
    let input = if !is_parameter(target) {
        input
    } else {
        let requires_grad = tensor.requires_grad();
        if is_parameter(&input) {
            input.call_method1("requires_grad_", (requires_grad,))?
        } else {
            parameter_class(py).call1((input, requires_grad))?
        }
    };
    slf.setattr(name.cast::<PyString>()?, input)?;
    Ok(None)
}

/// `Module.load_state_dict`.
fn load_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, given) = (r.py(), r.self_object(), r.required(0)?);
    let (strict, assign) = (r.truth(1)?, r.truth(2)?);
    let mapping = py.import("collections.abc")?.getattr("Mapping")?;
    if !given.is_instance(&mapping)? {
        let message = format!("Expected state_dict to be dict-like, got {}.", given.get_type());
        return Err(PyTypeError::new_err(message));
    }
    let metadata = given.getattr_opt("_metadata")?.filter(|metadata| !metadata.is_none());
    let state_dict = py.import("collections")?.getattr("OrderedDict")?.call1((&given,))?;
    if let Some(metadata) = &metadata {
        state_dict.setattr("_metadata", metadata)?;
    }
    let lists = [PyList::empty(py), PyList::empty(py), PyList::empty(py)];
    let loading = Loading { metadata, assign, lists };
    loading.load(slf, &state_dict, "")?;
    let [missing_keys, unexpected_keys, error_msgs] = &loading.lists;
    let keys = IncompatibleKeys {
        missing_keys: missing_keys.extract()?,
        unexpected_keys: unexpected_keys.extract()?,
    };
    let name: String = slf.get_type().name()?.extract()?;
    keys.check(error_msgs.extract()?, &name, strict).or_raise()?;
    incompatible_keys(py)?.call1((missing_keys, unexpected_keys))
}

/// `_IncompatibleKeys`, a tuple whose parts have names.
fn incompatible_keys(py: Python<'_>) -> PyResult<Object<'_>> {
    py.import("torch2rust._C._modules")?.getattr("_IncompatibleKeys")
}

struct Loading<'py> {
    metadata: Option<Object<'py>>,
    assign: bool,
    /// Keys that are missing, keys that are unexpected, and errors.
    lists: [Bound<'py, PyList>; 3],
}

impl<'py> Loading<'py> {
    fn load(&self, module: &Bound<'py, PyAny>, state_dict: &Object<'py>, prefix: &str) -> Unit {
        let py = module.py();
        let empty = PyDict::new(py);
        let local_metadata = match &self.metadata {
            Some(all) => {
                all.call_method1("get", (prefix.strip_suffix('.').unwrap_or(prefix), empty))?
            }
            None => empty.into_any(),
        };
        if self.assign {
            local_metadata.set_item("assign_to_params_buffers", true)?;
        }
        let [missing_keys, unexpected_keys, error_msgs] = &self.lists;
        let args =
            (state_dict, prefix, local_metadata, true, missing_keys, unexpected_keys, error_msgs);
        module.call_method1("_load_from_state_dict", args)?;
        for (name, child) in submodules(module)? {
            let prefix = format!("{prefix}{name}.");
            let own = PyDict::new(py);
            for item in state_dict.call_method0("items")?.try_iter()? {
                let (key, value): (String, Object<'py>) = item?.extract()?;
                if key.starts_with(&prefix) {
                    own.set_item(key, value)?;
                }
            }
            self.load(&child, own.as_any(), &prefix)?;
        }
        let hooks = entries(&place(module, "_load_state_dict_post_hooks")?)?;
        if hooks.is_empty() {
            return Ok(());
        }
        let keys = incompatible_keys(py)?.call1((missing_keys, unexpected_keys))?;
        for (_, hook) in hooks {
            if !hook.call1((module, &keys))?.is_none() {
                return Err(pyo3::exceptions::PyAssertionError::new_err(
                    "Hooks registered with ``register_load_state_dict_post_hook`` are not expected to \
                     return new values, if incompatible_keys need to be modified, it should be done \
                     inplace.",
                ));
            }
        }
        Ok(())
    }
}

/// `Module.__getstate__`, for `pickle` and `copy`.
fn get_state<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Ok(dict_of(r.self_object())?.copy()?.into_any())
}

/// `Module.__setstate__`. A module that an old version of PyTorch has pickled can lack some of the hooks.
fn set_state<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, dict) = (r.py(), dict_of(r.self_object())?);
    dict.update(r.required(0)?.cast::<PyDict>()?.as_mapping())?;
    let ordered_dict = py.import("collections")?.getattr("OrderedDict")?;
    for name in HOOKS {
        if !dict.contains(name)? {
            dict.set_item(name, ordered_dict.call0()?)?;
        }
    }
    if !dict.contains("_non_persistent_buffers_set")? {
        dict.set_item("_non_persistent_buffers_set", PySet::empty(py)?)?;
    }
    if !dict.contains("_is_full_backward_hook")? {
        dict.set_item("_is_full_backward_hook", py.None())?;
    }
    none(py)
}

// Showing a module.

fn get_name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Ok(r.self_object().get_type().name()?.into_any())
}

fn extra_repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    "".into_bound_py_any(r.py())
}

/// `Module.__repr__`.
fn repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let extra: String = slf.call_method0("extra_repr")?.extract()?;
    let children = entries(&place(slf, "_modules")?)?;
    let children =
        children.into_iter().map(|(name, child)| Ok((name.extract()?, child.repr()?.extract()?)));
    let children: Vec<(String, String)> = children.collect::<PyResult<_>>()?;
    let name: String = slf.call_method0("_get_name")?.extract()?;
    repr_of_parts(&name, &extra, children).into_bound_py_any(r.py())
}

fn bindings() -> Vec<&'static Binding> {
    vec![
        binding!(Class, c"__init__", ["__init__(PyObject* *args, PyObject* **kwargs)"], any init),
        binding!(Class, c"__call__", ["__call__(PyObject* *args, PyObject* **kwargs)"], any call),
        binding!(Class, c"_call_impl", ["_call_impl(PyObject* *args, PyObject* **kwargs)"], any call),
        binding!(
            Class, c"_wrapped_call_impl",
            ["_wrapped_call_impl(PyObject* *args, PyObject* **kwargs)"], any call
        ),
        binding!(
            Class, c"forward", ["forward(PyObject* *input)"], any forward_unimplemented,
            "Defines what the module computes. Every subclass has its own.\n\nCall the module itself and \
             not this method, because only that runs the hooks."
        ),
        binding!(Class, c"__getattr__", ["__getattr__(PyObject* name)"], any get_attribute),
        binding!(
            Class, c"__setattr__", ["__setattr__(PyObject* name, PyObject* value)"], any set_attribute
        ),
        binding!(Class, c"__delattr__", ["__delattr__(PyObject* name)"], delete_attribute),
        binding!(Class, c"__dir__", ["__dir__()"], dir),
        binding!(Class, c"__repr__", ["__repr__()"], repr),
        binding!(Class, c"__getstate__", ["__getstate__()"], get_state),
        binding!(Class, c"__setstate__", ["__setstate__(PyObject* state)"], set_state),
        binding!(
            Class,
            c"register_buffer",
            ["register_buffer(PyObject* name, PyObject* tensor, PyObject* persistent=True)"],
            register_buffer,
            "Adds a tensor that belongs to the state of the module but is not learned, such as a running \
             mean. It moves with the module, and unless `persistent` is false, `state_dict` has it."
        ),
        binding!(
            Class,
            c"register_parameter",
            ["register_parameter(PyObject* name, PyObject* param)"],
            register_parameter,
            "Adds a parameter, as assigning it to an attribute does. `None` notes that there is none."
        ),
        binding!(
            Class,
            c"add_module",
            ["add_module(PyObject* name, PyObject* module)"],
            add_module,
            "Adds a module inside of this one, as assigning it to an attribute does."
        ),
        binding!(
            Class,
            c"register_module",
            ["register_module(PyObject* name, PyObject* module)"],
            register_module,
            "Another name for `add_module`."
        ),
        binding!(
            Class,
            c"get_submodule",
            ["get_submodule(PyObject* target)"],
            get_submodule,
            "The module with a name such as `encoder.layers.0`."
        ),
        binding!(
            Class,
            c"set_submodule",
            ["set_submodule(PyObject* target, PyObject* module, PyObject* strict=False)"],
            set_submodule,
            "Replaces the module with a name such as `encoder.layers.0`. With `strict`, it must exist."
        ),
        binding!(
            Class,
            c"get_parameter",
            ["get_parameter(PyObject* target)"],
            get_parameter,
            "The parameter with a name such as `encoder.weight`."
        ),
        binding!(
            Class,
            c"get_buffer",
            ["get_buffer(PyObject* target)"],
            get_buffer,
            "The buffer with a name such as `norm.running_mean`."
        ),
        binding!(Class, c"get_extra_state", ["get_extra_state()"], any no_extra_state,
            "Returns what `state_dict` saves besides tensors. A class with such state overrides it."
        ),
        binding!(Class, c"set_extra_state", ["set_extra_state(PyObject* state)"], any no_extra_state,
            "Takes what `get_extra_state` has returned. `load_state_dict` calls it."
        ),
        binding!(
            Class,
            c"_apply",
            ["_apply(PyObject* fn, PyObject* recurse=True)"],
            apply_to_tensors
        ),
        binding!(
            Class,
            c"apply",
            ["apply(PyObject* fn)"],
            apply,
            "Calls the function with every module in this one and then with this one, for example to set \
             the first weights. Returns the module."
        ),
        binding!(
            Class,
            c"to",
            [
                "to(Device device=None, ScalarType dtype=None, bool non_blocking=False, bool copy=False, \
                 *, MemoryFormat? memory_format=None)",
                "to(ScalarType dtype, bool non_blocking=False, bool copy=False, *, MemoryFormat? \
                 memory_format=None)",
                "to(Tensor tensor, bool non_blocking=False, bool copy=False, *, MemoryFormat? \
                 memory_format=None)",
            ],
            to,
            "Moves the parameters and buffers to a device, converts them to a data type, or both.\n\nThe \
             module changes, and it is also the result. The parameters stay the same objects, so an \
             optimizer that has them already goes on working. Integers keep their type."
        ),
        binding!(
            Class,
            c"share_memory",
            ["share_memory()"],
            share_memory,
            "Moves the CPU storage of parameters, gradients and buffers into shared memory."
        ),
        binding!(
            Class,
            c"to_empty",
            ["to_empty(*, Device? device, bool recurse=True)"],
            to_empty,
            "Allocates new storage on the destination device without copying values."
        ),
        binding!(
            Class,
            c"type",
            ["type(PyObject* dst_type)"],
            cast_type,
            "Casts all parameters and buffers to the requested type."
        ),
        binding!(Class, c"cpu", ["cpu()"], cpu, "Moves the parameters and buffers to the CPU."),
        binding!(
            Class,
            c"cuda",
            ["cuda(Device? device=None)"],
            cuda,
            "Moves the parameters and buffers to a GPU of NVIDIA."
        ),
        binding!(
            Class,
            c"bfloat16",
            ["bfloat16()"],
            bfloat16,
            "Converts the floating point numbers to `bfloat16`."
        ),
        binding!(
            Class,
            c"double",
            ["double()"],
            double,
            "Converts the floating point numbers to `float64`."
        ),
        binding!(
            Class,
            c"float",
            ["float()"],
            float,
            "Converts the floating point numbers to `float32`."
        ),
        binding!(
            Class,
            c"half",
            ["half()"],
            half,
            "Converts the floating point numbers to `float16`."
        ),
        binding!(
            Class,
            c"train",
            ["train(PyObject* mode=True)"],
            train,
            "Turns training on or off for this module and all in it. It matters for modules such as \
             `Dropout` and `BatchNorm2d`. Returns the module."
        ),
        binding!(
            Class,
            c"eval",
            ["eval()"],
            eval,
            "The same as `train(False)`. It does not stop the recording of gradients, which \
             `torch.no_grad()` does."
        ),
        binding!(
            Class,
            c"requires_grad_",
            ["requires_grad_(PyObject* requires_grad=True)"],
            requires_grad_,
            "Says whether gradients are computed for the parameters. `False` freezes the module."
        ),
        binding!(
            Class,
            c"zero_grad",
            ["zero_grad(PyObject* set_to_none=True)"],
            zero_grad,
            "Removes the gradients of all parameters, or sets them to zero."
        ),
        binding!(
            Class,
            c"parameters",
            ["parameters(PyObject* recurse=True)"],
            parameters,
            "The parameters of this module and all in it, for an optimizer. One that occurs twice comes \
             once."
        ),
        binding!(
            Class,
            c"named_parameters",
            [
                "named_parameters(PyObject* prefix='', PyObject* recurse=True, PyObject* remove_duplicate=True)"
            ],
            named_parameters,
            "The parameters with their names, such as `encoder.0.weight`."
        ),
        binding!(
            Class,
            c"buffers",
            ["buffers(PyObject* recurse=True)"],
            buffers,
            "The buffers of this module and all in it."
        ),
        binding!(
            Class,
            c"named_buffers",
            [
                "named_buffers(PyObject* prefix='', PyObject* recurse=True, PyObject* remove_duplicate=True)"
            ],
            named_buffers,
            "The buffers with their names."
        ),
        binding!(Class, c"children", ["children()"], children, "The modules directly in this one."),
        binding!(
            Class,
            c"named_children",
            ["named_children()"],
            named_children,
            "The modules directly in this one with their names."
        ),
        binding!(
            Class,
            c"modules",
            ["modules(PyObject* remove_duplicate=True)"],
            modules,
            "This module and all modules in it."
        ),
        binding!(
            Class,
            c"named_modules",
            [
                "named_modules(PyObject* memo=None, PyObject* prefix='', PyObject* remove_duplicate=True)"
            ],
            named_modules,
            "This module, whose name is empty, and all modules in it with their names."
        ),
        binding!(
            Class,
            c"register_forward_pre_hook",
            ["register_forward_pre_hook(PyObject* hook, *, PyObject* prepend=False, PyObject* \
              with_kwargs=False)"],
            register_forward_pre_hook,
            "Calls `hook(module, args)` before each `forward`. What it returns takes the place of the \
             arguments, unless it is `None`. Returns a handle whose `remove()` takes the hook away."
        ),
        binding!(
            Class,
            c"register_forward_hook",
            ["register_forward_hook(PyObject* hook, *, PyObject* prepend=False, PyObject* \
              with_kwargs=False, PyObject* always_call=False)"],
            register_forward_hook,
            "Calls `hook(module, args, output)` after each `forward`. What it returns takes the place of \
             the output, unless it is `None`. Returns a handle whose `remove()` takes the hook away."
        ),
        binding!(
            Class,
            c"register_full_backward_pre_hook",
            ["register_full_backward_pre_hook(PyObject* hook, PyObject* prepend=False)"],
            register_full_backward_pre_hook,
            "Calls `hook(module, grad_output)` before the backward pass goes through the module."
        ),
        binding!(
            Class,
            c"register_backward_hook",
            ["register_backward_hook(PyObject* hook)"],
            register_backward_hook
        ),
        binding!(
            Class,
            c"register_full_backward_hook",
            ["register_full_backward_hook(PyObject* hook, PyObject* prepend=False)"],
            register_full_backward_hook,
            "Calls `hook(module, grad_input, grad_output)` when the gradients of the inputs of the module \
             are known. What it returns takes the place of `grad_input`, unless it is `None`."
        ),
        binding!(
            Class,
            c"_register_state_dict_hook",
            ["_register_state_dict_hook(PyObject* hook)"],
            register_state_dict_hook
        ),
        binding!(
            Class,
            c"register_state_dict_post_hook",
            ["register_state_dict_post_hook(PyObject* hook)"],
            register_state_dict_post_hook,
            "Calls `hook(module, state_dict, prefix, local_metadata)` after `state_dict`."
        ),
        binding!(
            Class,
            c"register_state_dict_pre_hook",
            ["register_state_dict_pre_hook(PyObject* hook)"],
            register_state_dict_pre_hook,
            "Calls `hook(module, prefix, keep_vars)` before `state_dict`."
        ),
        binding!(
            Class,
            c"_register_load_state_dict_pre_hook",
            ["_register_load_state_dict_pre_hook(PyObject* hook, PyObject* with_module=False)"],
            register_own_load_state_dict_pre_hook
        ),
        binding!(
            Class,
            c"register_load_state_dict_pre_hook",
            ["register_load_state_dict_pre_hook(PyObject* hook)"],
            register_load_state_dict_pre_hook,
            "Calls the hook before the entries of this module are loaded, for example to rename keys."
        ),
        binding!(
            Class,
            c"register_load_state_dict_post_hook",
            ["register_load_state_dict_post_hook(PyObject* hook)"],
            register_load_state_dict_post_hook,
            "Calls `hook(module, incompatible_keys)` after `load_state_dict`."
        ),
        binding!(
            Class,
            c"_save_to_state_dict",
            ["_save_to_state_dict(PyObject* destination, PyObject* prefix, PyObject* keep_vars)"],
            save_to_state_dict
        ),
        binding!(
            Class, c"state_dict",
            ["state_dict(PyObject* *args, PyObject* destination=None, PyObject* prefix='', PyObject* \
              keep_vars=False)"],
            any state_dict,
            "The parameters and persistent buffers of this module and all in it, by name. The tensors share \
             their memory with the module."
        ),
        binding!(
            Class,
            c"_load_from_state_dict",
            [
                "_load_from_state_dict(PyObject* state_dict, PyObject* prefix, PyObject* local_metadata, \
              PyObject* strict, PyObject* missing_keys, PyObject* unexpected_keys, PyObject* error_msgs)"
            ],
            load_from_state_dict
        ),
        binding!(
            Class,
            c"load_state_dict",
            [
                "load_state_dict(PyObject* state_dict, PyObject* strict=True, PyObject* assign=False)"
            ],
            load_state_dict,
            "Copies the tensors of a `state_dict` into the parameters and buffers.\n\nWith `strict`, the \
             keys must be exactly those of the module. With `assign`, the module takes the tensors \
             themselves. Returns the keys that were missing and those that were not expected."
        ),
        binding!(Class, c"_get_name", ["_get_name()"], get_name),
        binding!(
            Class,
            c"extra_repr",
            ["extra_repr()"],
            extra_repr,
            "The settings that `print(module)` shows. A subclass can have its own."
        ),
    ]
}

/// An exception of a hook that comes while another one is on its way.
pub fn is_exception(error: &PyErr, py: Python<'_>) -> bool {
    error.is_instance_of::<PyException>(py)
}

pub fn init_class(module: &Bound<'_, PyModule>) -> Unit {
    let py = module.py();
    let doc = "The base class of all neural networks.\n\nA network is a class that inherits from it. Its \
               `__init__` calls `super().__init__()` and assigns layers and parameters to attributes, which \
               registers them, and its `forward` computes the output:\n\n    class Net(nn.Module):\n        \
               def __init__(self):\n            super().__init__()\n            self.hidden = nn.Linear(784, 128)\n            \
               self.output = nn.Linear(128, 10)\n\n        def forward(self, x):\n            return \
               self.output(self.hidden(x).relu())\n\n    logits = Net()(images)\n";
    let class = NewClass {
        name: "Module",
        module: "torch2rust.nn.modules.module",
        doc,
        base: None,
        methods: bindings(),
    };
    let class = class.make(py)?;
    class.setattr("_version", 1)?;
    class.setattr("dump_patches", false)?;
    class.setattr("call_super_init", false)?;
    class.setattr("_compiled_call_impl", py.None())?;
    MODULE.set(&class);
    crate::missing::add_missing_members(&class, PLACE)?;
    module.add("Module", class)?;
    module.add("_IncompatibleKeys", hooks::incompatible_keys_class(py)?)
}
