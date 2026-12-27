// SPDX-License-Identifier: BSD-3-Clause

//! `Sequential`, `ModuleList`, `ModuleDict` and `ParameterList`. What they hold is in the dictionaries
//! `_modules` and `_parameters`.

use crate::binding::{Binding, Object, binding};
use crate::class::{KnownClass, NewClass};
use crate::nn::module::{MODULE, dict_of, entries, init_state, is_module, is_parameter, place};
use crate::python_variable::{as_tensor, is_tensor, parameter_class};
use crate::utils::python_arg_parser::{CallArguments, PythonArgs, type_name};
use crate::utils::python_numbers::{check_long, unpack_index};
use pyo3::exceptions::{PyAssertionError, PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping, PySlice, PyString, PyType};
use pyo3::{IntoPyObjectExt, intern};
use torch2rust::nn::modules::container::{repr_of_entry, repr_of_list};

mod parameter_dict;

static CONTAINER: KnownClass = KnownClass::new();
static SEQUENTIAL: KnownClass = KnownClass::new();
static MODULE_LIST: KnownClass = KnownClass::new();
static MODULE_DICT: KnownClass = KnownClass::new();
static PARAMETER_LIST: KnownClass = KnownClass::new();

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

fn modules<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    place(slf, "_modules")
}

fn add<'py>(slf: &Bound<'py, PyAny>, name: String, module: &Bound<'py, PyAny>) -> PyResult<()> {
    slf.call_method1(intern!(slf.py(), "add_module"), (name, module)).map(drop)
}

fn length<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    modules(r.self_object())?.len().into_bound_py_any(r.py())
}

/// The modules in their order.
fn iterate<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Ok(modules(r.self_object())?.call_method0("values")?.try_iter()?.into_any())
}

/// The entry with a number, which counts from the end if it is negative.
fn entry<'py>(
    slf: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let index = unpack_index(index)?;
    let mut entries = entries(&modules(slf)?)?;
    let len = entries.len() as i64;
    let position = usize::try_from(if index < 0 { index + len } else { index }).ok();
    match position.filter(|position| *position < entries.len()) {
        Some(position) => Ok(entries.swap_remove(position)),
        None => Err(PyIndexError::new_err(format!("index {index} is out of range"))),
    }
}

/// The entries that a slice selects.
fn sliced<'py>(
    slf: &Bound<'py, PyAny>,
    slice: &Bound<'py, PySlice>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let entries = entries(&modules(slf)?)?;
    let indices = slice.indices(entries.len() as isize)?;
    let places = (0..indices.slicelength).map(|i| indices.start + i as isize * indices.step);
    Ok(places.map(|place| entries[place as usize].clone()).collect())
}

/// `Sequential[1:3]` keeps the names, and `ModuleList[1:3]` counts anew. Both are of the own class.
fn get_item<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, index) = (r.py(), r.self_object(), r.required(0)?);
    let Ok(slice) = index.cast::<PySlice>() else { return Ok(entry(slf, &index)?.1) };
    let entries = sliced(slf, slice)?;
    let items = if SEQUENTIAL.has(slf) {
        let entries = PyList::new(py, entries)?;
        py.import("collections")?.getattr("OrderedDict")?.call1((entries,))?
    } else {
        PyList::new(py, entries.into_iter().map(|(_, module)| module))?.into_any()
    };
    slf.get_type().call1((items,))
}

fn set_item<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let (name, _) = entry(slf, &r.required(0)?)?;
    slf.setattr(name.cast::<PyString>()?, r.object(1).map(|module| module.to_owned()))?;
    none(r.py())
}

/// Takes modules away. The others get their places as names.
fn delete_item<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, index) = (r.py(), r.self_object(), r.required(0)?);
    let names = match index.cast::<PySlice>() {
        Ok(slice) => sliced(slf, slice)?.into_iter().map(|(name, _)| name).collect(),
        Err(_) => vec![entry(slf, &index)?.0],
    };
    for name in names {
        slf.delattr(name.cast::<PyString>()?)?;
    }
    let left = PyDict::new(py);
    for (i, (_, module)) in entries(&modules(slf)?)?.into_iter().enumerate() {
        left.set_item(i.to_string(), module)?;
    }
    dict_of(slf)?.set_item(intern!(py, "_modules"), left)?;
    none(py)
}

fn pop<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, key) = (r.self_object(), r.required(0)?);
    let module = slf.get_item(&key)?;
    slf.del_item(key)?;
    Ok(module)
}

fn append<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    add(slf, slf.len()?.to_string(), &r.required(0)?)?;
    Ok(slf.clone())
}

/// Adds the modules at the end. `other` can be the container itself.
fn add_all<'py>(slf: &Bound<'py, PyAny>, other: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let others = other.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let start = slf.len()?;
    for (i, module) in others.iter().enumerate() {
        add(slf, (start + i).to_string(), module)?;
    }
    Ok(slf.clone())
}

fn extend<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, other) = (r.self_object(), r.required(0)?);
    if other.try_iter().is_err() {
        return Err(PyTypeError::new_err(format!(
            "ModuleList.extend should be called with an iterable, but got {}",
            type_name(&other)
        )));
    }
    add_all(slf, &other)
}

fn insert<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, index, module) = (r.self_object(), unpack_index(&r.required(0)?)?, r.required(1)?);
    let modules = modules(slf)?;
    let len = modules.len() as i64;
    let is_sequential = SEQUENTIAL.has(slf);
    if is_sequential {
        if !is_module(&module) {
            let message = format!("module should be of type: {}", MODULE.get(r.py()));
            return Err(PyAssertionError::new_err(message));
        }
        if !(-len..=len).contains(&index) {
            return Err(PyIndexError::new_err(format!("Index out of range: {index}")));
        }
    }
    let index = if index < 0 && is_sequential { index + len } else { index };
    for i in ((index + 1).max(1)..=len).rev() {
        let previous = modules.get_item((i - 1).to_string())?;
        modules.set_item(i.to_string(), previous)?;
    }
    modules.set_item(index.to_string(), module)?;
    if is_sequential { Ok(slf.clone()) } else { none(r.py()) }
}

fn dir<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    crate::nn::module::dir(r)
}

// Sequential.

fn init_sequential<'py>(
    slf: &Bound<'py, PyAny>,
    call: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    if let Some((name, _)) = call.keywords().next() {
        return Err(PyTypeError::new_err(format!(
            "Sequential.__init__() got an unexpected keyword argument '{name}'"
        )));
    }
    init_state(slf)?;
    let layers: Vec<_> = call.positional().collect();
    if let [layer] = &layers[..]
        && layer.is_instance(&py.import("collections")?.getattr("OrderedDict")?)?
    {
        for (name, module) in entries(&Bound::clone(layer).cast_into::<PyDict>()?)? {
            slf.call_method1("add_module", (name, module))?;
        }
        return none(py);
    }
    for (i, module) in layers.iter().enumerate() {
        add(slf, i.to_string(), module)?;
    }
    none(py)
}

fn forward_sequential<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let mut value = r.object(0).map_or_else(|| none(r.py()), |input| Ok(input.to_owned()))?;
    for module in r.self_object().try_iter()? {
        value = module?.call1((value,))?;
    }
    Ok(value)
}

fn check_sequential(other: &Bound<'_, PyAny>) -> PyResult<()> {
    if SEQUENTIAL.has(other) {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "add operator supports only objects of Sequential class, but {} is given.",
        other.get_type()
    )))
}

fn add_sequential<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let other = r.required(0)?;
    check_sequential(&other)?;
    let sum = SEQUENTIAL.get(r.py()).call0()?;
    add_all(&sum, r.self_object())?;
    add_all(&sum, &other)
}

fn add_to_sequential<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let other = r.required(0)?;
    check_sequential(&other)?;
    add_all(r.self_object(), &other)
}

/// How often `sequential * n` repeats the modules.
fn factor(slf: &Bound<'_, PyAny>, other: &Bound<'_, PyAny>) -> PyResult<i64> {
    if !check_long(other)? {
        return Err(PyTypeError::new_err(format!(
            "unsupported operand type(s) for *: {} and {}",
            slf.get_type(),
            other.get_type()
        )));
    }
    let factor = unpack_index(other)?;
    if factor <= 0 {
        return Err(PyValueError::new_err(format!(
            "Non-positive multiplication factor {factor} for {}",
            slf.get_type()
        )));
    }
    Ok(factor)
}

fn multiply<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let product = SEQUENTIAL.get(r.py()).call0()?;
    for _ in 0..factor(slf, &r.required(0)?)? {
        add_all(&product, slf)?;
    }
    Ok(product)
}

fn multiply_in_place<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let own = PyList::new(r.py(), slf.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
    for _ in 1..factor(slf, &r.required(0)?)? {
        add_all(slf, own.as_any())?;
    }
    Ok(slf.clone())
}

// ModuleList.

fn init_list<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    init_state(r.self_object())?;
    if let Some(modules) = r.object(0).filter(|modules| !modules.is_none()) {
        r.self_object().call_method1("extend", (modules,))?;
    }
    none(r.py())
}

fn add_list<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let sum = MODULE_LIST.get(r.py()).call0()?;
    add_all(&sum, r.self_object())?;
    add_all(&sum, &r.required(0)?)
}

/// Modules that look the same take one line: `(0-3): 4 x Linear(…)`.
fn repr_list<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let texts = slf.try_iter()?.map(|module| Ok(module?.repr()?.to_string()));
    let texts: Vec<String> = texts.collect::<PyResult<_>>()?;
    let name: String = slf.call_method0("_get_name")?.extract()?;
    repr_of_list(&name, texts).into_bound_py_any(r.py())
}

// ModuleDict.

fn init_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    init_state(r.self_object())?;
    if let Some(modules) = r.object(0).filter(|modules| !modules.is_none()) {
        r.self_object().call_method1("update", (modules,))?;
    }
    none(r.py())
}

fn get_named<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    modules(r.self_object())?.as_any().get_item(r.required(0)?)
}

fn set_named<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let module = r.object(1).map(|module| module.to_owned());
    r.self_object().call_method1("add_module", (r.required(0)?, module))
}

fn delete_named<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    modules(r.self_object())?.del_item(r.required(0)?)?;
    none(r.py())
}

fn contains<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    modules(r.self_object())?.contains(r.required(0)?)?.into_bound_py_any(r.py())
}

fn iterate_names<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Ok(modules(r.self_object())?.as_any().try_iter()?.into_any())
}

macro_rules! of_modules {
    ($($name:ident: $method:literal;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            modules(r.self_object())?.call_method0($method)
        }
    )* };
}

of_modules! {
    keys: "keys";
    items: "items";
    values: "values";
    clear: "clear";
}

fn update<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, modules) = (r.self_object(), r.required(0)?);
    let Ok(iterator) = modules.try_iter() else {
        return Err(PyTypeError::new_err(format!(
            "ModuleDict.update should be called with an iterable of key/value pairs, but got {}",
            type_name(&modules)
        )));
    };
    if modules.is_instance_of::<PyMapping>() || MODULE_DICT.has(&modules) {
        for item in modules.call_method0("items")?.try_iter()? {
            let (key, module): (Object<'py>, Object<'py>) = item?.extract()?;
            slf.set_item(key, module)?;
        }
        return none(r.py());
    }
    for (i, item) in iterator.enumerate() {
        let item = item?;
        let Ok(len) = item.len() else {
            return Err(PyTypeError::new_err(format!(
                "ModuleDict update sequence element #{i} should be Iterable; is{}",
                type_name(&item)
            )));
        };
        if len != 2 {
            return Err(PyValueError::new_err(format!(
                "ModuleDict update sequence element #{i} has length {len}; 2 is required"
            )));
        }
        slf.set_item(item.get_item(0)?, item.get_item(1)?)?;
    }
    none(r.py())
}

// ParameterList. Its entries are attributes with numbers as names, and can be anything.

/// The attribute with the number of entries.
const SIZE: &str = "_size";

fn init_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    init_state(slf)?;
    slf.setattr(SIZE, 0)?;
    if let Some(values) = r.object(0).filter(|values| !values.is_none()) {
        slf.call_method1("extend", (values,))?;
    }
    none(r.py())
}

fn num_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().getattr(SIZE)
}

/// The name of the entry with a number, which counts from the end if it is negative.
fn parameter_name(slf: &Bound<'_, PyAny>, index: &Bound<'_, PyAny>) -> PyResult<String> {
    let (index, len) = (unpack_index(index)?, slf.len()? as i64);
    if !(-len..len).contains(&index) {
        return Err(PyIndexError::new_err(format!("index {index} is out of range")));
    }
    Ok((if index < 0 { index + len } else { index }).to_string())
}

fn get_parameter<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, index) = (r.self_object(), r.required(0)?);
    let Ok(slice) = index.cast::<PySlice>() else {
        return slf.getattr(parameter_name(slf, &index)?);
    };
    let indices = slice.indices(slf.len()? as isize)?;
    let part = slf.get_type().call0()?;
    for i in 0..indices.slicelength as isize {
        part.call_method1("append", (slf.get_item(indices.start + i * indices.step)?,))?;
    }
    Ok(part)
}

/// A tensor becomes a parameter.
fn set_parameter<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let name = parameter_name(slf, &r.required(0)?)?;
    let mut value = r.object(1).map_or_else(|| none(py), |value| Ok(value.to_owned()))?;
    if is_tensor(&value) && !is_parameter(&value) {
        value = parameter_class(py).call1((value,))?;
    }
    slf.setattr(name, value)?;
    none(py)
}

fn iterate_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let items = (0..slf.len()?).map(|i| slf.get_item(i)).collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(r.py(), items)?.try_iter()?.into_any())
}

fn append_parameter<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, value) = (r.self_object(), r.object(0).map(|value| value.to_owned()));
    let len = slf.len()?;
    slf.setattr(SIZE, len + 1)?;
    slf.set_item(len, value)?;
    Ok(slf.clone())
}

fn extend_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, values) = (r.self_object(), r.required(0)?);
    let items = if is_tensor(&values) { None } else { values.try_iter().ok() };
    let Some(items) = items else {
        return Err(PyTypeError::new_err(format!(
            "ParameterList.extend should be called with an iterable, but got {}",
            type_name(&values)
        )));
    };
    for value in items.collect::<PyResult<Vec<_>>>()? {
        slf.call_method1("append", (value,))?;
    }
    Ok(slf.clone())
}

fn repr_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let mut lines = Vec::new();
    for (i, value) in r.self_object().try_iter()?.enumerate() {
        let value = value?;
        lines.push(match as_tensor(&value) {
            Some(tensor) => {
                let class = if is_parameter(&value) { "Parameter" } else { "Tensor" };
                repr_of_entry(i, class, tensor)
            }
            None => format!("  ({i}): Object of type: {}", type_name(&value)),
        });
    }
    lines.join("\n").into_bound_py_any(r.py())
}

fn call_parameters<'py>(_: &Bound<'py, PyAny>, _: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyRuntimeError::new_err("ParameterList should not be called."))
}

fn parameter_list_methods() -> Vec<&'static Binding> {
    vec![
        binding!(Class, c"__init__", ["__init__(PyObject* values=None)"], init_parameters),
        binding!(Class, c"__call__", ["__call__(PyObject* *args, PyObject* **kwargs)"], any call_parameters),
        binding!(Class, c"__len__", ["__len__()"], num_parameters),
        binding!(Class, c"__iter__", ["__iter__()"], iterate_parameters),
        binding!(Class, c"__getitem__", ["__getitem__(PyObject* idx)"], get_parameter),
        binding!(
            Class,
            c"__setitem__",
            ["__setitem__(PyObject* idx, PyObject* param)"],
            set_parameter
        ),
        binding!(Class, c"__iadd__", ["__iadd__(PyObject* parameters)"], extend_parameters),
        binding!(Class, c"__dir__", ["__dir__()"], dir),
        binding!(Class, c"extra_repr", ["extra_repr()"], repr_parameters),
        binding!(
            Class,
            c"append",
            ["append(PyObject* value)"],
            append_parameter,
            "Adds a value at the end. A tensor becomes a `Parameter`."
        ),
        binding!(
            Class,
            c"extend",
            ["extend(PyObject* values)"],
            extend_parameters,
            "Adds values at the end."
        ),
    ]
}

/// What `Sequential` and `ModuleList` have in common.
fn list_methods() -> Vec<&'static Binding> {
    vec![
        binding!(Class, c"__len__", ["__len__()"], length),
        binding!(Class, c"__iter__", ["__iter__()"], iterate),
        binding!(Class, c"__getitem__", ["__getitem__(PyObject* idx)"], get_item),
        binding!(Class, c"__setitem__", ["__setitem__(PyObject* idx, PyObject* module)"], set_item),
        binding!(Class, c"__delitem__", ["__delitem__(PyObject* idx)"], delete_item),
        binding!(Class, c"__dir__", ["__dir__()"], dir),
        binding!(Class, c"pop", ["pop(PyObject* key)"], pop, "Takes a module away and returns it."),
        binding!(
            Class,
            c"append",
            ["append(PyObject* module)"],
            append,
            "Adds a module at the end."
        ),
        binding!(
            Class,
            c"insert",
            ["insert(PyObject* index, PyObject* module)"],
            insert,
            "Puts a module before the one with this number."
        ),
    ]
}

fn sequential_methods() -> Vec<&'static Binding> {
    let mut methods = list_methods();
    methods.extend([
        binding!(Class, c"__init__", ["__init__(PyObject* *args)"], any init_sequential),
        binding!(Class, c"forward", ["forward(PyObject* input)"], forward_sequential),
        binding!(Class, c"__add__", ["__add__(PyObject* other)"], add_sequential),
        binding!(Class, c"__iadd__", ["__iadd__(PyObject* other)"], add_to_sequential),
        binding!(Class, c"__mul__", ["__mul__(PyObject* other)"], multiply),
        binding!(Class, c"__rmul__", ["__rmul__(PyObject* other)"], multiply),
        binding!(Class, c"__imul__", ["__imul__(PyObject* other)"], multiply_in_place),
        binding!(
            Class,
            c"extend",
            ["extend(PyObject* sequential)"],
            extend,
            "Adds modules at the end."
        ),
    ]);
    methods
}

fn module_list_methods() -> Vec<&'static Binding> {
    let mut methods = list_methods();
    methods.extend([
        binding!(Class, c"__init__", ["__init__(PyObject* modules=None)"], init_list),
        binding!(Class, c"__add__", ["__add__(PyObject* other)"], add_list),
        binding!(Class, c"__iadd__", ["__iadd__(PyObject* modules)"], extend),
        binding!(
            Class,
            c"extend",
            ["extend(PyObject* modules)"],
            extend,
            "Adds modules at the end."
        ),
        binding!(Class, c"__repr__", ["__repr__()"], repr_list),
    ]);
    methods
}

fn module_dict_methods() -> Vec<&'static Binding> {
    vec![
        binding!(Class, c"__init__", ["__init__(PyObject* modules=None)"], init_dict),
        binding!(Class, c"__len__", ["__len__()"], length),
        binding!(Class, c"__iter__", ["__iter__()"], iterate_names),
        binding!(Class, c"__contains__", ["__contains__(PyObject* key)"], contains),
        binding!(Class, c"__getitem__", ["__getitem__(PyObject* key)"], get_named),
        binding!(
            Class,
            c"__setitem__",
            ["__setitem__(PyObject* key, PyObject* module)"],
            set_named
        ),
        binding!(Class, c"__delitem__", ["__delitem__(PyObject* key)"], delete_named),
        binding!(Class, c"keys", ["keys()"], keys, "The names of the modules."),
        binding!(Class, c"items", ["items()"], items, "The modules with their names."),
        binding!(Class, c"values", ["values()"], values, "The modules."),
        binding!(Class, c"clear", ["clear()"], clear, "Takes all modules away."),
        binding!(Class, c"pop", ["pop(PyObject* key)"], pop, "Takes a module away and returns it."),
        binding!(
            Class,
            c"update",
            ["update(PyObject* modules)"],
            update,
            "Adds modules from a dictionary or from pairs of a name and a module."
        ),
    ]
}

fn init_container<'py>(
    slf: &Bound<'py, PyAny>,
    call: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    PyErr::warn(py, py.get_type::<pyo3::exceptions::PyFutureWarning>().as_any(),
        c"`nn.Container` is deprecated. All of it's functionality is now implemented in `nn.Module`. Subclass that instead.", 1)?;
    if call.positional().next().is_some() {
        return Err(PyTypeError::new_err("Container.__init__() takes only keyword arguments"));
    }
    init_state(slf)?;
    for (key, value) in call.keywords() {
        slf.call_method1("add_module", (key, value))?;
    }
    none(py)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let add = |name, doc, methods, known: &KnownClass| -> PyResult<Bound<'_, PyType>> {
        let base = Some(MODULE.get(py));
        let file = "torch2rust.nn.modules.container";
        let class = NewClass { name, module: file, doc, base, methods }.make(py)?;
        known.set(&class);
        module.add(name, &class)?;
        Ok(class)
    };
    let methods =
        vec![binding!(Class, c"__init__", ["__init__(PyObject* **kwargs)"], any init_container)];
    add("Container", "Deprecated container of named modules.", methods, &CONTAINER)?;
    add(
        "ParameterDict",
        "A mapping that registers tensor values as parameters.",
        parameter_dict::methods(),
        &parameter_dict::CLASS,
    )?;
    let doc = "Modules that run one after the other. Each gets the output of the one before.\n\n    model = \
               nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))\n\nAn `OrderedDict` as the \
               only argument gives them names.\n";
    add("Sequential", doc, sequential_methods(), &SEQUENTIAL)?;
    let doc =
        "A list of modules, which registers them. A plain list would hide their parameters.\n";
    add("ModuleList", doc, module_list_methods(), &MODULE_LIST)?;
    let doc = "A dictionary of modules, which registers them.\n";
    add("ModuleDict", doc, module_dict_methods(), &MODULE_DICT)?;
    let doc = "A list of parameters, which registers them. A plain list would hide them.\n";
    add("ParameterList", doc, parameter_list_methods(), &PARAMETER_LIST)?;
    Ok(())
}
