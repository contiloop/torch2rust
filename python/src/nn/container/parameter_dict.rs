// SPDX-License-Identifier: BSD-3-Clause
//! Ordered keys live separately from the parameter registry because values can be arbitrary objects.

use super::*;

pub(super) static CLASS: KnownClass = KnownClass::new();

fn keys_of<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    place(slf, "_keys")
}

fn init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    init_state(slf)?;
    slf.setattr("_keys", PyDict::new(r.py()))?;
    if let Some(values) = r.object(0).filter(|v| !v.is_none()) {
        slf.call_method1("update", (values,))?;
    }
    none(r.py())
}

fn attribute(key: &Bound<'_, PyAny>) -> PyResult<String> {
    key.extract().map_err(|_| PyTypeError::new_err(format!(
        "Index given to ParameterDict cannot be used as a key as it is not a string (type is '{}'). Open an issue on github if you need non-string keys.", type_name(key))))
}

fn read<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().getattr(attribute(&r.required(0)?)?)
}

fn write<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, key) = (r.self_object(), r.required(0)?);
    keys_of(slf)?.set_item(&key, r.py().None())?;
    let name = attribute(&key)?;
    let mut value = optional(r);
    if is_tensor(&value) && !is_parameter(&value) {
        value = parameter_class(r.py()).call1((value,))?;
    }
    slf.setattr(name, value)?;
    none(r.py())
}

fn delete<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, key) = (r.self_object(), r.required(0)?);
    keys_of(slf)?.del_item(&key)?;
    slf.delattr(attribute(&key)?)?;
    none(r.py())
}

fn update<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, values) = (r.py(), r.self_object(), r.required(0)?);
    let entries = if CLASS.has(&values)
        || values.is_instance(&py.import("collections")?.getattr("OrderedDict")?)?
    {
        values.call_method0("items")?
    } else if values.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
        py.import("builtins")?.getattr("sorted")?.call1((values.call_method0("items")?,))?
    } else {
        values
    };
    let iterator = entries.try_iter().map_err(|_| PyTypeError::new_err(format!(
        "ParametersDict.update should be called with an iterable of key/value pairs, but got {}", type_name(&entries))))?;
    for (i, entry) in iterator.enumerate() {
        let entry = entry?;
        let len = entry.len().map_err(|_| {
            PyTypeError::new_err(format!(
                "ParameterDict update sequence element #{i} should be Iterable; is{}",
                type_name(&entry)
            ))
        })?;
        if len != 2 {
            return Err(PyValueError::new_err(format!(
                "ParameterDict update sequence element #{i} has length {len}; 2 is required"
            )));
        }
        slf.set_item(entry.get_item(0)?, entry.get_item(1)?)?;
    }
    none(py)
}

fn len<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    keys_of(r.self_object())?.len().into_bound_py_any(r.py())
}

fn contains<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    keys_of(r.self_object())?.contains(r.required(0)?)?.into_bound_py_any(r.py())
}

fn keys<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    keys_of(r.self_object())?.call_method0("keys")
}

fn iter<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    keys_of(r.self_object())?.call_method0("__iter__")
}

fn reverse<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    keys_of(r.self_object())?.call_method0("__reversed__")
}

fn values<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    r.py().import("builtins")?.getattr("map")?.call1((slf.getattr("__getitem__")?, keys_of(slf)?))
}

fn items<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.py().import("builtins")?.getattr("zip")?.call1((keys_of(r.self_object())?, values(r)?))
}

fn copy<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    CLASS.get(r.py()).call1((items(r)?,))
}

fn clear<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    for key in keys_of(slf)?.keys().iter() {
        slf.del_item(key)?;
    }
    none(r.py())
}

fn pop<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let value = read(r)?;
    delete(r)?;
    Ok(value)
}

fn popitem<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let keys = keys_of(slf)?;
    let key = keys.call_method0("popitem")?.get_item(0)?;
    keys.set_item(&key, r.py().None())?;
    let value = slf.get_item(&key)?;
    slf.del_item(&key)?;
    (key, value).into_bound_py_any(r.py())
}

fn optional<'py>(r: &PythonArgs<'_, 'py>) -> Object<'py> {
    r.object(1).map_or_else(|| r.py().None().into_bound(r.py()), |v| v.to_owned())
}

fn get<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    if keys_of(r.self_object())?.contains(r.required(0)?)? { read(r) } else { Ok(optional(r)) }
}

fn setdefault<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    if !keys_of(r.self_object())?.contains(r.required(0)?)? {
        write(r)?;
    }
    read(r)
}

fn fromkeys<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let result = CLASS.get(r.py()).call0()?;
    let value = optional(r);
    for key in r.required(0)?.try_iter()? {
        result.set_item(key?, &value)?;
    }
    Ok(result)
}

fn union<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let result = copy(r)?;
    result.call_method1("update", (r.required(0)?,))?;
    Ok(result)
}

fn reverse_union<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let result = r.required(0)?.call_method0("copy")?;
    result.call_method1("update", (r.self_object(),))?;
    Ok(result)
}

fn merge<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().call_method1("update", (r.required(0)?,))?;
    Ok(r.self_object().clone())
}

fn repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let mut lines = Vec::new();
    let slf = r.self_object();
    for key in keys_of(slf)?.keys().iter() {
        let value = slf.get_item(&key)?;
        if let Some(tensor) = as_tensor(&value) {
            let class = if is_parameter(&value) { "Parameter" } else { "Tensor" };
            lines.push(torch2rust::nn::modules::container::named_parameter_repr(
                &key.to_string(),
                class,
                tensor,
            ));
        } else {
            lines.push(format!("  ({key}): Object of type: {}", type_name(&value)));
        }
    }
    lines.join("\n").into_bound_py_any(r.py())
}

fn call<'py>(_: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyRuntimeError::new_err("ParameterDict should not be called."))
}

pub(super) fn methods() -> Vec<&'static Binding> {
    vec![
        binding!(Class, c"__init__", ["__init__(PyObject* parameters=None)"], init),
        binding!(Class, c"__len__", ["__len__()"], len),
        binding!(Class, c"__iter__", ["__iter__()"], iter),
        binding!(Class, c"__reversed__", ["__reversed__()"], reverse),
        binding!(Class, c"__contains__", ["__contains__(PyObject* key)"], contains),
        binding!(Class, c"__getitem__", ["__getitem__(PyObject* key)"], read),
        binding!(Class, c"__setitem__", ["__setitem__(PyObject* key, PyObject* value)"], write),
        binding!(Class, c"__delitem__", ["__delitem__(PyObject* key)"], delete),
        binding!(Class, c"keys", ["keys()"], keys),
        binding!(Class, c"values", ["values()"], values),
        binding!(Class, c"items", ["items()"], items),
        binding!(Class, c"get", ["get(PyObject* key, PyObject* default=None)"], get),
        binding!(
            Class,
            c"setdefault",
            ["setdefault(PyObject* key, PyObject* default=None)"],
            setdefault
        ),
        binding!(
            Class,
            c"fromkeys",
            ["fromkeys(PyObject* keys, PyObject* default=None)"],
            fromkeys
        ),
        binding!(Class, c"copy", ["copy()"], copy),
        binding!(Class, c"clear", ["clear()"], clear),
        binding!(Class, c"pop", ["pop(PyObject* key)"], pop),
        binding!(Class, c"popitem", ["popitem()"], popitem),
        binding!(Class, c"update", ["update(PyObject* parameters)"], update),
        binding!(Class, c"__or__", ["__or__(PyObject* other)"], union),
        binding!(Class, c"__ror__", ["__ror__(PyObject* other)"], reverse_union),
        binding!(Class, c"__ior__", ["__ior__(PyObject* other)"], merge),
        binding!(Class, c"extra_repr", ["extra_repr()"], repr),
        binding!(Class, c"__call__", ["__call__(PyObject* input)"], call),
    ]
}
