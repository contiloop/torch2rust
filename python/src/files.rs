// SPDX-License-Identifier: BSD-3-Clause

//! `torch.save`, `torch.load` and the functions of the package `safetensors.torch`.
//!
//! The formats are in the crate `torch2rust-serialize`. This turns objects of Python into the
//! [`IValue`]s that it reads and writes. An object that an [`IValue`] cannot hold is an error that names
//! its class, so that a file never has something else than the program has given.

use crate::binding::Object;
use crate::device::{PyDevice, unpack_device, wrap_device};
use crate::dtype::{PyDtype, wrap_dtype};
use crate::exceptions::{OrRaise, warn, without_gil};
use crate::missing::NotInTorch2rust;
use crate::python_variable::{
    existing_hooks, parameter_class, tensor_class, tensor_of, wrap, wrap_with_class,
};
use crate::size::size_object;
use crate::utils::python_arg_parser::type_name;
use crate::utils::python_numbers::is_bool;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;
use std::path::PathBuf;
use torch2rust::safetensors;
use torch2rust::{Dict, DictKey, IValue, LoadOpts, MapLocation, Tensor};

/// Turns objects into values.
struct Writer<'py> {
    ordered_dict: Bound<'py, PyAny>,
    counter: Bound<'py, PyAny>,
    size: Bound<'py, PyAny>,
    /// The addresses of the containers around the present value.
    open: Vec<usize>,
}

impl<'py> Writer<'py> {
    fn new(py: Python<'py>) -> PyResult<Writer<'py>> {
        let collections = py.import("collections")?;
        Ok(Writer {
            ordered_dict: collections.getattr("OrderedDict")?,
            counter: collections.getattr("Counter")?,
            size: py.import("torch2rust._C")?.getattr("Size")?,
            open: Vec::new(),
        })
    }

    fn value(&mut self, object: &Bound<'py, PyAny>) -> PyResult<IValue> {
        let py = object.py();
        let class = object.get_type();
        if object.is_none() {
            return Ok(IValue::None);
        }
        if is_bool(object) {
            return Ok(IValue::Bool(object.extract()?));
        }
        if object.is_exact_instance_of::<PyInt>() {
            return object
                .extract()
                .map(IValue::Int)
                .map_err(|_| NotInTorch2rust::error("saving integers of more than 64 bits"));
        }
        if object.is_exact_instance_of::<PyFloat>() {
            return Ok(IValue::Double(object.extract()?));
        }
        if object.is_exact_instance_of::<PyString>() {
            return Ok(IValue::from(object.extract::<String>()?));
        }
        if class.is(tensor_class(py)) || class.is(parameter_class(py)) {
            return tensor_value(object);
        }
        if let Ok(dtype) = object.cast_exact::<PyDtype>() {
            return Ok(IValue::ScalarType(dtype.get().0));
        }
        if let Ok(device) = object.cast_exact::<PyDevice>() {
            return Ok(IValue::Device(device.get().0));
        }
        if class.is(&self.size) {
            return Ok(IValue::Size(object.extract()?));
        }
        let is_container = object.is_exact_instance_of::<PyList>()
            || object.is_exact_instance_of::<PyTuple>()
            || object.is_exact_instance_of::<PyDict>()
            || class.is(&self.ordered_dict)
            || class.is(&self.counter);
        if !is_container {
            let name = class.fully_qualified_name()?;
            return Err(NotInTorch2rust::error(&format!("saving objects of the class {name}")));
        }
        let address = object.as_ptr() as usize;
        if self.open.contains(&address) {
            return Err(PyValueError::new_err(
                "torch2rust cannot save an object that contains itself",
            ));
        }
        self.open.push(address);
        let value = self.container(object)?;
        self.open.pop();
        Ok(value)
    }

    fn container(&mut self, object: &Bound<'py, PyAny>) -> PyResult<IValue> {
        if let Ok(dict) = object.cast::<PyDict>() {
            let mut result = Dict::with_capacity(dict.len());
            // An `OrderedDict` has an order of its own, which only its methods know.
            for item in dict.call_method0("items")?.try_iter()? {
                let (key, value) = item?.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
                result.insert(dict_key(&key)?, self.value(&value)?);
            }
            if object.is_instance(&self.counter)? {
                result.set_counter(true);
            } else if object.is_instance(&self.ordered_dict)? {
                result.set_ordered(true);
                if let Some(metadata) = object.getattr_opt("_metadata")? {
                    let IValue::Dict(metadata) = self.value(&metadata)? else {
                        return Err(PyTypeError::new_err("_metadata must be a dictionary"));
                    };
                    result.set_metadata(Some(metadata));
                }
            }
            return Ok(IValue::Dict(result));
        }
        let is_list = object.is_instance_of::<PyList>();
        let items =
            object.try_iter()?.map(|item| self.value(&item?)).collect::<PyResult<Vec<_>>>()?;
        Ok(if is_list { IValue::List(items) } else { IValue::Tuple(items) })
    }
}

fn tensor_value(object: &Bound<'_, PyAny>) -> PyResult<IValue> {
    let py = object.py();
    if !object.getattr("__dict__")?.cast::<PyDict>()?.is_empty() {
        return Err(NotInTorch2rust::error(
            "saving the attributes that a program has given a tensor",
        ));
    }
    let has_hooks = match existing_hooks(object) {
        Some(hooks) => !hooks.is_empty(py)?,
        None => false,
    };
    if has_hooks {
        warn(
            py,
            "backward hooks defined on a tensor won't be serialized; add them again after loading",
        )?;
    }
    let tensor = tensor_of(object).shallow_clone();
    let is_parameter = object.get_type().is(parameter_class(py));
    Ok(if is_parameter { IValue::Parameter(tensor) } else { IValue::Tensor(tensor) })
}

fn dict_key(key: &Bound<'_, PyAny>) -> PyResult<DictKey> {
    if key.is_exact_instance_of::<PyString>() {
        Ok(DictKey::from(key.extract::<String>()?))
    } else if is_bool(key) {
        Ok(DictKey::Bool(key.extract()?))
    } else if key.is_exact_instance_of::<PyInt>() {
        Ok(DictKey::Int(key.extract()?))
    } else if key.is_exact_instance_of::<PyFloat>() {
        Ok(DictKey::Double(key.extract()?))
    } else {
        let name = type_name(key);
        Err(NotInTorch2rust::error(&format!("saving dictionaries with keys of the class {name}")))
    }
}

pub fn to_object<'py>(py: Python<'py>, value: &IValue) -> PyResult<Object<'py>> {
    Ok(match value {
        IValue::None => py.None().into_bound(py),
        IValue::Tensor(tensor) => wrap(py, tensor.shallow_clone())?,
        IValue::Parameter(tensor) => parameter_object(py, tensor)?,
        IValue::Double(value) => value.into_bound_py_any(py)?,
        IValue::Int(value) => value.into_bound_py_any(py)?,
        IValue::Bool(value) => value.into_bound_py_any(py)?,
        IValue::String(text) => PyString::new(py, text).into_any(),
        IValue::Device(device) => wrap_device(py, *device)?.into_any(),
        IValue::ScalarType(dtype) => wrap_dtype(py, *dtype)?.into_any(),
        IValue::List(items) => {
            let items =
                items.iter().map(|item| to_object(py, item)).collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any()
        }
        IValue::Tuple(items) => {
            let items =
                items.iter().map(|item| to_object(py, item)).collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, items)?.into_any()
        }
        IValue::Size(sizes) => size_object(py, sizes)?.into_any(),
        IValue::Dict(dict) => dict_object(py, dict)?,
        other => return Err(NotInTorch2rust::error(&format!("a file with {other:?}"))),
    })
}

/// The object of a parameter. A file can name one parameter several times.
fn parameter_object<'py>(py: Python<'py>, tensor: &Tensor) -> PyResult<Object<'py>> {
    match tensor.as_impl().pyobj_slot().load_pyobj() {
        Some(_) => wrap(py, tensor.shallow_clone()),
        None => wrap_with_class(tensor.shallow_clone(), &parameter_class(py)),
    }
}

fn dict_object<'py>(py: Python<'py>, dict: &Dict) -> PyResult<Object<'py>> {
    let result = if dict.is_counter() {
        py.import("collections")?.getattr("Counter")?.call0()?
    } else if dict.is_ordered() {
        py.import("collections")?.getattr("OrderedDict")?.call0()?
    } else {
        PyDict::new(py).into_any()
    };
    for (key, value) in dict.iter() {
        let key = to_object(py, &IValue::from(key.clone()))?;
        result.set_item(key, to_object(py, value)?)?;
    }
    if let Some(metadata) = dict.metadata() {
        result.setattr("_metadata", dict_object(py, metadata)?)?;
    }
    Ok(result)
}

/// The path of an argument, or `None` for an open file.
fn path<'py>(file: &Bound<'py, PyAny>, method: &str) -> PyResult<Option<PathBuf>> {
    if file.is_instance_of::<PyString>() || file.hasattr("__fspath__")? {
        return file.extract().map(Some);
    }
    if file.hasattr(method)? {
        return Ok(None);
    }
    Err(PyTypeError::new_err(format!(
        "expected a path or a file with the method {method}, but got {}",
        type_name(file)
    )))
}

/// `torch.save`.
#[pyfunction]
#[pyo3(signature = (obj, f, pickle_module=None, pickle_protocol=2, _use_new_zipfile_serialization=true))]
fn save<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    f: &Bound<'py, PyAny>,
    pickle_module: Option<&Bound<'py, PyAny>>,
    pickle_protocol: i64,
    _use_new_zipfile_serialization: bool,
) -> PyResult<()> {
    let _ = pickle_module;
    if pickle_protocol != 2 {
        return Err(NotInTorch2rust::error("torch.save with another pickle_protocol than 2"));
    }
    if !_use_new_zipfile_serialization {
        return Err(NotInTorch2rust::error("torch.save in the format before PyTorch 1.6"));
    }
    let path = path(f, "write")?;
    let value = Writer::new(py)?.value(obj)?;
    if let Some(path) = path {
        return without_gil(py, || torch2rust::try_save(value, path));
    }
    let bytes = without_gil(py, || {
        let mut bytes = Vec::new();
        torch2rust::try_save_to(value, &mut bytes)?;
        Ok(bytes)
    })?;
    f.call_method1("write", (PyBytes::new(py, &bytes),)).map(drop)
}

fn map_location(location: &Bound<'_, PyAny>) -> PyResult<MapLocation> {
    if let Ok(names) = location.cast::<PyDict>() {
        let mut result = HashMap::new();
        for (from, to) in names.iter() {
            result.insert(from.extract::<String>()?, unpack_device(&to)?.to_string());
        }
        return Ok(MapLocation::Each(result));
    }
    if location.is_callable() {
        return Err(NotInTorch2rust::error("torch.load with a function as map_location"));
    }
    Ok(MapLocation::All(unpack_device(location)?.to_string()))
}

/// `torch.load`. A file never runs code, so `weights_only=False` is an error.
#[pyfunction]
#[pyo3(signature = (f, map_location=None, pickle_module=None, *, weights_only=None, mmap=None, **pickle_load_args))]
fn load<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    map_location: Option<&Bound<'py, PyAny>>,
    pickle_module: Option<&Bound<'py, PyAny>>,
    weights_only: Option<bool>,
    mmap: Option<bool>,
    pickle_load_args: Option<&Bound<'py, PyDict>>,
) -> PyResult<Object<'py>> {
    if pickle_module.is_some() || pickle_load_args.is_some_and(|args| !args.is_empty()) {
        return Err(NotInTorch2rust::error("torch.load with pickle_module or arguments for it"));
    }
    if mmap == Some(true) {
        return Err(NotInTorch2rust::error("torch.load with mmap=True"));
    }
    let map_location = map_location.map(self::map_location).transpose()?;
    let opts = LoadOpts { map_location, weights_only: weights_only.unwrap_or(true) };
    let value = if let Some(path) = path(f, "read")? {
        without_gil(py, || torch2rust::try_load_opts(path, opts))?
    } else {
        let bytes = read(f)?;
        without_gil(py, || torch2rust::try_load_from_opts(Cursor::new(bytes), opts))?
    };
    to_object(py, &value)
}

fn read(file: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    Ok(file.call_method0("read")?.cast::<PyBytes>()?.as_bytes().to_vec())
}

/// A dictionary from names to tensors, for safetensors.
fn tensor_dict(tensors: &Bound<'_, PyAny>) -> PyResult<Dict> {
    let error = || PyValueError::new_err("Expected a dict of [str, torch.Tensor]");
    let tensors = tensors.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err(format!(
            "Expected a dict of [str, torch.Tensor] but received {}",
            tensors.get_type()
        ))
    })?;
    let mut result = Dict::with_capacity(tensors.len());
    for (name, tensor) in tensors.iter() {
        let tensor = crate::python_variable::as_tensor(&tensor).ok_or_else(error)?.shallow_clone();
        result.insert(name.extract::<String>().map_err(|_| error())?, tensor);
    }
    Ok(result)
}

type Metadata = Option<BTreeMap<String, String>>;

#[pyfunction]
#[pyo3(signature = (tensors, filename, metadata=None))]
fn save_file(
    py: Python<'_>,
    tensors: &Bound<'_, PyAny>,
    filename: PathBuf,
    metadata: Metadata,
) -> PyResult<()> {
    let tensors = tensor_dict(tensors)?;
    let opts =
        safetensors::SaveFileOpts { metadata: metadata.unwrap_or_default().into_iter().collect() };
    without_gil(py, || safetensors::try_save_file_opts(&tensors, filename, opts))
}

#[pyfunction]
#[pyo3(name = "save", signature = (tensors, metadata=None))]
fn save_bytes<'py>(
    py: Python<'py>,
    tensors: &Bound<'py, PyAny>,
    metadata: Metadata,
) -> PyResult<Bound<'py, PyBytes>> {
    let tensors = tensor_dict(tensors)?;
    let metadata = metadata.unwrap_or_default().into_iter().collect();
    let bytes = without_gil(py, || safetensors::try_save(&tensors, &metadata))?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
#[pyo3(signature = (filename, device=None), text_signature = "(filename, device='cpu')")]
fn load_file<'py>(
    py: Python<'py>,
    filename: PathBuf,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Object<'py>> {
    let mut opts = safetensors::LoadFileOpts::default();
    if let Some(device) = device {
        opts.device = unpack_device(device)?;
    }
    let dict = without_gil(py, || safetensors::try_load_file_opts(filename, opts))?;
    dict_object(py, &dict)
}

#[pyfunction]
#[pyo3(name = "load")]
fn load_bytes<'py>(py: Python<'py>, data: &Bound<'py, PyBytes>) -> PyResult<Object<'py>> {
    let data = data.as_bytes();
    let dict = without_gil(py, || safetensors::try_load(data))?;
    dict_object(py, &dict)
}

#[pyfunction]
fn load_metadata(filename: PathBuf) -> PyResult<BTreeMap<String, String>> {
    let metadata = safetensors::try_load_metadata(filename).or_raise()?;
    Ok(metadata.into_iter().collect())
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(save, module)?)?;
    module.add_function(wrap_pyfunction!(load, module)?)?;
    let files = crate::add_module(module, "_safetensors")?;
    files.add_function(wrap_pyfunction!(save_file, &files)?)?;
    files.add_function(wrap_pyfunction!(load_file, &files)?)?;
    files.add_function(wrap_pyfunction!(load_metadata, &files)?)?;
    files.add("save", wrap_pyfunction!(save_bytes, &files)?)?;
    files.add("load", wrap_pyfunction!(load_bytes, &files)?)?;
    Ok(())
}
