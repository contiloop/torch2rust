// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/utils/data/_utils/collate.py

//! Turns the items of a batch into tensors, by the rules for the types of Python.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::without_gil;
use crate::python_variable::{as_tensor, is_tensor, wrap};
use crate::utils::data::in_worker;
use crate::utils::data::shared_memory::shared_tensor;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBytes, PyDict, PyFloat, PyInt, PyList, PyMapping, PySequence, PyString, PyTuple, PyType,
};
use torch2rust::Tensor;
use torch2rust::utils::data::try_default_collate;
use torch2rust_aten::ops;

type Items<'py> = Vec<Bound<'py, PyAny>>;

/// A function of `torch`, such as `as_tensor`.
fn torch_function<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    py.import("torch2rust._C._VariableFunctions")?.getattr(name)
}

fn is_numpy(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(object.get_type().module()?.to_cow()? == "numpy")
}

/// Arrays of texts and of objects stay as they are.
fn is_array_of_numbers(array: &Bound<'_, PyAny>) -> PyResult<bool> {
    let name: String = array.getattr("dtype")?.getattr("str")?.extract()?;
    Ok(!name.contains(['S', 'a', 'U', 'O']))
}

fn is_array(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(is_numpy(object)? && object.get_type().name()? == "ndarray")
}

/// A tuple whose parts have names.
fn is_namedtuple(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(object.is_instance_of::<PyTuple>() && object.hasattr("_fields")?)
}

/// A collection of the class of `like`: a changed copy if it can be changed, or a new one from `items`.
/// `None` if the class allows neither.
fn rebuild<'py>(
    like: &Bound<'py, PyAny>,
    mutable: &str,
    items: &Bound<'py, PyAny>,
    fill: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<()>,
) -> PyResult<Option<Object<'py>>> {
    let py = like.py();
    let is_mutable = like.is_instance(&py.import("collections.abc")?.getattr(mutable)?)?;
    let make = || {
        if !is_mutable {
            return like.get_type().call1((items,));
        }
        let copy = py.import("copy")?.call_method1("copy", (like,))?;
        fill(&copy)?;
        Ok(copy)
    };
    match make() {
        Ok(result) => Ok(Some(result)),
        Err(error) if error.is_instance_of::<PyTypeError>(py) => Ok(None),
        Err(error) => Err(error),
    }
}

fn mapping_like<'py>(
    like: &Bound<'py, PyAny>,
    values: Bound<'py, PyDict>,
) -> PyResult<Object<'py>> {
    if like.is_exact_instance_of::<PyDict>() {
        return Ok(values.into_any());
    }
    let fill = |copy: &Bound<'py, PyAny>| copy.call_method1("update", (&values,)).map(drop);
    let result = rebuild(like, "MutableMapping", values.as_any(), fill)?;
    Ok(result.unwrap_or_else(|| values.into_any()))
}

fn sequence_like<'py>(like: &Bound<'py, PyAny>, values: Items<'py>) -> PyResult<Object<'py>> {
    let list = PyList::new(like.py(), &values)?;
    if like.is_exact_instance_of::<PyList>() {
        return Ok(list.into_any());
    }
    let fill = |copy: &Bound<'py, PyAny>| {
        values.iter().enumerate().try_for_each(|(i, value)| copy.set_item(i, value))
    };
    let result = rebuild(like, "MutableSequence", list.as_any(), fill)?;
    Ok(result.unwrap_or_else(|| list.into_any()))
}

/// `default_convert`: arrays and numbers of NumPy become tensors, and everything else stays.
fn convert<'py>(data: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let py = data.py();
    if is_tensor(data) {
        return Ok(data.clone());
    }
    if is_numpy(data)? {
        let name = data.get_type().name()?.to_string();
        let is_text = matches!(&*name, "str_" | "string_" | "bytes_");
        if is_text || (name == "ndarray" && !is_array_of_numbers(data)?) {
            return Ok(data.clone());
        }
        return torch_function(py, "as_tensor")?.call1((data,));
    }
    if let Ok(mapping) = data.cast::<PyMapping>() {
        let values = PyDict::new(py);
        for key in mapping.keys()?.iter() {
            values.set_item(&key, convert(&data.get_item(&key)?)?)?;
        }
        return mapping_like(data, values);
    }
    let is_text = data.is_instance_of::<PyString>() || data.is_instance_of::<PyBytes>();
    if is_text || !data.is_instance_of::<PySequence>() {
        return Ok(data.clone());
    }
    let values = data.try_iter()?.map(|item| convert(&item?)).collect::<PyResult<Items>>()?;
    if is_namedtuple(data)? {
        return data.get_type().call1(PyTuple::new(py, values)?);
    }
    if data.is_instance_of::<PyTuple>() {
        return Ok(PyList::new(py, values)?.into_any());
    }
    sequence_like(data, values)
}

fn unknown_type(ty: &Bound<'_, PyAny>) -> PyErr {
    PyTypeError::new_err(format!(
        "default_collate: batch must contain tensors, numpy arrays, numbers, dicts or lists; found {ty}"
    ))
}

/// The function of the map for the class of the element, or for one that it inherits from.
fn find_function<'py>(
    element: &Bound<'py, PyAny>,
    map: &Bound<'py, PyDict>,
) -> PyResult<Option<Object<'py>>> {
    if let Some(function) = map.get_item(element.get_type())? {
        return Ok(Some(function));
    }
    for (class, function) in map.iter() {
        if element.is_instance(&class)? {
            return Ok(Some(function));
        }
    }
    Ok(None)
}

/// `collate`. The map has functions for types, which `default_collate` takes from
/// `default_collate_fn_map`.
fn collate<'py>(elements: Object<'py>, map: Option<&Bound<'py, PyDict>>) -> PyResult<Object<'py>> {
    let batch = elements.try_iter()?.collect::<PyResult<Items>>()?;
    let Some(first) = batch.first().cloned() else {
        return Err(PyIndexError::new_err("list index out of range"));
    };
    let py = first.py();
    if let Some(map) = map {
        if let Some(function) = find_function(&first, map)? {
            let options = PyDict::new(py);
            options.set_item("collate_fn_map", map)?;
            return function.call((elements,), Some(&options));
        }
        if is_numpy(&first)? && !first.is_instance_of::<PyString>() {
            return collate_numpy(batch, map);
        }
    }
    if first.is_instance_of::<PyMapping>() {
        let values = PyDict::new(py);
        for key in first.try_iter()? {
            let key = key?;
            let column = batch.iter().map(|item| item.get_item(&key));
            let column = PyList::new(py, column.collect::<PyResult<Items>>()?)?;
            values.set_item(&key, collate(column.into_any(), map)?)?;
        }
        return mapping_like(&first, values);
    }
    let is_named = is_namedtuple(&first)?;
    if !is_named && !first.is_instance_of::<PySequence>() {
        return Err(unknown_type(&first.get_type()));
    }
    let rows = batch.iter().map(|item| item.try_iter()?.collect::<PyResult<Items>>());
    let rows = rows.collect::<PyResult<Vec<Items>>>()?;
    if !is_named && rows.iter().any(|row| row.len() != rows[0].len()) {
        return Err(PyRuntimeError::new_err(
            "each element in list of batch should be of equal size",
        ));
    }
    let len = rows.iter().map(Vec::len).min().unwrap_or(0);
    // A function of the map can return its elements as they are, which are a tuple in the original.
    let columns = (0..len)
        .map(|i| collate(PyTuple::new(py, rows.iter().map(|row| &row[i]))?.into_any(), map));
    let values = columns.collect::<PyResult<Items>>()?;
    if is_named {
        first.get_type().call1(PyTuple::new(py, values)?)
    } else if first.is_instance_of::<PyTuple>() {
        Ok(PyList::new(py, values)?.into_any())
    } else {
        sequence_like(&first, values)
    }
}

fn collate_numpy<'py>(batch: Items<'py>, map: &Bound<'py, PyDict>) -> PyResult<Object<'py>> {
    let (py, first) = (map.py(), &batch[0]);
    let as_tensor = torch_function(py, "as_tensor")?;
    if !is_array(first)? {
        // Numbers.
        return as_tensor.call1((PyList::new(py, batch)?,));
    }
    if !is_array_of_numbers(first)? {
        return Err(unknown_type(&first.getattr("dtype")?));
    }
    let tensors = batch.iter().map(|array| as_tensor.call1((array,)));
    collate(PyList::new(py, tensors.collect::<PyResult<Items>>()?)?.into_any(), Some(map))
}

fn items_of<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Items<'py>> {
    r.required(0)?.try_iter()?.collect()
}

/// `collate_tensor_fn`. A worker puts a large batch directly where the main process finds it.
fn collate_tensors<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let batch = items_of(r)?;
    let mut tensors = Vec::with_capacity(batch.len());
    for item in &batch {
        let tensor = as_tensor(item).ok_or_else(|| {
            PyTypeError::new_err(format!("expected Tensor, but got {}", item.get_type()))
        })?;
        tensors.push(tensor.shallow_clone());
    }
    let in_worker = in_worker();
    let batch = without_gil(r.py(), || {
        let shared = if in_worker { shared_batch(&tensors)? } else { None };
        shared.map_or_else(|| try_default_collate(tensors), Ok)
    })?;
    wrap(r.py(), batch)
}

/// The tensors one after the other in shared memory, if they are large and alike.
fn shared_batch(tensors: &[Tensor]) -> torch2rust::Result<Option<Tensor>> {
    let first = &tensors[0];
    let is_alike = |tensor: &Tensor| {
        tensor.is_cpu()
            && !tensor.requires_grad()
            && tensor.dtype() == first.dtype()
            && tensor.is_same_size(first)
    };
    if !tensors.iter().all(is_alike) {
        return Ok(None);
    }
    let mut size = vec![tensors.len() as i64];
    size.extend(first.sizes());
    let Some(batch) = shared_tensor(&size, first.dtype())? else { return Ok(None) };
    ops::stack_out::call(tensors, 0, &batch)?;
    Ok(Some(batch))
}

fn collate_floats<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let batch = items_of(r)?;
    let numbers = batch.iter().map(|number| number.extract()).collect::<PyResult<Vec<f64>>>()?;
    r.call(|| try_default_collate(numbers))
}

fn collate_integers<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    torch_function(r.py(), "tensor")?.call1((PyList::new(r.py(), items_of(r)?)?,))
}

fn collate_texts<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.required(0)
}

fn collate_function<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let map = r.object(1).filter(|map| !map.is_none()).map(|map| map.to_owned());
    let map = map.map(|map| map.cast_into::<PyDict>()).transpose()?;
    collate(r.required(0)?, map.as_ref())
}

fn default_map<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let map = py.import("torch2rust._C._data")?.getattr("default_collate_fn_map")?;
    Ok(map.cast_into()?)
}

fn default_collate<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    collate(r.required(0)?, Some(&default_map(r.py())?))
}

fn default_convert<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    convert(&r.object(0).map_or_else(|| r.py().None().into_bound(r.py()), |data| data.to_owned()))
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let add = |binding: &'static Binding| -> PyResult<Object<'_>> {
        let function = binding.function(py, "torch2rust.utils.data._utils.collate")?;
        module.add(binding.name(), &function)?;
        Ok(function)
    };
    add(binding!(
        Torch,
        c"default_collate",
        ["default_collate(PyObject* batch)"],
        default_collate,
        "Turns a list of items into one item with tensors that have a dimension more. Tensors, arrays and \
         numbers become tensors, texts become a list, and dictionaries, tuples and lists keep their form."
    ))?;
    add(binding!(
        Torch,
        c"default_convert",
        ["default_convert(PyObject* data)"],
        default_convert,
        "Turns arrays of NumPy into tensors, also inside of dictionaries, tuples and lists."
    ))?;
    add(binding!(
        Torch,
        c"collate",
        ["collate(PyObject* batch, *, PyObject* collate_fn_map=None)"],
        collate_function,
        "Like `default_collate`, with functions of your own for some types."
    ))?;
    let functions: [(Vec<Bound<'_, PyType>>, &'static Binding); 4] = [
        (
            vec![crate::python_variable::tensor_class(py).to_owned()],
            binding!(
                Torch,
                c"collate_tensor_fn",
                ["collate_tensor_fn(PyObject* batch, *, PyObject* collate_fn_map=None)"],
                collate_tensors
            ),
        ),
        (
            vec![py.get_type::<PyFloat>()],
            binding!(
                Torch,
                c"collate_float_fn",
                ["collate_float_fn(PyObject* batch, *, PyObject* collate_fn_map=None)"],
                collate_floats
            ),
        ),
        (
            vec![py.get_type::<PyInt>()],
            binding!(
                Torch,
                c"collate_int_fn",
                ["collate_int_fn(PyObject* batch, *, PyObject* collate_fn_map=None)"],
                collate_integers
            ),
        ),
        (
            vec![py.get_type::<PyString>(), py.get_type::<PyBytes>()],
            binding!(
                Torch,
                c"collate_str_fn",
                ["collate_str_fn(PyObject* batch, *, PyObject* collate_fn_map=None)"],
                collate_texts
            ),
        ),
    ];
    let map = PyDict::new(py);
    for (classes, binding) in functions {
        let function = add(binding)?;
        for class in classes {
            map.set_item(class, &function)?;
        }
    }
    module.add("default_collate_fn_map", map)
}
