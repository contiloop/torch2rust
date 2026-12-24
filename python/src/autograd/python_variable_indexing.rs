// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/python_variable_indexing.h (missing: tracing, symbolic numbers)
//   partial torch/csrc/autograd/python_variable_indexing.cpp (missing: tracing, symbolic numbers, quantized values)

//! `x[index]` and `x[index] = value`. This turns the index into that of
//! [`torch2rust_aten::tensor_indexing`], which has the rules.

use crate::binding::Object;
use crate::exceptions::{warn, without_gil};
use crate::python_variable::{
    as_tensor, is_exact_tensor, is_tensor, tensor_class, tensor_of, wrap,
};
use crate::utils::python_arg_parser::{Overloaded, type_name};
use crate::utils::python_numbers::{check_long, is_bool, unpack_index};
use crate::utils::python_torch_function::{dispatch, has_torch_function};
use crate::utils::tensor_new::{indexing_tensor_from_data, value_to_tensor};
use crate::utils::tensor_numpy::is_array;
use pyo3::exceptions::PyIndexError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice, PyTuple};
use torch2rust::{Slice, Tensor, TensorIndex};

pub fn is_sequence(object: &Bound<'_, PyAny>) -> bool {
    // SAFETY: the pointer is that of an object.
    unsafe { ffi::PySequence_Check(object.as_ptr()) != 0 }
}

/// The parts of a slice. A part that is no integer uses its `__index__`.
fn unpack_slice(slice: &Bound<'_, PySlice>) -> PyResult<Slice> {
    let part = |name: &str| -> PyResult<Option<i64>> {
        let value = slice.getattr(name)?;
        if value.is_none() { Ok(None) } else { unpack_index(&value).map(Some) }
    };
    Ok(Slice::new(part("start")?, part("stop")?, part("step")?))
}

fn unpack_one(tensor: &Tensor, object: &Bound<'_, PyAny>) -> PyResult<TensorIndex> {
    let py = object.py();
    Ok(if let Ok(slice) = object.cast::<PySlice>() {
        TensorIndex::Slice(unpack_slice(slice)?)
    } else if object.is_none() {
        TensorIndex::None
    } else if object.is(py.Ellipsis()) {
        TensorIndex::Ellipsis
    } else if is_bool(object) {
        TensorIndex::Boolean(object.extract()?)
    } else if let Some(index) = as_tensor(object) {
        TensorIndex::Tensor(index.shallow_clone())
    } else if check_long(object)? {
        TensorIndex::Integer(unpack_index(object)?)
    } else if is_sequence(object) {
        TensorIndex::Tensor(indexing_tensor_from_data(tensor, object)?)
    } else {
        let index = unpack_index(object).map_err(|_| {
            PyIndexError::new_err(format!(
                "only integers, slices (`:`), ellipsis (`...`), None and long or byte Variables \
                 are valid indices (got {})",
                type_name(object)
            ))
        })?;
        TensorIndex::Integer(index)
    })
}

/// Whether a list stands for one index per dimension. NumPy once read lists in this way.
fn treat_sequence_as_tuple(index: &Bound<'_, PyAny>) -> PyResult<bool> {
    if index.is_instance_of::<PyTuple>() {
        return Ok(true);
    }
    if is_tensor(index) || !is_sequence(index) || is_array(index)? {
        return Ok(false);
    }
    let Ok(length) = index.len() else { return Ok(false) };
    if length >= 32 {
        return Ok(false);
    }
    for i in 0..length {
        let Ok(item) = index.get_item(i) else { return Ok(false) };
        let is_index = is_tensor(&item)
            || is_sequence(&item)
            || item.is_instance_of::<PySlice>()
            || item.is_none()
            || item.is(index.py().Ellipsis());
        if is_index {
            warn(
                index.py(),
                "Using a non-tuple sequence for multidimensional indexing is deprecated and will be \
                 changed in pytorch 2.9; use x[tuple(seq)] instead of x[seq]. In pytorch 2.9 this \
                 will be interpreted as tensor index, x[torch.tensor(seq)], which will result either \
                 in an error or a different result",
            )?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn unpack(tensor: &Tensor, index: &Bound<'_, PyAny>) -> PyResult<Vec<TensorIndex>> {
    if treat_sequence_as_tuple(index)? {
        index.try_iter()?.map(|item| unpack_one(tensor, &item?)).collect()
    } else {
        Ok(vec![unpack_one(tensor, index)?])
    }
}

/// `handle_torch_function_indexing`: a class of tensors with its own `x[index]`.
fn overridden<'py>(
    object: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
    value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Object<'py>>> {
    let py = object.py();
    let mut overloaded = Overloaded::default();
    let mut look_at = |object: &Bound<'py, PyAny>| -> PyResult<()> {
        if !is_exact_tensor(object) && has_torch_function(object)? {
            overloaded.append(object)?;
        }
        Ok(())
    };
    look_at(object)?;
    if let Ok(tuple) = index.cast::<PyTuple>() {
        tuple.iter().try_for_each(|item| look_at(&item))?;
    } else {
        look_at(index)?;
    }
    value.map_or(Ok(()), look_at)?;
    if overloaded.is_empty() {
        return Ok(None);
    }
    let name = if value.is_some() { "__setitem__" } else { "__getitem__" };
    let function = tensor_class(py).getattr(name)?;
    let args = PyTuple::new(py, [object, index].into_iter().chain(value).collect::<Vec<_>>())?;
    dispatch(&function, &args, &PyDict::new(py), &overloaded).map(Some)
}

pub fn getitem<'py>(
    object: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
) -> PyResult<Object<'py>> {
    if let Some(result) = overridden(object, index, None)? {
        return Ok(result);
    }
    let tensor = tensor_of(object);
    let indices = unpack(tensor, index)?;
    wrap(object.py(), without_gil(object.py(), || tensor.try_i(indices))?)
}

pub fn setitem<'py>(
    object: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<()> {
    if overridden(object, index, Some(value))?.is_some() {
        return Ok(());
    }
    let tensor = tensor_of(object);
    let value = value_to_tensor(object.py(), tensor, value)?;
    let indices = unpack(tensor, index)?;
    without_gil(object.py(), || tensor.try_i_put_(indices, &value))
}
