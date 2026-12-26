// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/csrc/utils/tensor_apply.cpp
//   ported torch/csrc/utils/tensor_apply.h

//! Visit coordinates in row-major order. A callback may read or modify any
//! input, including an expanded view, so release every lock before calling it.

use super::python_arg_parser::PythonArgs;
use super::python_numbers::pack_scalar;
use super::tensor_new::from_sequence;
use crate::binding::Object;
use crate::exceptions::without_gil;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use torch2rust::Tensor;
use torch2rust_aten::ops;

pub fn apply<'py>(r: &PythonArgs<'_, 'py>, count: usize) -> PyResult<Object<'py>> {
    let name = ["apply_", "map_", "map2_"][count];
    let py = r.py();
    let f = r.required(count)?;
    let a = r.self_tensor();
    let mut inputs = vec![a.shallow_clone()];
    for i in 0..count {
        inputs.push(r.tensor(i)?.shallow_clone());
    }
    if inputs.iter().any(Tensor::requires_grad) {
        return Err(PyRuntimeError::new_err(format!(
            "Can't call {name}() on Variable that requires grad. Use var.detach().{name}() instead."
        )));
    }
    if inputs.iter().any(|x| x.dtype() != a.dtype() || x.device() != a.device()) {
        return Err(PyTypeError::new_err(format!(
            "{name}: expected tensors of the same type and device"
        )));
    }
    if a.is_meta() {
        return Ok(r.self_object().clone());
    }
    if !a.is_cpu() {
        return Err(PyTypeError::new_err(format!("{name} is only implemented on CPU tensors")));
    }
    // The original reads physical storage and does not bump the variable's
    // version. Detached data views pin that storage across reentrant callbacks.
    let tensors = without_gil(py, || {
        let mut views = Vec::new();
        for x in &inputs {
            let mut t = x.try_data()?;
            if t.is_conj() {
                t = ops::_conj::call(&t)?;
            }
            if t.is_neg() {
                t = ops::_neg_view::call(&t)?;
            }
            if let Some(first) = views.first() {
                t = t.try_expand_as(first)?;
            }
            views.push(t);
        }
        Ok(views)
    })?;
    let sizes = tensors[0].sizes();
    let mut index = vec![0; sizes.len()];
    for _ in 0..tensors[0].numel() {
        let (target, values) = without_gil(py, || {
            let mut cells = Vec::with_capacity(tensors.len());
            let mut values = Vec::with_capacity(tensors.len());
            for t in &tensors {
                let mut cell = t.shallow_clone();
                for &i in &index {
                    cell = cell.try_select(0, i)?;
                }
                values.push(cell.try_item()?);
                cells.push(cell);
            }
            Ok((cells.swap_remove(0), values))
        })?;
        let args = PyTuple::new(
            py,
            values.into_iter().map(|x| pack_scalar(py, x)).collect::<PyResult<Vec<_>>>()?,
        )?;
        let result = f.call1(args)?;
        let value = from_sequence(&result, &[], target.dtype())?;
        without_gil(py, || target.try_fill_(&value))?;
        for (i, size) in index.iter_mut().zip(sizes.iter()).rev() {
            *i += 1;
            if *i < *size {
                break;
            }
            *i = 0;
        }
    }
    Ok(r.self_object().clone())
}
