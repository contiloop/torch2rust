// SPDX-License-Identifier: BSD-3-Clause

//! Tensor and iterable arguments of `torch.nn.utils.clip_grad`.

use crate::binding::Object;
use crate::exceptions::{warn, without_gil};
use crate::python_variable::{as_tensor, is_tensor, tensor_class, wrap};
use pyo3::exceptions::{PyAttributeError, PyFutureWarning, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyFloat;
use torch2rust::Tensor;
use torch2rust::nn::utils::{self, ClipGradNormOpts, ClipGradValueOpts};

fn number(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    value.py().get_type::<PyFloat>().call1((value,))?.extract()
}

fn collect(value: &Bound<'_, PyAny>, parameters: bool, warn_empty: bool) -> PyResult<Vec<Tensor>> {
    let py = value.py();
    if let Some(tensor) = as_tensor(value) {
        return Ok(vec![tensor.shallow_clone()]);
    }
    let mut tensors = Vec::new();
    for (index, item) in value.try_iter()?.enumerate() {
        let item = item?;
        if let Some(tensor) = as_tensor(&item) {
            tensors.push(tensor.shallow_clone());
        } else if !parameters && index > 0 && item.is_none() {
            return Err(PyRuntimeError::new_err(format!(
                "Tensors of the first list of nested Tensor lists are supposed to be defined but the {index}-th Tensor is not."
            )));
        } else if !parameters && index > 0 {
            return Err(PyTypeError::new_err(
                "_group_tensors_by_device_and_dtype(): incompatible function arguments",
            ));
        } else {
            let attr = if parameters { "grad" } else { "device" };
            return Err(PyAttributeError::new_err(format!(
                "'{}' object has no attribute '{attr}'",
                item.get_type().name()?
            )));
        }
    }
    if warn_empty
        && tensors.is_empty()
        && value.is_instance(&py.import("types")?.getattr("GeneratorType")?)?
    {
        warn(py, "`parameters` is an empty generator, no gradient clipping will occur.")?;
    }
    Ok(tensors)
}

#[pyfunction(signature=(parameters, max_norm, norm_type=2.0, error_if_nonfinite=false, foreach=None))]
fn clip_grad_norm_<'py>(
    parameters: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = number)] max_norm: f64,
    #[pyo3(from_py_with = number)] norm_type: f64,
    error_if_nonfinite: bool,
    foreach: Option<bool>,
) -> PyResult<Object<'py>> {
    let py = parameters.py();
    let parameters = collect(parameters, true, true)?;
    let opts = ClipGradNormOpts { norm_type, error_if_nonfinite, foreach };
    wrap(py, without_gil(py, || utils::try_clip_grad_norm__opts(&parameters, max_norm, opts))?)
}

#[pyfunction(signature=(parameters, max_norm, norm_type=2.0, error_if_nonfinite=false, foreach=None))]
fn clip_grad_norm<'py>(
    parameters: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = number)] max_norm: f64,
    #[pyo3(from_py_with = number)] norm_type: f64,
    error_if_nonfinite: bool,
    foreach: Option<bool>,
) -> PyResult<Object<'py>> {
    let py = parameters.py();
    PyErr::warn(py, py.get_type::<PyFutureWarning>().as_any(),
        c"`torch.nn.utils.clip_grad_norm` is now deprecated in favor of `torch.nn.utils.clip_grad_norm_`.", 1)?;
    clip_grad_norm_(parameters, max_norm, norm_type, error_if_nonfinite, foreach)
}

#[pyfunction(signature=(tensors, norm_type=2.0, error_if_nonfinite=false, foreach=None))]
fn _get_total_norm<'py>(
    tensors: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = number)] norm_type: f64,
    error_if_nonfinite: bool,
    foreach: Option<bool>,
) -> PyResult<Object<'py>> {
    let py = tensors.py();
    let foreach =
        if foreach.is_none() && is_tensor(tensors) && !tensors.get_type().is(tensor_class(py)) {
            Some(false)
        } else {
            foreach
        };
    let tensors = collect(tensors, false, false)?;
    let opts = ClipGradNormOpts { norm_type, error_if_nonfinite, foreach };
    wrap(py, without_gil(py, || utils::try_get_total_norm_opts(&tensors, opts))?)
}

#[pyfunction(signature=(parameters, max_norm, total_norm, foreach=None))]
fn _clip_grads_with_norm_(
    parameters: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = number)] max_norm: f64,
    total_norm: &Bound<'_, PyAny>,
    foreach: Option<bool>,
) -> PyResult<()> {
    let py = parameters.py();
    let parameters = collect(parameters, true, false)?;
    let norm = as_tensor(total_norm)
        .ok_or_else(|| PyTypeError::new_err("expected a Tensor for total_norm"))?;
    without_gil(py, || {
        utils::try_clip_grads_with_norm__opts(
            &parameters,
            max_norm,
            norm,
            ClipGradValueOpts { foreach },
        )
    })
}

#[pyfunction(signature=(parameters, clip_value, foreach=None))]
fn clip_grad_value_(
    parameters: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = number)] clip_value: f64,
    foreach: Option<bool>,
) -> PyResult<()> {
    let py = parameters.py();
    let parameters = collect(parameters, true, false)?;
    without_gil(py, || {
        utils::try_clip_grad_value__opts(&parameters, clip_value, ClipGradValueOpts { foreach })
    })
}

pub(super) fn init(functions: &Bound<'_, PyModule>) -> PyResult<()> {
    for function in [
        wrap_pyfunction!(clip_grad_norm_, functions)?,
        wrap_pyfunction!(clip_grad_norm, functions)?,
        wrap_pyfunction!(_get_total_norm, functions)?,
        wrap_pyfunction!(_clip_grads_with_norm_, functions)?,
        wrap_pyfunction!(clip_grad_value_, functions)?,
    ] {
        function.setattr("__module__", "torch2rust.nn.utils.clip_grad")?;
        functions.add_function(function)?;
    }
    Ok(())
}
