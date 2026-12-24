// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/random.py (missing: fork_rng, thread_safe_generator)

//! The default generator of random numbers.

use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::generator::{PyGenerator, default_generator, unpack_seed};
use crate::python_variable::{as_tensor, wrap};
use crate::utils::python_arg_parser::type_name;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

#[pyfunction]
fn manual_seed<'py>(
    py: Python<'py>,
    seed: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyGenerator>> {
    let seed = unpack_seed(&seed.call_method0("__int__")?)?;
    without_gil(py, || torch2rust::try_manual_seed(seed))?;
    default_generator(py).cloned()
}

#[pyfunction]
fn seed(py: Python<'_>) -> PyResult<u64> {
    without_gil(py, torch2rust::try_seed)
}

#[pyfunction]
fn initial_seed(py: Python<'_>) -> PyResult<u64> {
    without_gil(py, || Ok(torch2rust::initial_seed()))
}

#[pyfunction]
fn get_rng_state(py: Python<'_>) -> PyResult<Object<'_>> {
    wrap(py, without_gil(py, torch2rust::try_get_rng_state)?)
}

#[pyfunction]
fn set_rng_state(py: Python<'_>, new_state: &Bound<'_, PyAny>) -> PyResult<()> {
    let state = unpack_state(new_state)?;
    without_gil(py, || torch2rust::try_set_rng_state(state))
}

/// The state of a generator, which is a tensor.
pub fn unpack_state<'a>(state: &'a Bound<'_, PyAny>) -> PyResult<&'a torch2rust::Tensor> {
    as_tensor(state).ok_or_else(|| {
        PyTypeError::new_err(format!("expected a torch.ByteTensor, but got {}", type_name(state)))
    })
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(manual_seed, module)?)?;
    module.add_function(wrap_pyfunction!(seed, module)?)?;
    module.add_function(wrap_pyfunction!(initial_seed, module)?)?;
    module.add_function(wrap_pyfunction!(get_rng_state, module)?)?;
    module.add_function(wrap_pyfunction!(set_rng_state, module)?)
}
