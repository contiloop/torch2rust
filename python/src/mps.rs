// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/mps/__init__.py (missing: compile_shader, set_per_process_memory_fraction, events, the profiler, load_metallib)

//! `torch.mps`: the GPU of a Mac.

use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::generator::unpack_seed;
use crate::python_variable::wrap;
use crate::random::unpack_state;
use pyo3::prelude::*;
use torch2rust::mps;

#[pyfunction]
fn is_available() -> bool {
    mps::is_available()
}

#[pyfunction]
fn device_count() -> usize {
    mps::device_count()
}

#[pyfunction]
fn synchronize(py: Python<'_>) -> PyResult<()> {
    without_gil(py, mps::try_synchronize)
}

#[pyfunction]
fn empty_cache(py: Python<'_>) -> PyResult<()> {
    without_gil(py, || {
        mps::empty_cache();
        Ok(())
    })
}

#[pyfunction]
fn manual_seed(py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<()> {
    let seed = unpack_seed(&seed.call_method0("__int__")?)?;
    without_gil(py, || mps::try_manual_seed(seed))
}

#[pyfunction]
fn seed(py: Python<'_>) -> PyResult<()> {
    without_gil(py, || mps::try_seed().map(drop))
}

/// As in the original, the argument `device` of the next two functions says nothing: there is one GPU.
#[pyfunction]
#[pyo3(signature = (device=None), text_signature = "(device='mps')")]
fn get_rng_state<'py>(
    py: Python<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Object<'py>> {
    let _ = device;
    wrap(py, without_gil(py, mps::try_get_rng_state)?)
}

#[pyfunction]
#[pyo3(signature = (new_state, device=None), text_signature = "(new_state, device='mps')")]
fn set_rng_state(
    py: Python<'_>,
    new_state: &Bound<'_, PyAny>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let _ = device;
    let state = unpack_state(new_state)?;
    without_gil(py, || mps::try_set_rng_state(state))
}

#[pyfunction]
fn current_allocated_memory(py: Python<'_>) -> PyResult<usize> {
    without_gil(py, || Ok(mps::current_allocated_memory()))
}

#[pyfunction]
fn driver_allocated_memory(py: Python<'_>) -> PyResult<usize> {
    without_gil(py, || Ok(mps::driver_allocated_memory()))
}

#[pyfunction]
fn recommended_max_memory(py: Python<'_>) -> PyResult<usize> {
    without_gil(py, mps::try_recommended_max_memory)
}

pub fn init(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = crate::add_module(parent, "_mps")?;
    module.add_function(wrap_pyfunction!(is_available, &module)?)?;
    module.add_function(wrap_pyfunction!(device_count, &module)?)?;
    module.add_function(wrap_pyfunction!(synchronize, &module)?)?;
    module.add_function(wrap_pyfunction!(empty_cache, &module)?)?;
    module.add_function(wrap_pyfunction!(manual_seed, &module)?)?;
    module.add_function(wrap_pyfunction!(seed, &module)?)?;
    module.add_function(wrap_pyfunction!(get_rng_state, &module)?)?;
    module.add_function(wrap_pyfunction!(set_rng_state, &module)?)?;
    module.add_function(wrap_pyfunction!(current_allocated_memory, &module)?)?;
    module.add_function(wrap_pyfunction!(driver_allocated_memory, &module)?)?;
    module.add_function(wrap_pyfunction!(recommended_max_memory, &module)?)?;
    Ok(())
}
