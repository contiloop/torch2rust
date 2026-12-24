// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/cuda/__init__.py (missing: streams, events, properties, amp, storages, nvml, compile information)
//   partial torch/cuda/random.py (missing: states of all devices)

//! `torch.cuda`: the experiment with GPUs of NVIDIA, which is switched off until a program switches it
//! on. Without the feature `cuda`, the functions say what is missing.

use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::generator::unpack_seed;
use crate::python_variable::wrap;
use crate::random::unpack_state;
use pyo3::prelude::*;
use torch2rust::cuda;
use torch2rust_c10::Result;

/// Runs a function that cannot fail.
fn run<T: Send>(py: Python<'_>, function: impl FnOnce() -> T + Send) -> PyResult<T> {
    without_gil(py, || -> Result<T> { Ok(function()) })
}

/// The device of an argument that may be missing: a number, or a device with one.
fn index(device: Option<&Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    let Some(device) = device else { return Ok(None) };
    let device = match device.extract::<i64>() {
        Ok(index) => index,
        Err(_) => i64::from(crate::device::unpack_device(device)?.index()),
    };
    Ok(usize::try_from(device).ok())
}

#[pyfunction]
fn enable_experimental(py: Python<'_>) -> PyResult<()> {
    without_gil(py, cuda::try_enable_experimental)
}

#[pyfunction]
fn is_available(py: Python<'_>) -> PyResult<bool> {
    run(py, cuda::is_available)
}

#[pyfunction]
fn device_count(py: Python<'_>) -> PyResult<usize> {
    run(py, cuda::device_count)
}

#[pyfunction]
fn init_(py: Python<'_>) -> PyResult<()> {
    without_gil(py, cuda::try_init)
}

#[pyfunction]
fn is_initialized(py: Python<'_>) -> PyResult<bool> {
    run(py, cuda::is_initialized)
}

#[pyfunction]
fn current_device(py: Python<'_>) -> PyResult<usize> {
    without_gil(py, cuda::try_current_device)
}

#[pyfunction]
fn set_device(py: Python<'_>, device: &Bound<'_, PyAny>) -> PyResult<()> {
    let Some(index) = index(Some(device))? else { return Ok(()) };
    without_gil(py, || cuda::try_set_device(index))
}

#[pyfunction]
#[pyo3(signature = (_device=None))]
fn get_device_name(py: Python<'_>, _device: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    without_gil(py, cuda::try_get_device_name)
}

#[pyfunction]
#[pyo3(signature = (_device=None))]
fn synchronize(py: Python<'_>, _device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    without_gil(py, cuda::try_synchronize)
}

#[pyfunction]
fn empty_cache(py: Python<'_>) -> PyResult<()> {
    run(py, cuda::empty_cache)
}

#[pyfunction]
#[pyo3(signature = (_device=None))]
fn memory_allocated(py: Python<'_>, _device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    run(py, cuda::memory_allocated)
}

#[pyfunction]
#[pyo3(signature = (_device=None))]
fn max_memory_allocated(py: Python<'_>, _device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    run(py, cuda::max_memory_allocated)
}

#[pyfunction]
#[pyo3(signature = (_device=None))]
fn reset_peak_memory_stats(py: Python<'_>, _device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    run(py, cuda::reset_peak_memory_stats)
}

#[pyfunction]
#[pyo3(signature = (_device=None))]
fn memory_reserved(py: Python<'_>, _device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    run(py, cuda::memory_reserved)
}

#[pyfunction]
fn manual_seed(py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<()> {
    let seed = unpack_seed(&seed.call_method0("__int__")?)?;
    run(py, || cuda::manual_seed(seed))
}

#[pyfunction]
fn manual_seed_all(py: Python<'_>, seed: &Bound<'_, PyAny>) -> PyResult<()> {
    let seed = unpack_seed(&seed.call_method0("__int__")?)?;
    run(py, || cuda::manual_seed_all(seed))
}

#[pyfunction]
fn seed(py: Python<'_>) -> PyResult<()> {
    run(py, cuda::seed)
}

#[pyfunction]
fn seed_all(py: Python<'_>) -> PyResult<()> {
    run(py, cuda::seed_all)
}

#[pyfunction]
fn initial_seed(py: Python<'_>) -> PyResult<u64> {
    without_gil(py, cuda::try_initial_seed)
}

#[pyfunction]
#[pyo3(signature = (_device=None))]
fn get_rng_state<'py>(
    py: Python<'py>,
    _device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Object<'py>> {
    wrap(py, without_gil(py, cuda::try_get_rng_state)?)
}

#[pyfunction]
#[pyo3(signature = (new_state, _device=None))]
fn set_rng_state(
    py: Python<'_>,
    new_state: &Bound<'_, PyAny>,
    _device: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let state = unpack_state(new_state)?;
    without_gil(py, || cuda::try_set_rng_state(state))
}

pub fn init(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = crate::add_module(parent, "_cuda")?;
    module.add_function(wrap_pyfunction!(enable_experimental, &module)?)?;
    module.add_function(wrap_pyfunction!(is_available, &module)?)?;
    module.add_function(wrap_pyfunction!(device_count, &module)?)?;
    module.add("init", wrap_pyfunction!(init_, &module)?)?;
    module.add_function(wrap_pyfunction!(is_initialized, &module)?)?;
    module.add_function(wrap_pyfunction!(current_device, &module)?)?;
    module.add_function(wrap_pyfunction!(set_device, &module)?)?;
    module.add_function(wrap_pyfunction!(get_device_name, &module)?)?;
    module.add_function(wrap_pyfunction!(synchronize, &module)?)?;
    module.add_function(wrap_pyfunction!(empty_cache, &module)?)?;
    module.add_function(wrap_pyfunction!(memory_allocated, &module)?)?;
    module.add_function(wrap_pyfunction!(max_memory_allocated, &module)?)?;
    module.add_function(wrap_pyfunction!(reset_peak_memory_stats, &module)?)?;
    module.add_function(wrap_pyfunction!(memory_reserved, &module)?)?;
    module.add_function(wrap_pyfunction!(manual_seed, &module)?)?;
    module.add_function(wrap_pyfunction!(manual_seed_all, &module)?)?;
    module.add_function(wrap_pyfunction!(seed, &module)?)?;
    module.add_function(wrap_pyfunction!(seed_all, &module)?)?;
    module.add_function(wrap_pyfunction!(initial_seed, &module)?)?;
    module.add_function(wrap_pyfunction!(get_rng_state, &module)?)?;
    module.add_function(wrap_pyfunction!(set_rng_state, &module)?)?;
    Ok(())
}
