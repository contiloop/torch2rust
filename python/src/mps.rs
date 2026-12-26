// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/mps/__init__.py (missing: compile_shader, the profiler, load_metallib)

//! `torch.mps`: the GPU of a Mac.

use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::generator::unpack_seed;
use crate::python_variable::wrap;
use crate::random::unpack_state;
use pyo3::prelude::*;
use pyo3::types::PyFloat;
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
    module.add_function(wrap_pyfunction!(get_name, &module)?)?;
    module.add_function(wrap_pyfunction!(get_core_count, &module)?)?;
    module.add_function(wrap_pyfunction!(is_macos_or_newer, &module)?)?;
    module.add_function(wrap_pyfunction!(is_macos13_or_newer, &module)?)?;
    module.add_class::<Event>()?;
    module.add_function(wrap_pyfunction!(set_per_process_memory_fraction, &module)?)?;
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

#[pyfunction]
fn set_per_process_memory_fraction(py: Python<'_>, fraction: &Bound<'_, PyAny>) -> PyResult<()> {
    let fraction = fraction.cast::<PyFloat>()?.extract::<f64>()?;
    without_gil(py, || mps::try_set_per_process_memory_fraction(fraction))
}

/// A completion marker. Timing includes host time between synchronous recordings.
#[pyclass(name = "Event", module = "torch2rust.mps.event")]
struct Event(mps::Event);

#[pymethods]
impl Event {
    #[new]
    #[pyo3(signature = (enable_timing=false))]
    fn new(enable_timing: bool) -> Self {
        Self(mps::Event::new(enable_timing))
    }

    fn record(&mut self, py: Python<'_>) -> PyResult<()> {
        without_gil(py, || self.0.try_record(mps::MPS))
    }

    fn query(&self) -> bool {
        self.0.query()
    }
    fn synchronize(&self) {
        self.0.synchronize()
    }
    fn wait(&self) {
        self.0.wait()
    }

    fn elapsed_time(&self, py: Python<'_>, end_event: &Self) -> PyResult<f64> {
        without_gil(py, || self.0.try_elapsed_time(&end_event.0))
    }
}

#[pyfunction]
fn get_name(py: Python<'_>) -> PyResult<String> {
    without_gil(py, mps::try_get_name)
}
#[pyfunction]
fn get_core_count(py: Python<'_>) -> PyResult<usize> {
    without_gil(py, mps::try_get_core_count)
}
#[pyfunction]
fn is_macos_or_newer(major: isize, minor: isize) -> bool {
    mps::is_macos_or_newer(major, minor)
}
#[pyfunction(signature=(minor=0))]
fn is_macos13_or_newer(minor: isize) -> bool {
    mps::is_macos_or_newer(13, minor)
}
