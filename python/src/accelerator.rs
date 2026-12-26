// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/accelerator/__init__.py (missing: graphs)
//   partial torch/accelerator/memory.py (missing: host allocator and driver telemetry)

//! Device-independent operations use the active backend and its allocator.
use crate::device::{PyDevice, unpack_device, wrap_device};
use crate::exceptions::without_gil;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySet};
use torch2rust::{DeviceType, ScalarType, cuda, mps};

#[pyfunction]
fn device_count(py: Python<'_>) -> PyResult<usize> {
    without_gil(py, || {
        Ok(if cfg!(target_os = "macos") { mps::device_count() } else { cuda::device_count() })
    })
}
#[pyfunction]
fn is_available(py: Python<'_>) -> PyResult<bool> {
    Ok(device_count(py)? > 0)
}

#[pyfunction(signature=(check_available=false))]
fn current_accelerator(
    py: Python<'_>,
    check_available: bool,
) -> PyResult<Option<Bound<'_, PyDevice>>> {
    if (check_available || !cfg!(target_os = "macos")) && !is_available(py)? {
        return Ok(None);
    }
    let kind = if cfg!(target_os = "macos") { DeviceType::MPS } else { DeviceType::CUDA };
    wrap_device(py, kind.into()).map(Some)
}

#[pyfunction]
fn current_device_index(py: Python<'_>) -> PyResult<usize> {
    if !is_available(py)? {
        return Err(PyRuntimeError::new_err("No accelerator is available"));
    }
    if cfg!(target_os = "macos") { Ok(0) } else { without_gil(py, cuda::try_current_device) }
}

fn checked(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    let current = current_device_index(py)?;
    let Some(device) = device.filter(|d| !d.is_none()) else { return Ok(current) };
    let idx = if let Ok(i) = device.extract::<i64>() {
        i
    } else {
        let d = unpack_device(device)?;
        if !(if cfg!(target_os = "macos") { d.is_mps() } else { d.is_cuda() }) {
            return Err(PyValueError::new_err("Expected a device of the current accelerator type"));
        }
        i64::from(d.index())
    };
    if idx < 0 {
        return Ok(current);
    }
    if idx as usize >= device_count(py)? {
        return Err(PyRuntimeError::new_err("Invalid accelerator device index"));
    }
    Ok(idx as usize)
}

#[pyfunction(signature=(device, /))]
fn set_device_index(py: Python<'_>, device: &Bound<'_, PyAny>) -> PyResult<()> {
    let idx = checked(py, Some(device))?;
    if !cfg!(target_os = "macos") {
        without_gil(py, || cuda::try_set_device(idx))?;
    }
    Ok(())
}

#[pyclass(name = "device_index", module = "torch2rust.accelerator")]
struct DeviceIndex {
    device: Option<Py<PyAny>>,
    previous: Vec<usize>,
}
#[pymethods]
impl DeviceIndex {
    #[new]
    #[pyo3(signature=(device, /))]
    fn new(device: Option<Py<PyAny>>) -> Self {
        Self { device, previous: Vec::new() }
    }
    fn __enter__(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(d) = &self.device {
            let old = current_device_index(py)?;
            set_device_index(py, d.bind(py))?;
            self.previous.push(old);
        }
        Ok(())
    }
    #[pyo3(signature = (*exc_info))]
    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_info: &Bound<'_, pyo3::types::PyTuple>,
    ) -> PyResult<()> {
        let _ = exc_info;
        if let Some(old) = self.previous.pop()
            && !cfg!(target_os = "macos")
        {
            without_gil(py, || cuda::try_set_device(old))?;
        }
        Ok(())
    }
}

#[pyfunction(signature=(device=None, /))]
fn get_device_capability<'py>(
    py: Python<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    checked(py, device)?;
    let types = PySet::empty(py)?;
    for &t in ScalarType::ALL {
        if t.check_storage_supported().is_ok()
            && !(cfg!(target_os = "macos") && t.to_real_value_type() == ScalarType::Double)
        {
            types.add(crate::dtype::wrap_dtype(py, t)?)?;
        }
    }
    let result = PyDict::new(py);
    result.set_item("supported_dtypes", types)?;
    Ok(result)
}

#[pyfunction(signature=(device=None, /))]
fn synchronize(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let index = checked(py, device)?;
    if cfg!(target_os = "macos") {
        without_gil(py, mps::try_synchronize)
    } else {
        py.import("torch2rust.cuda")?.call_method1("synchronize", (index,))?;
        Ok(())
    }
}

#[pyclass(name = "Stream", module = "torch2rust", frozen)]
struct MpsStream;
#[pymethods]
impl MpsStream {
    #[getter]
    fn device<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDevice>> {
        wrap_device(py, mps::MPS)
    }
    #[getter]
    fn stream_id(&self) -> usize {
        0
    }
    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        without_gil(py, mps::try_synchronize)
    }
    fn query(&self, py: Python<'_>) -> PyResult<bool> {
        self.synchronize(py)?;
        Ok(true)
    }
}
#[pyfunction(signature=(device=None, /))]
fn current_stream<'py>(
    py: Python<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let index = checked(py, device)?;
    if cfg!(target_os = "macos") {
        Ok(Bound::new(py, MpsStream)?.into_any())
    } else {
        py.import("torch2rust.cuda")?.call_method1("current_stream", (index,))
    }
}
#[pyfunction]
fn set_stream(py: Python<'_>, stream: &Bound<'_, PyAny>) -> PyResult<()> {
    if cfg!(target_os = "macos") {
        stream.cast::<MpsStream>()?;
    } else {
        py.import("torch2rust.cuda")?.call_method1("set_stream", (stream,))?;
    }
    Ok(())
}

#[pyfunction]
fn empty_cache(py: Python<'_>) -> PyResult<()> {
    without_gil(py, || {
        if cfg!(target_os = "macos") {
            mps::empty_cache()
        } else {
            cuda::empty_cache()
        }
        Ok(())
    })
}

#[pyfunction(signature=(device_index=None, /))]
fn memory_stats<'py>(
    py: Python<'py>,
    device_index: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let idx = checked(py, device_index)?;
    if !cfg!(target_os = "macos") {
        return py.import("torch2rust.cuda")?.call_method1("memory_stats", (idx,));
    }
    let stats = without_gil(py, || Ok(mps::allocator_stats()))?;
    let dict = PyDict::new(py);
    for (key, value) in stats {
        dict.set_item(key, value)?;
    }
    Ok(dict.into_any())
}

macro_rules! counter {
    ($name:ident,$key:literal) => {
        #[pyfunction(signature=(device_index=None, /))]
        fn $name(py: Python<'_>, device_index: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
            let stats = memory_stats(py, device_index)?;
            if !stats.contains($key)? {
                return Err(PyNotImplementedError::new_err(concat!(
                    "allocator does not report ",
                    $key
                )));
            }
            stats.get_item($key)?.extract()
        }
    };
}
counter!(memory_allocated, "allocated_bytes.all.current");
counter!(max_memory_allocated, "allocated_bytes.all.peak");
counter!(memory_reserved, "reserved_bytes.all.current");
counter!(max_memory_reserved, "reserved_bytes.all.peak");

#[pyfunction(signature=(device_index=None, /))]
fn reset_accumulated_memory_stats(
    py: Python<'_>,
    device_index: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let idx = checked(py, device_index)?;
    if cfg!(target_os = "macos") {
        without_gil(py, || {
            mps::reset_accumulated_memory_stats();
            Ok(())
        })
    } else {
        py.import("torch2rust.cuda")?.call_method1("reset_accumulated_memory_stats", (idx,))?;
        Ok(())
    }
}

#[pyfunction(signature=(device_index=None, /))]
fn reset_peak_memory_stats(
    py: Python<'_>,
    device_index: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let idx = checked(py, device_index)?;
    if cfg!(target_os = "macos") {
        without_gil(py, || {
            mps::reset_peak_memory_stats();
            Ok(())
        })
    } else {
        py.import("torch2rust.cuda")?.call_method1("reset_peak_memory_stats", (idx,))?;
        Ok(())
    }
}

#[pyfunction(signature=(device_index=None, /))]
fn get_memory_info<'py>(
    py: Python<'py>,
    device_index: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let idx = checked(py, device_index)?;
    if cfg!(target_os = "macos") {
        return Err(PyNotImplementedError::new_err("MPS does not report free device memory"));
    }
    py.import("torch2rust.cuda")?.call_method1("mem_get_info", (idx,))
}

pub fn init(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = crate::add_module(parent, "_accelerator")?;
    module.add_class::<DeviceIndex>()?;
    macro_rules! register {($($name:ident),*)=>{$(module.add_function(wrap_pyfunction!($name,&module)?)?;)*}}
    register!(
        is_available,
        device_count,
        current_accelerator,
        current_device_index,
        set_device_index,
        current_stream,
        set_stream,
        get_device_capability,
        synchronize,
        empty_cache,
        memory_stats,
        memory_allocated,
        max_memory_allocated,
        memory_reserved,
        max_memory_reserved,
        reset_peak_memory_stats,
        reset_accumulated_memory_stats,
        get_memory_info
    );
    Ok(())
}
