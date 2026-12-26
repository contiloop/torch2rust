// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/cpu/__init__.py (missing: amp and optional CPU feature probes)

//! CPU work completes before returning. Streams preserve context identity.
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
fn is_available() -> bool {
    true
}

#[pyfunction]
fn device_count() -> usize {
    1
}

#[pyfunction]
fn current_device() -> &'static str {
    "cpu"
}

#[pyfunction(signature=(device=None))]
fn synchronize(device: Option<&Bound<'_, PyAny>>) {
    let _ = device;
}

#[pyfunction]
fn set_device(device: &Bound<'_, PyAny>) {
    let _ = device;
}

#[pyfunction]
fn get_capabilities(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let result = PyDict::new(py);
    result.set_item(
        "architecture",
        match std::env::consts::ARCH {
            "aarch64" => "arm64",
            other => other,
        },
    )?;
    if let Ok(cores) = std::thread::available_parallelism() {
        result.set_item("num_logical_cores", cores.get())?;
    }
    #[cfg(target_arch = "aarch64")]
    {
        result.set_item("neon", std::arch::is_aarch64_feature_detected!("neon"))?;
        result.set_item("fp16_arith", std::arch::is_aarch64_feature_detected!("fp16"))?;
        result.set_item("bf16", std::arch::is_aarch64_feature_detected!("bf16"))?;
        result.set_item("dot", std::arch::is_aarch64_feature_detected!("dotprod"))?;
    }
    #[cfg(target_arch = "x86_64")]
    {
        result.set_item("avx2", std::is_x86_feature_detected!("avx2"))?;
        result.set_item("avx512_f", std::is_x86_feature_detected!("avx512f"))?;
    }
    py.import("types")?.getattr("MappingProxyType")?.call1((result,))
}

#[pyclass(module = "torch2rust.cpu")]
struct Stream;
#[pymethods]
impl Stream {
    #[new]
    #[pyo3(signature=(priority=-1), text_signature="(priority=-1)")]
    fn new(priority: i32) -> Self {
        let _ = priority;
        Self
    }
    fn wait_stream(&self, stream: &Bound<'_, PyAny>) {
        let _ = stream;
    }
    fn record_event(&self) {}
    fn wait_event(&self, event: &Bound<'_, PyAny>) {
        let _ = event;
    }
}

#[pyclass(module = "torch2rust.cpu")]
struct Event;
#[pymethods]
impl Event {
    #[new]
    fn new() -> Self {
        Self
    }
    fn query(&self) -> bool {
        true
    }
    #[pyo3(signature=(stream=None))]
    fn record(&self, stream: Option<&Bound<'_, PyAny>>) {
        let _ = stream;
    }
    #[pyo3(signature=(stream=None))]
    fn wait(&self, stream: Option<&Bound<'_, PyAny>>) {
        let _ = stream;
    }
    fn synchronize(&self) {}
}

#[pyfunction(signature=(device=None))]
fn current_stream<'py>(
    py: Python<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = device;
    py.import("torch2rust.cpu")?.getattr("_current_stream")
}

#[pyclass(module = "torch2rust.cpu")]
struct StreamContext {
    stream: Py<PyAny>,
    previous: Vec<Py<PyAny>>,
}
#[pymethods]
impl StreamContext {
    #[new]
    fn new(stream: Py<PyAny>) -> Self {
        Self { stream, previous: Vec::new() }
    }
    fn __enter__(&mut self, py: Python<'_>) -> PyResult<()> {
        if !self.stream.is_none(py) {
            self.previous.push(current_stream(py, None)?.unbind());
            py.import("torch2rust.cpu")?.setattr("_current_stream", self.stream.bind(py))?;
        }
        Ok(())
    }
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _tb: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if let Some(prev) = self.previous.pop() {
            py.import("torch2rust.cpu")?.setattr("_current_stream", prev)?;
        }
        Ok(())
    }
}

pub fn init(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = crate::add_module(parent, "_cpu")?;
    module.add_class::<Stream>()?;
    module.add_class::<Event>()?;
    module.add_class::<StreamContext>()?;
    module.add_function(wrap_pyfunction!(is_available, &module)?)?;
    module.add_function(wrap_pyfunction!(device_count, &module)?)?;
    module.add_function(wrap_pyfunction!(current_device, &module)?)?;
    module.add_function(wrap_pyfunction!(current_stream, &module)?)?;
    module.add_function(wrap_pyfunction!(synchronize, &module)?)?;
    module.add_function(wrap_pyfunction!(set_device, &module)?)?;
    module.add_function(wrap_pyfunction!(get_capabilities, &module)?)?;
    Ok(())
}
