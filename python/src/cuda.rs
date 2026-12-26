// SPDX-License-Identifier: BSD-3-Clause

//! `torch.cuda`: the experiment with GPUs of NVIDIA, which is switched off until a program switches it
//! on. Without the feature `cuda`, the functions say what is missing.

use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::generator::unpack_seed;
use crate::python_variable::wrap;
use crate::random::unpack_state;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use torch2rust::cuda;
use torch2rust_c10::Result;

/// Runs a function that cannot fail.
fn run<T: Send>(py: Python<'_>, function: impl FnOnce() -> T + Send) -> PyResult<T> {
    without_gil(py, || -> Result<T> { Ok(function()) })
}

/// `_get_device_index`: the number of a device, which is a number, a text or a device.
fn index(device: &Bound<'_, PyAny>) -> PyResult<i64> {
    if let Ok(index) = device.extract::<i64>() {
        return Ok(index);
    }
    let device = crate::device::unpack_device(device)?;
    if !device.is_cuda() {
        let message = format!("Expected a cuda device, but got: {device}");
        return Err(PyValueError::new_err(message));
    }
    Ok(i64::from(device.index()))
}

/// Restore the calling thread's device on both normal and exceptional exits.
struct Restore(Option<usize>);

impl Drop for Restore {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            let _ = cuda::try_set_device(previous);
        }
    }
}

fn select(device: Option<&Bound<'_, PyAny>>) -> PyResult<Restore> {
    let Some(device) = device.filter(|d| !d.is_none()) else { return Ok(Restore(None)) };
    let Ok(next) = usize::try_from(index(device)?) else { return Ok(Restore(None)) };
    if next == 0 && !run(device.py(), cuda::is_available)? {
        return Ok(Restore(None));
    }
    without_gil(device.py(), || {
        let previous = cuda::try_current_device()?;
        cuda::try_set_device(next)?;
        Ok(Restore(Some(previous)))
    })
}

#[pyclass(name = "device", module = "torch2rust.cuda", subclass)]
struct DeviceContext {
    #[pyo3(get)]
    idx: i64,
    previous: Vec<usize>,
}

#[pymethods]
impl DeviceContext {
    #[new]
    fn new(device: &Bound<'_, PyAny>) -> PyResult<Self> {
        let idx = if device.is_none() { -1 } else { index(device)? };
        Ok(Self { idx, previous: Vec::new() })
    }

    fn __enter__(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Ok(next) = usize::try_from(self.idx) {
            let previous = without_gil(py, || {
                let previous = cuda::try_current_device()?;
                cuda::try_set_device(next)?;
                Ok(previous)
            })?;
            self.previous.push(previous);
        }
        Ok(())
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<bool> {
        if let Some(previous) = self.previous.pop() {
            without_gil(py, || cuda::try_set_device(previous))?;
        }
        Ok(false)
    }
}

#[pyclass(name = "device_of", module = "torch2rust.cuda", extends = DeviceContext)]
struct DeviceOf;

#[pymethods]
impl DeviceOf {
    #[new]
    fn new(obj: &Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let idx = if obj.getattr("is_cuda")?.is_truthy()? {
            obj.call_method0("get_device")?.extract()?
        } else {
            -1
        };
        Ok(PyClassInitializer::from(DeviceContext { idx, previous: Vec::new() }).add_subclass(Self))
    }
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
#[pyo3(name = "init")]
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
    match usize::try_from(index(device)?) {
        Ok(index) => without_gil(py, || cuda::try_set_device(index)),
        // As in the original, a negative number changes nothing.
        Err(_) => Ok(()),
    }
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn get_device_name(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    let _restore = select(device)?;
    without_gil(py, cuda::try_get_device_name)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn synchronize(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let _restore = select(device)?;
    without_gil(py, cuda::try_synchronize)
}

#[pyfunction]
fn empty_cache(py: Python<'_>) -> PyResult<()> {
    run(py, cuda::empty_cache)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn memory_allocated(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    let _restore = select(device)?;
    run(py, cuda::memory_allocated)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn max_memory_allocated(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    let _restore = select(device)?;
    run(py, cuda::max_memory_allocated)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn reset_accumulated_memory_stats(
    py: Python<'_>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let _restore = select(device)?;
    run(py, cuda::reset_accumulated_memory_stats)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn reset_peak_memory_stats(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let _restore = select(device)?;
    run(py, cuda::reset_peak_memory_stats)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn memory_reserved(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    let _restore = select(device)?;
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
#[pyo3(signature = (device=None), text_signature = "(device='cuda')")]
fn get_rng_state<'py>(
    py: Python<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Object<'py>> {
    let _restore = select(device)?;
    wrap(py, without_gil(py, cuda::try_get_rng_state)?)
}

#[pyfunction]
#[pyo3(signature = (new_state, device=None), text_signature = "(new_state, device='cuda')")]
fn set_rng_state(
    py: Python<'_>,
    new_state: &Bound<'_, PyAny>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let _restore = select(device)?;
    let state = unpack_state(new_state)?;
    without_gil(py, || cuda::try_set_rng_state(state))
}

#[pyfunction]
fn get_rng_state_all(py: Python<'_>) -> PyResult<Vec<Object<'_>>> {
    without_gil(py, cuda::try_get_rng_state_all)?.into_iter().map(|x| wrap(py, x)).collect()
}

#[pyfunction]
fn set_rng_state_all(py: Python<'_>, new_states: &Bound<'_, PyAny>) -> PyResult<()> {
    let states = new_states
        .try_iter()?
        .map(|state| Ok(unpack_state(&state?)?.shallow_clone()))
        .collect::<PyResult<Vec<_>>>()?;
    without_gil(py, || cuda::try_set_rng_state_all(&states))
}

pub fn init(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = crate::add_module(parent, "_cuda")?;
    module.add_function(wrap_pyfunction!(get_device_properties, &module)?)?;
    module.add_function(wrap_pyfunction!(get_device_capability, &module)?)?;
    module.add_function(wrap_pyfunction!(is_bf16_supported, &module)?)?;
    module.add_function(wrap_pyfunction!(is_tf32_supported, &module)?)?;
    module.add_function(wrap_pyfunction!(mem_get_info, &module)?)?;
    module.add_function(wrap_pyfunction!(memory_stats, &module)?)?;
    module.add_function(wrap_pyfunction!(memory_stats_as_nested_dict, &module)?)?;
    module.add_function(wrap_pyfunction!(get_allocator_backend, &module)?)?;
    module.add_function(wrap_pyfunction!(memory_summary, &module)?)?;
    module.add_function(wrap_pyfunction!(set_per_process_memory_fraction, &module)?)?;
    module.add_function(wrap_pyfunction!(get_per_process_memory_fraction, &module)?)?;
    module.add_function(wrap_pyfunction!(current_stream, &module)?)?;
    module.add_function(wrap_pyfunction!(default_stream, &module)?)?;
    module.add_function(wrap_pyfunction!(stream, &module)?)?;
    module.add_function(wrap_pyfunction!(set_stream, &module)?)?;
    module.add_class::<Stream>()?;
    module.add_class::<StreamContext>()?;
    module.add_class::<Event>()?;
    module.add_class::<DeviceContext>()?;
    module.add_class::<DeviceOf>()?;
    module.add_function(wrap_pyfunction!(get_rng_state_all, &module)?)?;
    module.add_function(wrap_pyfunction!(set_rng_state_all, &module)?)?;
    module.add_function(wrap_pyfunction!(enable_experimental, &module)?)?;
    module.add_function(wrap_pyfunction!(is_available, &module)?)?;
    module.add_function(wrap_pyfunction!(device_count, &module)?)?;
    module.add_function(wrap_pyfunction!(init_, &module)?)?;
    module.add_function(wrap_pyfunction!(is_initialized, &module)?)?;
    module.add_function(wrap_pyfunction!(current_device, &module)?)?;
    module.add_function(wrap_pyfunction!(set_device, &module)?)?;
    module.add_function(wrap_pyfunction!(get_device_name, &module)?)?;
    module.add_function(wrap_pyfunction!(synchronize, &module)?)?;
    module.add_function(wrap_pyfunction!(empty_cache, &module)?)?;
    module.add_function(wrap_pyfunction!(memory_allocated, &module)?)?;
    module.add_function(wrap_pyfunction!(max_memory_allocated, &module)?)?;
    module.add_function(wrap_pyfunction!(reset_peak_memory_stats, &module)?)?;
    module.add_function(wrap_pyfunction!(reset_accumulated_memory_stats, &module)?)?;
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

#[pyfunction]
#[pyo3(signature = (device=None))]
fn get_device_properties<'py>(
    py: Python<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Object<'py>> {
    let _restore = select(device)?;
    let props = without_gil(py, cuda::try_get_device_properties)?;
    let result = py.import("types")?.getattr("SimpleNamespace")?.call0()?;
    result.setattr("name", props.name)?;
    result.setattr("major", props.major)?;
    result.setattr("minor", props.minor)?;
    result.setattr("total_memory", props.total_memory)?;
    result.setattr("multi_processor_count", props.multi_processor_count)?;
    Ok(result)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn get_device_capability(
    py: Python<'_>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<(i32, i32)> {
    let _restore = select(device)?;
    without_gil(py, cuda::try_get_device_capability)
}

#[pyfunction]
#[pyo3(signature = (including_emulation=true))]
fn is_bf16_supported(py: Python<'_>, including_emulation: bool) -> PyResult<bool> {
    run(py, || cuda::is_bf16_supported(including_emulation))
}

#[pyfunction]
fn is_tf32_supported(py: Python<'_>) -> PyResult<bool> {
    run(py, cuda::is_tf32_supported)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn mem_get_info(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<(usize, usize)> {
    let _restore = select(device)?;
    without_gil(py, cuda::try_mem_get_info)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn memory_stats(
    py: Python<'_>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<std::collections::BTreeMap<&'static str, usize>> {
    let _restore = select(device)?;
    run(py, cuda::memory_stats)
}

#[pyfunction]
#[pyo3(signature = (device=None, abbreviated=false))]
fn memory_summary(
    py: Python<'_>,
    device: Option<&Bound<'_, PyAny>>,
    abbreviated: bool,
) -> PyResult<String> {
    let _restore = select(device)?;
    let _ = abbreviated;
    run(py, cuda::memory_summary)
}

#[pyfunction]
#[pyo3(signature = (fraction, device=None))]
fn set_per_process_memory_fraction(
    py: Python<'_>,
    fraction: &Bound<'_, PyAny>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let fraction = fraction.cast::<pyo3::types::PyFloat>()?.extract::<f64>()?;
    let _restore = select(device)?;
    without_gil(py, || cuda::try_set_per_process_memory_fraction(fraction))
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn get_per_process_memory_fraction(
    py: Python<'_>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let _restore = select(device)?;
    run(py, cuda::get_per_process_memory_fraction)
}

/// A logical stream. All streams on one device share its ordered queue.
#[pyclass(name = "Stream", module = "torch2rust.cuda.streams", frozen, eq, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Stream(cuda::Stream);

#[pymethods]
impl Stream {
    #[new]
    #[pyo3(signature = (device=None, priority=0))]
    fn new(py: Python<'_>, device: Option<&Bound<'_, PyAny>>, priority: i32) -> PyResult<Self> {
        if priority != 0 {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "cuda Stream priorities require separate queues",
            ));
        }
        let _restore = select(device)?;
        without_gil(py, cuda::Stream::try_new).map(Self)
    }

    #[getter]
    fn device<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, crate::device::PyDevice>> {
        crate::device::wrap_device(py, self.0.device())
    }

    #[getter]
    fn stream_id(&self) -> u64 {
        self.0.id()
    }

    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        without_gil(py, || self.0.try_synchronize())
    }

    /// CubeCL cannot poll this queue. Wait for a completion guarantee.
    fn query(&self, py: Python<'_>) -> PyResult<bool> {
        without_gil(py, || self.0.try_query())
    }

    fn wait_stream(&self, py: Python<'_>, stream: &Stream) -> PyResult<()> {
        without_gil(py, || self.0.try_wait_stream(stream.0))
    }

    fn wait_event(&self, event: &Event) {
        self.0.wait_event(&event.marker);
    }

    #[pyo3(signature = (event=None))]
    fn record_event<'py>(
        &self,
        py: Python<'py>,
        event: Option<Bound<'py, Event>>,
    ) -> PyResult<Bound<'py, Event>> {
        let event = match event {
            Some(event) => event,
            None => Bound::new(py, Event::new(false, false, false, false)?)?,
        };
        event.try_borrow_mut()?.record(py, Some(self))?;
        Ok(event)
    }
}

#[pyclass(name = "Event", module = "torch2rust.cuda.streams")]
struct Event {
    marker: cuda::Event,
}

#[pymethods]
impl Event {
    #[new]
    #[pyo3(signature = (enable_timing=false, blocking=false, interprocess=false, external=false))]
    fn new(
        enable_timing: bool,
        blocking: bool,
        interprocess: bool,
        external: bool,
    ) -> PyResult<Self> {
        let _ = blocking;
        if interprocess || external {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "cuda Event does not support IPC or graph capture",
            ));
        }
        Ok(Self { marker: cuda::Event::new(enable_timing) })
    }

    #[pyo3(signature = (stream=None))]
    fn record(&mut self, py: Python<'_>, stream: Option<&Stream>) -> PyResult<()> {
        let stream = stream.copied();
        without_gil(py, || {
            let stream = match stream {
                Some(s) => s.0,
                None => cuda::try_current_stream()?,
            };
            stream.try_record_event(&mut self.marker)
        })
    }

    #[pyo3(signature = (stream=None))]
    fn wait(&self, stream: Option<&Stream>) {
        let _ = stream;
        self.marker.wait();
    }
    fn synchronize(&self) {
        self.marker.synchronize();
    }
    // An unrecorded CUDA event has no pending work. Recording is synchronous.
    fn query(&self) -> bool {
        true
    }
    fn elapsed_time(&self, py: Python<'_>, end_event: &Self) -> PyResult<f64> {
        without_gil(py, || self.marker.try_elapsed_time(&end_event.marker))
    }
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn current_stream(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<Stream> {
    let _restore = select(device)?;
    without_gil(py, cuda::try_current_stream).map(Stream)
}

#[pyfunction]
#[pyo3(signature = (device=None))]
fn default_stream(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<Stream> {
    let _restore = select(device)?;
    without_gil(py, cuda::try_default_stream).map(Stream)
}

#[pyfunction]
fn set_stream(py: Python<'_>, stream: Option<&Stream>) -> PyResult<()> {
    if let Some(stream) = stream {
        without_gil(py, || cuda::try_set_stream(stream.0))?;
    }
    Ok(())
}

#[pyclass(name = "StreamContext", module = "torch2rust.cuda")]
struct StreamContext {
    target: Option<Stream>,
    saved: Vec<(cuda::Stream, cuda::Stream)>,
}

#[pymethods]
impl StreamContext {
    #[new]
    fn new(stream: Option<&Stream>) -> Self {
        Self { target: stream.copied(), saved: Vec::new() }
    }

    fn __enter__(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(stream) = self.target {
            let pair = without_gil(py, || {
                let original = cuda::try_current_stream()?;
                cuda::try_set_device(stream.0.device().index() as usize)?;
                let previous = cuda::try_current_stream()?;
                cuda::try_set_stream(stream.0)?;
                Ok((original, previous))
            })?;
            self.saved.push(pair);
        }
        Ok(())
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        if let Some((original, previous)) = self.saved.pop() {
            without_gil(py, || {
                cuda::try_set_stream(previous)?;
                cuda::try_set_stream(original)
            })?;
        }
        Ok(())
    }
}

#[pyfunction]
fn stream(stream: Option<&Stream>) -> StreamContext {
    StreamContext::new(stream)
}

#[pyfunction(signature=(device=None))]
fn memory_stats_as_nested_dict<'py>(
    py: Python<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let result = pyo3::types::PyDict::new(py);
    for (path, value) in memory_stats(py, device)? {
        let mut keys = path.split('.');
        let mut parent = result.clone();
        while let Some(key) = keys.next() {
            if keys.clone().next().is_none() {
                parent.set_item(key, value)?;
                break;
            }
            let child = parent.call_method1("setdefault", (key, pyo3::types::PyDict::new(py)))?;
            parent = child.cast_into()?;
        }
    }
    Ok(result)
}

#[pyfunction]
fn get_allocator_backend() -> &'static str {
    "cubecl"
}
