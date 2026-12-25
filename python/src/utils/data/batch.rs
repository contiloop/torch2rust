// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/utils/data/_utils/pin_memory.py

//! Batches on their way from a worker to the loader.
//!
//! `pickle` writes everything but the elements of large tensors, which are in shared memory (see
//! [`shared_memory`](super::shared_memory)). So such a tensor is copied at most once, in the worker, and
//! the loader only maps its memory.

use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::python_variable::{as_tensor, parameter_class, tensor_class, wrap, wrap_with_class};
use crate::utils::data::shared_memory::{segment_of, tensor_in};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString, PyType};
use pyo3::{IntoPyObjectExt, intern};
use std::cell::RefCell;
use std::os::fd::OwnedFd;
use std::sync::{Mutex, PoisonError};
use torch2rust::ScalarType;

/// Takes the place of `Tensor.__reduce_ex__` for a batch.
#[pyclass(frozen)]
struct Reducer(Mutex<Vec<OwnedFd>>);

#[pymethods]
impl Reducer {
    fn __call__<'py>(&self, object: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        let py = object.py();
        let Some(tensor) = as_tensor(object) else {
            return Err(PyTypeError::new_err("expected a tensor"));
        };
        if tensor.requires_grad() && !without_gil(py, || Ok(tensor.is_leaf()))? {
            return Err(PyRuntimeError::new_err(
                "Cowardly refusing to serialize non-leaf tensor which requires_grad, since autograd does \
                 not support crossing process boundaries.  If you just want to transfer the data, call \
                 detach() on the tensor before serializing (e.g., putting it on the queue).",
            ));
        }
        let segment = if tensor.is_cpu() { without_gil(py, || segment_of(tensor))? } else { None };
        let Some(segment) = segment else {
            return object.call_method1(intern!(py, "__reduce_ex__"), (2,));
        };
        let mut segments = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        segments.push(segment);
        let args = (
            object.get_type(),
            segments.len() - 1,
            tensor.dtype().name(),
            tensor.sizes().to_vec(),
            tensor.requires_grad(),
        );
        let rebuild = py.import("torch2rust._C._data")?.getattr("_rebuild_shared")?;
        (rebuild, args).into_bound_py_any(py)
    }
}

/// An object as bytes, and the memory of its large tensors.
pub fn pack(object: &Bound<'_, PyAny>) -> PyResult<(Vec<u8>, Vec<OwnedFd>)> {
    let py = object.py();
    let reducer = Bound::new(py, Reducer(Mutex::default()))?;
    let buffer = py.import("io")?.getattr("BytesIO")?.call0()?;
    // This one also knows how sockets and the like go to another process.
    let pickler = py.import("multiprocessing.reduction")?.getattr("ForkingPickler")?;
    let pickler = pickler.call1((&buffer, 5))?;
    let table = py.get_type::<PyDict>().call1((pickler.getattr("dispatch_table")?,))?;
    table.set_item(tensor_class(py), &reducer)?;
    table.set_item(parameter_class(py), &reducer)?;
    pickler.setattr("dispatch_table", table)?;
    pickler.call_method1("dump", (object,))?;
    let bytes = buffer.call_method0("getvalue")?.cast_into::<PyBytes>()?.as_bytes().to_vec();
    let segments =
        std::mem::take(&mut *reducer.get().0.lock().unwrap_or_else(PoisonError::into_inner));
    Ok((bytes, segments))
}

thread_local! {
    /// The memory for the tensors of the batch that this thread unpacks.
    static SEGMENTS: RefCell<Vec<Option<OwnedFd>>> = const { RefCell::new(Vec::new()) };
}

pub fn unpack<'py>(py: Python<'py>, bytes: &[u8], segments: Vec<OwnedFd>) -> PyResult<Object<'py>> {
    let segments = segments.into_iter().map(Some).collect();
    let previous = SEGMENTS.replace(segments);
    let result = py.import("pickle")?.call_method1("loads", (PyBytes::new(py, bytes),));
    SEGMENTS.set(previous);
    result
}

/// Makes a tensor of a batch.
#[pyfunction]
fn _rebuild_shared<'py>(
    class: &Bound<'py, PyType>,
    segment: usize,
    dtype: &Bound<'py, PyString>,
    size: Vec<i64>,
    requires_grad: bool,
) -> PyResult<Object<'py>> {
    let py = class.py();
    let segment = SEGMENTS.with_borrow_mut(|segments| segments.get_mut(segment)?.take());
    let segment = segment.ok_or_else(|| {
        PyRuntimeError::new_err("a tensor in shared memory can only be read once, by the loader")
    })?;
    let dtype = ScalarType::from_name(&dtype.to_cow()?)
        .ok_or_else(|| PyValueError::new_err(format!("unknown data type {dtype}")))?;
    let tensor = without_gil(py, || {
        let tensor = tensor_in(segment, &size, dtype)?;
        tensor.as_impl().set_requires_grad(requires_grad)?;
        Ok(tensor)
    })?;
    if class.is(tensor_class(py)) { wrap(py, tensor) } else { wrap_with_class(tensor, class) }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let rebuild = wrap_pyfunction!(_rebuild_shared, module)?;
    rebuild.setattr("__module__", "torch2rust._C._data")?;
    module.add_function(rebuild)
}
