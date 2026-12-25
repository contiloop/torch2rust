// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/Dtype.h
//   ported  torch/csrc/Dtype.cpp
//   merged  torch/csrc/utils/tensor_dtypes.h
//   merged  torch/csrc/utils/tensor_dtypes.cpp

//! `torch.dtype`.

use crate::exceptions::OrRaise;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyComplex, PyFloat, PyInt};
use torch2rust::ScalarType;

/// The type of the elements of a tensor. There is one object for each, so `is` compares them.
#[pyclass(name = "dtype", module = "torch2rust", frozen)]
pub struct PyDtype(pub ScalarType);

fn objects(py: Python<'_>) -> PyResult<&'static [Py<PyDtype>]> {
    static OBJECTS: PyOnceLock<Vec<Py<PyDtype>>> = PyOnceLock::new();
    let objects = OBJECTS.get_or_try_init(py, || {
        ScalarType::ALL.iter().map(|dtype| Py::new(py, PyDtype(*dtype))).collect::<PyResult<_>>()
    })?;
    Ok(objects)
}

/// The object for a type (`getTHPDtype`).
pub fn wrap_dtype(py: Python<'_>, dtype: ScalarType) -> PyResult<Bound<'_, PyDtype>> {
    let object = objects(py)?.get(dtype as usize);
    let error = || pyo3::exceptions::PyValueError::new_err("the undefined type has no dtype");
    object.map(|object| object.bind(py).clone()).ok_or_else(error)
}

/// The type for an argument: a `dtype`, or one of the types `float`, `bool`, `int` and `complex` of
/// Python.
pub fn unpack_dtype(object: &Bound<'_, PyAny>) -> Option<ScalarType> {
    if let Ok(dtype) = object.cast_exact::<PyDtype>() {
        return Some(dtype.get().0);
    }
    let py = object.py();
    if object.is(py.get_type::<PyFloat>()) {
        Some(ScalarType::Double)
    } else if object.is(py.get_type::<PyBool>()) {
        Some(ScalarType::Bool)
    } else if object.is(py.get_type::<PyInt>()) {
        Some(ScalarType::Long)
    } else if object.is(py.get_type::<PyComplex>()) {
        Some(ScalarType::ComplexDouble)
    } else {
        None
    }
}

#[pymethods]
impl PyDtype {
    #[getter]
    fn is_floating_point(&self) -> bool {
        self.0.is_floating_type()
    }

    #[getter]
    fn is_complex(&self) -> bool {
        self.0.is_complex_type()
    }

    #[getter]
    fn is_signed(&self) -> PyResult<bool> {
        self.0.is_signed_type().or_raise()
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.0.element_size()
    }

    /// The name of the object in the module, for `pickle` and `copy`.
    fn __reduce__(&self) -> &'static str {
        self.0.name()
    }

    fn to_real<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDtype>> {
        let is_real = self.0.is_floating_type();
        wrap_dtype(py, if is_real { self.0 } else { self.0.to_real_value_type() })
    }

    fn to_complex<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDtype>> {
        let is_complex = self.0.is_complex_type();
        wrap_dtype(py, if is_complex { self.0 } else { self.0.to_complex_type().or_raise()? })
    }

    fn __repr__(&self) -> String {
        format!("torch.{}", self.0.name())
    }
}

/// Adds `float32`, `float` and the like.
pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add_class::<PyDtype>()?;
    for dtype in ScalarType::ALL {
        let object = wrap_dtype(py, *dtype)?;
        module.add(dtype.name(), &object)?;
        if let Some(name) = dtype.legacy_name() {
            module.add(name, &object)?;
        }
    }
    Ok(())
}
