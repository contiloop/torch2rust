// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/utils/python_numbers.h
//   merged  torch/csrc/utils/python_scalars.h

//! Numbers of Python and NumPy.

use crate::exceptions::without_gil;
use crate::python_variable::as_tensor;
use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyComplex, PyDict, PyFloat, PyInt, PyType};
use torch2rust::Scalar;
use torch2rust_c10::Complex;

/// The classes of the numbers of NumPy.
struct NumPyScalars {
    integer: Py<PyType>,
    bool_: Py<PyType>,
    floating: Py<PyType>,
    complexfloating: Py<PyType>,
}

/// The classes, if the program has imported NumPy. Without that, no object can be one of its numbers,
/// and this module does not import it for the question.
fn numpy_scalars(py: Python<'_>) -> Option<&NumPyScalars> {
    static CLASSES: PyOnceLock<NumPyScalars> = PyOnceLock::new();
    if let Some(classes) = CLASSES.get(py) {
        return Some(classes);
    }
    let modules = py.import("sys").and_then(|sys| sys.getattr("modules")).ok()?;
    let numpy = modules.cast::<PyDict>().ok()?.get_item("numpy").ok()??;
    let class = |name| Some(numpy.getattr(name).ok()?.cast_into::<PyType>().ok()?.unbind());
    let classes = NumPyScalars {
        integer: class("integer")?,
        bool_: class("bool_")?,
        floating: class("floating")?,
        complexfloating: class("complexfloating")?,
    };
    Some(CLASSES.get_or_init(py, || classes))
}

#[inline]
pub fn is_bool(object: &Bound<'_, PyAny>) -> bool {
    // SAFETY: the pointer is that of an object.
    unsafe { ffi::PyBool_Check(object.as_ptr()) != 0 }
}

#[inline]
pub fn is_complex(object: &Bound<'_, PyAny>) -> bool {
    object.is_instance_of::<PyComplex>()
}

/// Whether the object is an integer of Python or NumPy, and no `bool`.
#[inline]
pub fn check_long(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    if object.is_instance_of::<PyInt>() {
        return Ok(!is_bool(object));
    }
    is_numpy_int(object)
}

fn is_numpy_int(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = object.py();
    numpy_scalars(py).map_or(Ok(false), |numpy| object.is_instance(numpy.integer.bind(py)))
}

pub fn is_numpy_bool(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = object.py();
    numpy_scalars(py).map_or(Ok(false), |numpy| object.is_instance(numpy.bool_.bind(py)))
}

pub fn is_numpy_scalar(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = object.py();
    let Some(numpy) = numpy_scalars(py) else { return Ok(false) };
    let classes = [&numpy.integer, &numpy.bool_, &numpy.floating, &numpy.complexfloating];
    for class in classes {
        if object.is_instance(class.bind(py))? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the object is a number with a value on the real line, `bool` included.
#[inline]
pub fn check_double(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(object.is_instance_of::<PyFloat>()
        || object.is_instance_of::<PyInt>()
        || is_numpy_scalar(object)?)
}

/// `THPUtils_checkScalar`.
#[inline]
pub fn check_scalar(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(check_double(object)? || is_complex(object))
}

/// Whether the object can be an index, by itself or by `__index__`.
pub fn check_index(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    if is_bool(object) {
        return Ok(false);
    }
    Ok(check_long(object)? || index(object).is_ok())
}

pub fn index<'py>(object: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: the pointer is that of an object, and the function returns a new reference or an error.
    unsafe { Bound::from_owned_ptr_or_err(object.py(), ffi::PyNumber_Index(object.as_ptr())) }
}

/// The value and whether it is too large (1) or too small (-1).
pub fn as_long_and_overflow(object: &Bound<'_, PyAny>) -> PyResult<(i64, i32)> {
    let mut overflow = 0;
    // SAFETY: the pointers are those of an object and of a variable.
    let value = unsafe { ffi::PyLong_AsLongLongAndOverflow(object.as_ptr(), &raw mut overflow) };
    if value == -1 && overflow == 0 && PyErr::occurred(object.py()) {
        return Err(PyErr::fetch(object.py()));
    }
    Ok((value, overflow))
}

pub fn unpack_long(object: &Bound<'_, PyAny>) -> PyResult<i64> {
    match as_long_and_overflow(object)? {
        (value, 0) => Ok(value),
        _ => Err(PyValueError::new_err("Overflow when unpacking long long")),
    }
}

/// An integer, also from an object with `__index__`.
pub fn unpack_index(object: &Bound<'_, PyAny>) -> PyResult<i64> {
    if object.is_instance_of::<PyInt>() {
        unpack_long(object)
    } else {
        unpack_long(&index(object)?)
    }
}

pub fn unpack_double(object: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Some(tensor) = as_tensor(object) {
        if tensor.numel() != 1 {
            return Err(PyValueError::new_err(
                "only one element tensors can be converted to Python scalars",
            ));
        }
        return without_gil(object.py(), || tensor.try_item()?.to::<f64>());
    }
    // SAFETY: the pointer is that of an object.
    let value = unsafe { ffi::PyFloat_AsDouble(object.as_ptr()) };
    if value == -1.0 && PyErr::occurred(object.py()) {
        return Err(PyErr::fetch(object.py()));
    }
    Ok(value)
}

/// `PythonArgs::scalar_slow`: a number with the category that it has in Python.
pub fn unpack_scalar(object: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    if object.is_instance_of::<PyFloat>() {
        return unpack_double(object).map(Scalar::Double);
    }
    if is_bool(object) {
        return object.extract().map(Scalar::Bool);
    }
    if let Some(tensor) = as_tensor(object) {
        return without_gil(object.py(), || tensor.try_item());
    }
    if check_long(object)? {
        let object = &index(object)?;
        return match as_long_and_overflow(object)? {
            (value, 0) => Ok(Scalar::Long(value)),
            _ => object.extract::<u64>().map(Scalar::from),
        };
    }
    if is_complex(object) {
        // SAFETY: the pointer is that of a complex number.
        let (re, im) = unsafe {
            let object = object.as_ptr();
            (ffi::PyComplex_RealAsDouble(object), ffi::PyComplex_ImagAsDouble(object))
        };
        return Ok(Scalar::ComplexDouble(Complex::new(re, im)));
    }
    unpack_double(object).map(Scalar::Double)
}

/// A number of torch2rust as one of Python.
pub fn pack_scalar<'py>(py: Python<'py>, value: Scalar) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Scalar::Double(value) => PyFloat::new(py, value).into_any(),
        Scalar::Long(value) => value.into_pyobject(py)?.into_any(),
        Scalar::UInt64(value) => value.into_pyobject(py)?.into_any(),
        Scalar::Bool(value) => value.into_pyobject(py)?.to_owned().into_any(),
        Scalar::ComplexDouble(value) => PyComplex::from_doubles(py, value.re, value.im).into_any(),
    })
}
