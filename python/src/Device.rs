// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/Device.h (missing: use as a context manager)
//   partial torch/csrc/Device.cpp (missing: use as a context manager)

//! `torch.device`.

use crate::exceptions::OrRaise;
use crate::missing::NotInTorch2rust;
use crate::utils::python_arg_parser::LazyParser;
use crate::utils::python_numbers::unpack_index;
use crate::utils::tuple_call::parse_tuple;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyDict, PyString, PyTuple};
use std::hash::{DefaultHasher, Hash, Hasher};
use torch2rust::{Device, DeviceType};

#[pyclass(name = "device", module = "torch2rust", frozen)]
pub struct PyDevice(pub Device);

/// The device for a number alone: a GPU, because the CPU has only one.
fn device_from_long(index: i64) -> PyResult<Device> {
    if index < 0 {
        return Err(PyRuntimeError::new_err("Device index must not be negative"));
    }
    let kind = if cfg!(target_os = "macos") { DeviceType::MPS } else { DeviceType::CUDA };
    Ok(Device::new(kind, index as i8))
}

/// The device for an argument: a `device`, a string or a number.
pub fn unpack_device(object: &Bound<'_, PyAny>) -> PyResult<Device> {
    if let Ok(device) = object.cast_exact::<PyDevice>() {
        Ok(device.get().0)
    } else if let Ok(name) = object.cast::<PyString>() {
        name.extract::<String>()?.parse::<Device>().or_raise()
    } else {
        device_from_long(unpack_index(object)?)
    }
}

pub fn wrap_device(py: Python<'_>, device: Device) -> PyResult<Bound<'_, PyDevice>> {
    Bound::new(py, PyDevice(device))
}

#[pymethods]
impl PyDevice {
    #[new]
    #[pyo3(signature = (*args, **kwargs))]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyDevice> {
        static PARSER: LazyParser = LazyParser::new(&[
            "device(Device device)",
            "device(c10::string_view type, int64_t? index=-1)",
        ]);
        parse_tuple(&PARSER, args, kwargs, |r| {
            let device: Device = r.get(0)?;
            if r.idx() == 0 {
                return Ok(PyDevice(device));
            }
            if device.has_index() {
                let name: String = r.get(0)?;
                return Err(PyRuntimeError::new_err(format!(
                    "type (string) must not include an index because index was passed \
                     explicitly: {name}"
                )));
            }
            let index = if r.is_none(1) { -1 } else { r.get::<i64>(1)? };
            if index < 0 && !r.is_none(1) {
                return Err(PyRuntimeError::new_err("Device index must not be negative"));
            }
            Ok(PyDevice(Device::new(device.device_type(), index as i8)))
        })
    }

    #[getter]
    fn r#type(&self) -> String {
        self.0.device_type().to_string()
    }

    #[getter]
    fn index(&self) -> Option<i8> {
        self.0.has_index().then(|| self.0.index())
    }

    fn __repr__(&self) -> String {
        let kind = self.0.device_type();
        match self.index() {
            Some(index) => format!("device(type='{kind}', index={index})"),
            None => format!("device(type='{kind}')"),
        }
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.0.hash(&mut hasher);
        hasher.finish()
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let Ok(other) = other.cast_exact::<PyDevice>() else { return Ok(py.NotImplemented()) };
        let is_equal = self.0 == other.get().0;
        let result = match op {
            CompareOp::Eq => is_equal,
            CompareOp::Ne => !is_equal,
            _ => return Err(PyTypeError::new_err("comparison not implemented")),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let kind = self.r#type();
        let arguments = match self.index() {
            Some(index) => (kind, index).into_pyobject(py)?,
            None => (kind,).into_pyobject(py)?,
        };
        (py.get_type::<PyDevice>(), arguments).into_pyobject(py)
    }

    fn __enter__(&self) -> PyResult<()> {
        Err(NotInTorch2rust::error("torch.device as a context manager"))
    }

    fn __exit__(
        &self,
        _type: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) {
    }
}
