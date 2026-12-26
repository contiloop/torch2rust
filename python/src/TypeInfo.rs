// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/TypeInfo.cpp (missing: quantized types and float8)
//   merged  torch/csrc/TypeInfo.h

//! Limits for the scalar types used by CPU tensors.

use crate::dtype::unpack_dtype;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use torch2rust::ScalarType;

#[pyclass(name = "finfo", module = "torch2rust", frozen, get_all, eq)]
#[derive(PartialEq)]
pub struct FloatInfo {
    bits: usize,
    dtype: &'static str,
    min: f64,
    max: f64,
    eps: f64,
    resolution: f64,
    tiny: f64,
    smallest_normal: f64,
}

fn dtype_arg(value: &Bound<'_, PyAny>) -> PyResult<ScalarType> {
    unpack_dtype(value).ok_or_else(|| PyTypeError::new_err("expected a torch.dtype"))
}

#[pymethods]
impl FloatInfo {
    #[new]
    #[pyo3(signature=(r#type=torch2rust::get_default_dtype()))]
    fn new(#[pyo3(from_py_with = dtype_arg)] r#type: ScalarType) -> PyResult<Self> {
        let dtype = r#type.to_real_value_type();
        let (digits, max) = dtype.float_limits().ok_or_else(|| {
            PyTypeError::new_err("torch.finfo() requires a floating point input type. Use torch.iinfo to handle 'torch.finfo'")
        })?;
        let tiny = match dtype {
            ScalarType::Half => 2f64.powi(-14),
            ScalarType::Double => f64::MIN_POSITIVE,
            _ => f64::from(f32::MIN_POSITIVE),
        };
        let precision = digits as i32 - 1;
        let places = (f64::from(precision) * std::f64::consts::LOG10_2).floor() as i32;
        Ok(Self {
            bits: dtype.element_size() * 8,
            dtype: dtype.name(),
            min: -max,
            max,
            eps: 2f64.powi(-precision),
            resolution: 10f64.powi(-places),
            tiny,
            smallest_normal: tiny,
        })
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        "finfo(resolution={:g}, min={:g}, max={:g}, eps={:g}, smallest_normal={:g}, tiny={:g}, dtype={})"
            .into_pyobject(py)?.call_method1("format",(self.resolution,self.min,self.max,self.eps,self.tiny,self.tiny,self.dtype))?.extract()
    }
}

#[pyclass(name = "iinfo", module = "torch2rust", frozen, get_all, eq)]
#[derive(PartialEq)]
pub struct IntegerInfo {
    bits: usize,
    dtype: &'static str,
    min: i64,
    max: u64,
}

#[pymethods]
impl IntegerInfo {
    #[new]
    fn new(r#type: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dtype = dtype_arg(r#type)?;
        if dtype == ScalarType::Bool {
            return Err(PyTypeError::new_err("torch.bool is not supported by torch.iinfo"));
        }
        let (min, max) = dtype.integer_limits().ok_or_else(|| {
            PyTypeError::new_err("torch.iinfo() requires an integer input type. Use torch.finfo to handle 'torch.iinfo'")
        })?;
        Ok(Self { bits: dtype.element_size() * 8, dtype: dtype.name(), min, max })
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        "iinfo(min={:g}, max={:g}, dtype={})"
            .into_pyobject(py)?
            .call_method1("format", (self.min, self.max, self.dtype))?
            .extract()
    }
}
