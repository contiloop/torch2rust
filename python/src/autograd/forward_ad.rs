// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/autograd/forward_ad.py (missing: decompositions for JIT, private helpers)

use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::python_variable::{as_tensor, wrap};
use crate::utils::wrap_outputs::IntoObject;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::sync::Mutex;
use torch2rust::Tensor;
use torch2rust_autograd::forward_ad as fw;

static LEVEL: Mutex<Option<fw::DualLevel>> = Mutex::new(None);

#[pyfunction]
fn enter_dual_level(py: Python<'_>) -> PyResult<i64> {
    without_gil(py, || {
        let level = fw::try_dual_level()?;
        *LEVEL.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(level);
        Ok(0)
    })
}

#[pyfunction(signature=(*,level=None))]
fn exit_dual_level(py: Python<'_>, level: Option<i64>) -> PyResult<()> {
    check_level(level)?;
    without_gil(py, || {
        let level = LEVEL.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        torch2rust_c10::torch_check!(
            level.is_some(),
            "Exiting a forward AD level that is not the last that was created is not supported."
        );
        drop(level);
        Ok(())
    })
}

fn check_level(level: Option<i64>) -> PyResult<()> {
    if level.is_some_and(|l| l != 0) {
        return Err(PyRuntimeError::new_err("Invalid forward AD level"));
    }
    Ok(())
}

fn tensor<'a>(v: &'a Bound<'_, PyAny>) -> PyResult<&'a Tensor> {
    as_tensor(v).ok_or_else(|| PyTypeError::new_err("expected a Tensor"))
}

#[pyfunction(signature=(tensor,tangent,*,level=None))]
fn make_dual<'py>(
    #[pyo3(from_py_with = extract_tensor)] tensor: Tensor,
    #[pyo3(from_py_with = extract_tensor)] tangent: Tensor,
    level: Option<i64>,
    py: Python<'py>,
) -> PyResult<Object<'py>> {
    check_level(level)?;
    wrap(py, without_gil(py, || fw::try_make_dual(&tensor, &tangent))?)
}

fn extract_tensor(v: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    tensor(v).map(Tensor::shallow_clone)
}

#[pyfunction(signature=(tensor,*,level=None))]
fn unpack_dual<'py>(
    #[pyo3(from_py_with = extract_tensor)] tensor: Tensor,
    level: Option<i64>,
    py: Python<'py>,
) -> PyResult<Object<'py>> {
    if level != Some(-1) {
        check_level(level)?;
    }
    let (primal, tangent) = if level == Some(-1) {
        (tensor, None)
    } else {
        without_gil(py, || fw::try_unpack_dual(&tensor))?
    };
    py.import("torch2rust.autograd.forward_ad")?
        .getattr("UnpackedDualTensor")?
        .call1((wrap(py, primal)?, tangent.into_object(py)?))
}

#[pyclass(name = "dual_level", module = "torch2rust.autograd.forward_ad", frozen)]
struct DualLevel;
#[pymethods]
impl DualLevel {
    #[new]
    fn new() -> Self {
        Self
    }
    fn clone(&self) -> Self {
        Self
    }
    fn __enter__(&self, py: Python<'_>) -> PyResult<i64> {
        enter_dual_level(py)
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        exit_dual_level(py, None)
    }
    fn __call__<'py>(slf: Bound<'py, Self>, function: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        slf.py()
            .import("contextlib")?
            .getattr("ContextDecorator")?
            .getattr("__call__")?
            .call1((slf, function))
    }
    fn _recreate_cm(&self) -> Self {
        Self
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let pair = module
        .py()
        .import("collections")?
        .getattr("namedtuple")?
        .call1(("UnpackedDualTensor", "primal tangent"))?;
    pair.setattr("__module__", "torch2rust.autograd.forward_ad")?;
    module.add("UnpackedDualTensor", pair)?;
    module.add_class::<DualLevel>()?;
    module.add_function(wrap_pyfunction!(make_dual, module)?)?;
    module.add_function(wrap_pyfunction!(unpack_dual, module)?)?;
    module.add_function(wrap_pyfunction!(enter_dual_level, module)?)?;
    module.add_function(wrap_pyfunction!(exit_dual_level, module)?)
}
