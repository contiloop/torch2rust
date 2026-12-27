// SPDX-License-Identifier: BSD-3-Clause

//! Settings of the whole program, and questions about types and objects: the parts of `torch` that
//! `torch/__init__.py` and `torch/csrc/Module.cpp` have.

use std::sync::atomic::{AtomicU8, Ordering};

use crate::binding::Object;
use crate::dtype::{PyDtype, unpack_dtype, wrap_dtype};
use crate::exceptions::{OrRaise, without_gil};
use crate::python_variable::{as_tensor, is_tensor, tensor_of};
use crate::storage::PyUntypedStorage;
use crate::utils::python_arg_parser::type_name;
use crate::utils::python_numbers::{check_long, unpack_long};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use torch2rust::{ScalarType, Tensor};
use torch2rust_aten::{PrintOpts, get_printoptions as printoptions};

// This preference is process-wide. The current kernels retain full float32 precision.
static MATMUL_PRECISION: AtomicU8 = AtomicU8::new(0);
const PRECISIONS: [&str; 3] = ["highest", "high", "medium"];

#[pyfunction]
fn get_float32_matmul_precision() -> &'static str {
    PRECISIONS[MATMUL_PRECISION.load(Ordering::Relaxed) as usize]
}

#[pyfunction]
fn set_float32_matmul_precision(precision: &Bound<'_, PyAny>) -> PyResult<()> {
    let text = if let Ok(bytes) = precision.cast::<pyo3::types::PyBytes>() {
        String::from_utf8_lossy(bytes.as_bytes()).into_owned()
    } else if precision.is_instance_of::<PyString>() {
        precision.extract::<String>()?
    } else {
        return Err(PyRuntimeError::new_err(format!(
            "set_float32_matmul_precision expects a str, but got {}",
            type_name(precision)
        )));
    };
    if let Some(index) = PRECISIONS.iter().position(|&name| name == text) {
        MATMUL_PRECISION.store(index as u8, Ordering::Relaxed);
        Ok(())
    } else {
        crate::exceptions::warn(
            precision.py(),
            &format!(
                "{text} is not one of 'highest', 'high', or 'medium'; the currentsetFloat32MatmulPrecision call has no effect."
            ),
        )
    }
}

fn dtype_argument(object: &Bound<'_, PyAny>) -> PyResult<ScalarType> {
    unpack_dtype(object).ok_or_else(|| {
        PyTypeError::new_err(format!("expected a torch.dtype, but got {}", type_name(object)))
    })
}

#[pyfunction]
#[pyo3(signature = (b, /))]
fn set_warn_always(b: &Bound<'_, PyAny>) -> PyResult<()> {
    let enabled = b.extract::<bool>().map_err(|_| {
        PyRuntimeError::new_err(format!("setWarnOnlyOnce expects a bool, but got {}", type_name(b)))
    })?;
    torch2rust::set_warn_always(enabled);
    Ok(())
}

#[pyfunction]
fn is_warn_always_enabled() -> bool {
    torch2rust::is_warn_always_enabled()
}

#[pyfunction]
fn get_default_dtype(py: Python<'_>) -> PyResult<Bound<'_, PyDtype>> {
    wrap_dtype(py, torch2rust::get_default_dtype())
}

#[pyfunction]
#[pyo3(signature = (d, /))]
fn set_default_dtype(d: &Bound<'_, PyAny>) -> PyResult<()> {
    torch2rust::try_set_default_dtype(dtype_argument(d)?).or_raise()
}

#[pyfunction]
fn promote_types<'py>(
    py: Python<'py>,
    type1: &Bound<'py, PyAny>,
    type2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDtype>> {
    let (type1, type2) = (dtype_argument(type1)?, dtype_argument(type2)?);
    wrap_dtype(py, torch2rust::promote_types(type1, type2).or_raise()?)
}

#[pyfunction]
fn can_cast(from_: &Bound<'_, PyAny>, to: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(torch2rust::can_cast(dtype_argument(from_)?, dtype_argument(to)?))
}

#[pyfunction]
fn get_num_threads() -> usize {
    torch2rust::get_num_threads()
}

#[pyfunction]
#[pyo3(signature = (num, /))]
fn set_num_threads(py: Python<'_>, num: &Bound<'_, PyAny>) -> PyResult<()> {
    if !check_long(num)? {
        let name = type_name(num);
        let message = format!("set_num_threads expects an int, but got {name}");
        return Err(PyRuntimeError::new_err(message));
    }
    let threads = usize::try_from(unpack_long(num)?).unwrap_or(0);
    if threads == 0 {
        return Err(PyRuntimeError::new_err("set_num_threads expects a positive integer"));
    }
    without_gil(py, || torch2rust::try_set_num_threads(threads))
}

/// The tensor of a function such as `torch.is_complex`.
fn tensor_argument<'a>(function: &str, input: &'a Bound<'_, PyAny>) -> PyResult<&'a Tensor> {
    as_tensor(input).ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{function}(): argument 'input' (position 1) must be Tensor, not {}",
            type_name(input)
        ))
    })
}

#[pyfunction]
#[pyo3(name = "is_tensor", signature = (obj, /))]
fn is_tensor_(obj: &Bound<'_, PyAny>) -> bool {
    is_tensor(obj)
}

#[pyfunction]
#[pyo3(signature = (obj, /))]
fn is_storage(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyUntypedStorage>()
}

#[pyfunction]
fn is_floating_point(input: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(tensor_argument("is_floating_point", input)?.is_floating_point())
}

#[pyfunction]
fn is_inference(input: &Bound<'_, PyAny>) -> PyResult<bool> {
    let tensor = tensor_argument("is_inference", input)?;
    without_gil(input.py(), || Ok(tensor.as_impl().is_inference()))
}

#[pyfunction]
fn is_complex(input: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(tensor_argument("is_complex", input)?.is_complex())
}

#[pyfunction]
#[pyo3(signature = (obj, /))]
pub fn typename(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    if is_tensor(obj) {
        return Ok(tensor_type_name(tensor_of(obj)));
    }
    let class = if obj.hasattr("__qualname__")? { obj.clone() } else { obj.get_type().into_any() };
    let name = class.getattr("__qualname__")?.to_string();
    match class.getattr("__module__") {
        Ok(module) if !module.is_none() && module.to_string() != "builtins" => {
            Ok(format!("{module}.{name}"))
        }
        _ => Ok(name),
    }
}

/// `x.type()`, such as `torch.FloatTensor` and `torch.mps.FloatTensor`.
pub fn tensor_type_name(tensor: &Tensor) -> String {
    let device = tensor.device();
    let device = if device.is_cpu() { String::new() } else { format!("{}.", device.device_type()) };
    format!("torch.{device}{}Tensor", tensor.dtype())
}

/// `None` leaves an option as it is. Only `sci_mode` goes back to its default, as in the original.
#[pyfunction]
#[pyo3(signature = (precision=None, threshold=None, edgeitems=None, linewidth=None, profile=None, sci_mode=None))]
fn set_printoptions(
    precision: Option<usize>,
    threshold: Option<f64>,
    edgeitems: Option<usize>,
    linewidth: Option<usize>,
    profile: Option<&Bound<'_, PyString>>,
    sci_mode: Option<bool>,
) -> PyResult<()> {
    let default = PrintOpts::default();
    let base = match profile.map(|profile| profile.to_string().to_lowercase()).as_deref() {
        Some("default") => default,
        Some("short") => PrintOpts { precision: 2, edgeitems: 2, ..default },
        Some("full") => PrintOpts { threshold: f64::INFINITY, ..default },
        _ => printoptions(),
    };
    torch2rust_aten::set_printoptions(PrintOpts {
        precision: precision.unwrap_or(base.precision),
        threshold: threshold.unwrap_or(base.threshold),
        edgeitems: edgeitems.unwrap_or(base.edgeitems),
        linewidth: linewidth.unwrap_or(base.linewidth),
        sci_mode,
    });
    Ok(())
}

#[pyfunction]
fn get_printoptions(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let PrintOpts { precision, threshold, edgeitems, linewidth, sci_mode } = printoptions();
    let options = PyDict::new(py);
    options.set_item("precision", precision)?;
    options.set_item("threshold", threshold)?;
    options.set_item("edgeitems", edgeitems)?;
    options.set_item("linewidth", linewidth)?;
    options.set_item("sci_mode", sci_mode)?;
    Ok(options)
}

/// Whether the package was compiled with the experiment for GPUs of NVIDIA, for `torch.backends.cuda`.
#[pyfunction]
fn _cuda_is_built() -> bool {
    torch2rust::backends::cuda::is_built()
}

#[pyfunction]
fn _mps_is_built() -> bool {
    torch2rust::backends::mps::is_built()
}

#[pyfunction]
fn get_device(input: &Bound<'_, PyAny>) -> PyResult<i64> {
    let device = tensor_argument("get_device", input)?.device();
    Ok(if device.is_cpu() { -1 } else { i64::from(device.index()).max(0) })
}
thread_local! {
    static DEFAULT_DEVICE: std::cell::Cell<Option<torch2rust::Device>> = const { std::cell::Cell::new(None) };
}

/// Only factories on PyTorch's device-context list inherit this value.
/// Like-factories and conversions inherit the source tensor's device.
pub(crate) fn factory_device(name: &str) -> Option<torch2rust::Device> {
    match name {
        "empty" | "empty_strided" | "ones" | "zeros" | "arange" | "eye" | "full" | "linspace"
        | "rand" | "randn" | "randint" | "randperm" | "tensor" | "as_tensor" | "scalar_tensor" => {
            DEFAULT_DEVICE.get()
        }
        _ => None,
    }
}

#[pyfunction(signature=(device,))]
fn set_default_device(device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    DEFAULT_DEVICE.set(device.map(crate::device::unpack_device).transpose()?);
    Ok(())
}

#[pyfunction]
fn get_default_device(py: Python<'_>) -> PyResult<Bound<'_, crate::device::PyDevice>> {
    let mut device = DEFAULT_DEVICE.get().unwrap_or(torch2rust::DeviceType::CPU.into());
    if !device.has_index() {
        if device.is_mps() {
            device = torch2rust::mps::MPS;
        }
        if device.is_cuda() {
            let index = without_gil(py, torch2rust::cuda::try_current_device)?;
            device = torch2rust::Device::new(torch2rust::DeviceType::CUDA, index as i8);
        }
    }
    crate::device::wrap_device(py, device)
}
#[pyfunction(signature=(device=None))]
fn get_device_module<'py>(
    py: Python<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyModule>> {
    let name = if let Some(device) = device {
        if device.extract::<i64>().is_ok() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("Expected device, str, or None"));
        }
        crate::device::unpack_device(device)?.device_type().to_string()
    } else if cfg!(target_os = "macos") {
        "mps".into()
    } else if crate::exceptions::without_gil(py, || Ok(torch2rust::cuda::is_available()))? {
        "cuda".into()
    } else {
        "cpu".into()
    };
    if !matches!(name.as_str(), "cpu" | "mps" | "cuda") {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Device '{name}' has no registered module"
        )));
    }
    py.import(format!("torch2rust.{name}"))
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(get_device, module)?)?;
    module.add_function(wrap_pyfunction!(get_default_device, module)?)?;
    module.add_function(wrap_pyfunction!(set_default_device, module)?)?;
    module.add_function(wrap_pyfunction!(get_device_module, module)?)?;
    let is_tensor: Object<'_> = wrap_pyfunction!(is_tensor_, module)?.into_any();
    module.add("is_tensor", is_tensor)?;
    module.add_function(wrap_pyfunction!(is_storage, module)?)?;
    module.add_function(wrap_pyfunction!(is_floating_point, module)?)?;
    module.add_function(wrap_pyfunction!(is_complex, module)?)?;
    module.add_function(wrap_pyfunction!(is_inference, module)?)?;
    module.add_function(wrap_pyfunction!(typename, module)?)?;
    module.add_function(wrap_pyfunction!(get_float32_matmul_precision, module)?)?;
    module.add_function(wrap_pyfunction!(set_float32_matmul_precision, module)?)?;
    module.add_function(wrap_pyfunction!(get_default_dtype, module)?)?;
    module.add_function(wrap_pyfunction!(set_default_dtype, module)?)?;
    module.add_function(wrap_pyfunction!(set_warn_always, module)?)?;
    module.add_function(wrap_pyfunction!(is_warn_always_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(promote_types, module)?)?;
    module.add_function(wrap_pyfunction!(can_cast, module)?)?;
    module.add_function(wrap_pyfunction!(get_num_threads, module)?)?;
    module.add_function(wrap_pyfunction!(set_num_threads, module)?)?;
    module.add_function(wrap_pyfunction!(set_printoptions, module)?)?;
    module.add_function(wrap_pyfunction!(get_printoptions, module)?)?;
    module.add_function(wrap_pyfunction!(_cuda_is_built, module)?)?;
    module.add_function(wrap_pyfunction!(_mps_is_built, module)?)
}
