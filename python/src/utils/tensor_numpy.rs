// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/utils/tensor_numpy.h
//   partial torch/csrc/utils/tensor_numpy.cpp (missing: __cuda_array_interface__, DLPack)
//   replaced torch/csrc/utils/numpy_stub.h

//! Memory that tensors share with arrays of NumPy.
//!
//! This uses the attribute `__array_interface__`, by which NumPy describes an array and takes the memory
//! of others. So the module works with every version of NumPy, and without NumPy.
//!
//! An array does not know the locks of storages. A program that changes an array in one thread while
//! another thread computes with the tensor gets undefined numbers, as with PyTorch.

use crate::binding::Object;
use crate::exceptions::{OrRaise, without_gil};
use crate::storage::address;
use crate::utils::python_arg_parser::type_name;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyTuple, PyType};
use torch2rust::{DeviceType, Layout, ScalarType, Tensor};
use torch2rust_aten::ops;
use torch2rust_c10::allocator::DataPtr;
use torch2rust_c10::{DimVector, Storage, TensorImpl};

/// The types of NumPy, by the text for them in `__array_interface__` without the order of bytes.
const TYPES: [(ScalarType, &str); 14] = [
    (ScalarType::Double, "f8"),
    (ScalarType::Float, "f4"),
    (ScalarType::Half, "f2"),
    (ScalarType::ComplexDouble, "c16"),
    (ScalarType::ComplexFloat, "c8"),
    (ScalarType::Long, "i8"),
    (ScalarType::Int, "i4"),
    (ScalarType::Short, "i2"),
    (ScalarType::Char, "i1"),
    (ScalarType::Byte, "u1"),
    (ScalarType::UInt16, "u2"),
    (ScalarType::UInt32, "u4"),
    (ScalarType::UInt64, "u8"),
    (ScalarType::Bool, "b1"),
];

const NATIVE: &str = if cfg!(target_endian = "little") { "<" } else { ">" };

/// Whether the object is an array. Without NumPy there are none.
pub fn is_array(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    static ARRAY: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let py = object.py();
    if let Some(class) = ARRAY.get(py) {
        return object.is_instance(class.bind(py));
    }
    // An object of a class that NumPy has made shows that NumPy is there.
    let modules = py.import("sys")?.getattr("modules")?;
    let Some(numpy) = modules.cast::<PyDict>()?.get_item("numpy")? else { return Ok(false) };
    let Ok(class) = numpy.getattr("ndarray") else { return Ok(false) };
    let class =
        ARRAY.get_or_try_init(py, || PyResult::Ok(class.cast_into::<PyType>()?.unbind()))?;
    object.is_instance(class.bind(py))
}

/// Lends the memory of a tensor to an array, which keeps this object.
#[pyclass(frozen)]
struct ArrayBase {
    tensor: Tensor,
    #[pyo3(get)]
    __array_interface__: Py<PyDict>,
}

pub fn tensor_to_numpy<'py>(
    py: Python<'py>,
    tensor: &Tensor,
    force: bool,
) -> PyResult<Object<'py>> {
    let numpy =
        py.import("numpy").map_err(|_| PyRuntimeError::new_err("Numpy is not available"))?;
    if tensor.layout() != Layout::Strided {
        return Err(PyTypeError::new_err(format!(
            "can't convert {} layout tensor to numpy. Use Tensor.to_dense() first.",
            tensor.layout()
        )));
    }
    if !force {
        if !tensor.is_cpu() {
            return Err(PyTypeError::new_err(format!(
                "can't convert {} device type tensor to numpy. Use Tensor.cpu() to copy the tensor \
                 to host memory first.",
                tensor.device()
            )));
        }
        if torch2rust::is_grad_enabled() && tensor.requires_grad() {
            return Err(PyRuntimeError::new_err(
                "Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() \
                 instead.",
            ));
        }
    }
    let tensor = without_gil(py, || {
        let x = ops::detach::call(tensor)?.try_to(DeviceType::CPU)?;
        if !force && (x.is_conj() || x.is_neg()) {
            return Err(torch2rust_c10::torch_error!(
                Runtime,
                "Call resolve_conj() or resolve_neg() before numpy()"
            ));
        }
        x.try_resolve_conj()?.try_resolve_neg()
    })?;
    let known = TYPES.iter().find(|(dtype, _)| *dtype == tensor.dtype());
    let (_, name) = known.ok_or_else(|| {
        PyTypeError::new_err(format!("Got unsupported ScalarType {}", tensor.dtype()))
    })?;
    let storage = tensor.try_storage().or_raise()?;
    let size = tensor.itemsize();
    // Pin before reading the address. Another thread may move an Adagrad accumulator
    // to shared memory while address() releases the GIL.
    storage.set_resizable(false);
    let start = address(py, &storage)? + tensor.storage_offset() as usize * size;
    let interface = PyDict::new(py);
    interface.set_item("version", 3)?;
    interface.set_item("shape", PyTuple::new(py, tensor.sizes())?)?;
    interface.set_item("typestr", format!("{NATIVE}{name}"))?;
    let strides = tensor.strides().into_iter().map(|stride| stride * size as i64);
    interface.set_item("strides", PyTuple::new(py, strides.collect::<Vec<_>>())?)?;
    // NumPy wants an address also for an array without elements.
    interface.set_item("data", (if start == 0 { size } else { start }, false))?;
    let base = ArrayBase { tensor, __array_interface__: interface.unbind() };
    let _ = &base.tensor;
    numpy.getattr("asarray")?.call1((Bound::new(py, base)?,))
}

/// A tensor with the memory of an array (`tensor_from_numpy`).
pub fn tensor_from_numpy(object: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    let py = object.py();
    if !is_array(object)? {
        return Err(PyTypeError::new_err(format!(
            "expected np.ndarray (got {})",
            type_name(object)
        )));
    }
    let interface = object.getattr("__array_interface__")?.cast_into::<PyDict>()?;
    let get = |name: &str| {
        interface
            .get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("the array does not describe its {name}")))
    };
    let (data, _): (usize, bool) = get("data")?.extract()?;
    let typestr: String = get("typestr")?.extract()?;
    let (order, name) = typestr.split_at(1);
    let dtype = TYPES.iter().find(|(_, known)| *known == name).map(|(dtype, _)| *dtype);
    let dtype = dtype.ok_or_else(|| {
        let class = object.getattr("dtype").and_then(|dtype| dtype.getattr("type"));
        let class = class.and_then(|class| Ok(class.getattr("__name__")?.to_string()));
        PyTypeError::new_err(format!(
            "can't convert np.ndarray of type numpy.{}. The only supported types are: float64, \
             float32, float16, complex64, complex128, int64, int32, int16, int8, uint64, uint32, \
             uint16, uint8, and bool.",
            class.unwrap_or(typestr.clone())
        ))
    })?;
    dtype.check_storage_supported().or_raise()?;
    let size = dtype.element_size();
    let sizes: Vec<i64> = object.getattr("shape")?.extract()?;
    let mut strides: Vec<i64> = object.getattr("strides")?.extract()?;
    for stride in &mut strides {
        if *stride % size as i64 != 0 {
            return Err(PyValueError::new_err(
                "given numpy array strides not a multiple of the element byte size. Copy the numpy \
                 array to reallocate the memory.",
            ));
        }
        *stride /= size as i64;
    }
    if strides.iter().any(|stride| *stride < 0) {
        return Err(PyValueError::new_err(
            "At least one stride in the given numpy array is negative, and tensors with negative \
             strides are not currently supported. (You can probably work around this by making a \
             copy of your array  with array.copy().) ",
        ));
    }
    if order != "|" && order != NATIVE {
        return Err(PyValueError::new_err(
            "given numpy array has byte order different from the native byte order. Conversion \
             between byte orders is currently not supported.",
        ));
    }
    let is_empty = sizes.contains(&0);
    let extent: i64 = sizes.iter().zip(&strides).map(|(size, stride)| (size - 1) * stride).sum();
    let nbytes = if is_empty { 0 } else { (extent as usize + 1) * size };
    if !is_empty && !data.is_multiple_of(dtype.to_real_value_type().element_size()) {
        return Err(PyValueError::new_err(
            "given numpy array is not aligned. Copy the numpy array to reallocate the memory.",
        ));
    }
    let owner = object.clone().unbind();
    // SAFETY: the array says that its elements are at this address, and it stays as long as the storage,
    // which holds it in `owner`. Who changes the array during an operator breaks the rule that PyTorch has
    // too; see the module. The owner can be let go on any thread: PyO3 waits with that until a thread has
    // the lock of the interpreter.
    let data = unsafe {
        let data = std::ptr::with_exposed_provenance_mut(data);
        DataPtr::external(data, nbytes, DeviceType::CPU.into(), move || drop(owner))
    };
    let keys = torch2rust_c10::compute_dispatch_key(Some(dtype), None, None).or_raise()?;
    without_gil(py, || {
        let storage = Storage::new(nbytes, data, None, false)?;
        let mut tensor = TensorImpl::new(storage, keys.into(), dtype);
        tensor.get_mut().set_sizes_and_strides(
            &DimVector::from_slice(&sizes),
            &DimVector::from_slice(&strides),
            Some(0),
        )?;
        Ok(Tensor::from_impl(tensor.into()))
    })
}

/// Whether NumPy lets a program write to the array. If not, this warns once.
pub fn warn_if_not_writeable(object: &Bound<'_, PyAny>) -> PyResult<()> {
    let is_writeable = object.getattr("flags")?.getattr("writeable")?.extract::<bool>()?;
    if is_writeable {
        return Ok(());
    }
    without_gil(object.py(), || {
        torch2rust_c10::torch_warn_once!(
            "The given NumPy array is not writable, and PyTorch does not support non-writable tensors. \
         This means writing to this tensor will result in undefined behavior. You may want to copy \
         the array to protect its data or make it writable before converting it to a tensor. This \
         type of warning will be suppressed for the rest of this program."
        );
        Ok(())
    })
}

#[pyfunction]
fn from_numpy<'py>(py: Python<'py>, ndarray: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let tensor = tensor_from_numpy(ndarray)?;
    warn_if_not_writeable(ndarray)?;
    crate::python_variable::wrap(py, tensor)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(from_numpy, module)?)
}
