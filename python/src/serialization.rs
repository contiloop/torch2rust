// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/csrc/serialization.h

//! `pickle` and `copy` of tensors.

use crate::binding::Object;
use crate::exceptions::{OrRaise, without_gil};
use crate::python_variable::{parameter_class, tensor_class, tensor_of, wrap, wrap_with_class};
use crate::storage::{PyUntypedStorage, from_bytes, to_bytes};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple, PyType};
use torch2rust::{Device, ScalarType, Tensor};
use torch2rust_aten::ops;
use torch2rust_c10::{DeviceType, DimVector, Storage, TensorImpl, compute_dispatch_key};

/// A tensor that looks at a storage.
fn view_of_storage(
    storage: Storage,
    dtype: ScalarType,
    offset: i64,
    sizes: &[i64],
    strides: &[i64],
) -> torch2rust::Result<Tensor> {
    let keys = compute_dispatch_key(Some(dtype), None, Some(storage.device()))?;
    let nbytes = storage.nbytes();
    let mut tensor = TensorImpl::new(storage, keys.into(), dtype);
    let meta = tensor.get_mut();
    meta.set_sizes_and_strides(sizes, strides, Some(offset))?;
    // The numbers can come from a file.
    meta.check_storage_bounds(nbytes)?;
    Ok(Tensor::from_impl(tensor.into()))
}

/// The attributes of an object, or `None` if it has none.
fn attributes<'py>(object: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let dict = object.getattr("__dict__")?.cast_into::<PyDict>()?;
    Ok((!dict.is_empty()).then_some(dict))
}

/// `Tensor.__reduce_ex__`: the whole storage and the view of it, as in the original. `pickle` writes the bytes of
/// the storage, so a small view of a large tensor makes a large pickle, and `copy.copy` takes the storage itself.
pub fn reduce_ex<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, object, tensor) = (r.py(), r.self_object(), r.self_tensor());
    let tensor = without_gil(py, || tensor.try_resolve_conj()?.try_resolve_neg())?;
    let meta = tensor.meta();
    let arguments = (
        object.get_type(),
        PyUntypedStorage(meta.storage().or_raise()?.clone()),
        meta.dtype().name(),
        meta.storage_offset(),
        PyTuple::new(py, meta.sizes())?,
        PyTuple::new(py, meta.strides())?,
        tensor.requires_grad(),
        attributes(object)?,
    );
    let rebuild = py.import("torch2rust._C")?.getattr("_rebuild_tensor")?;
    Ok((rebuild, arguments).into_pyobject(py)?.into_any())
}

/// `UntypedStorage.__reduce__`: the bytes and the name of the device.
pub fn reduce_storage<'py>(py: Python<'py>, storage: &Storage) -> PyResult<Object<'py>> {
    let device = storage.device();
    let on_cpu = if device.is_cpu() {
        storage.clone()
    } else {
        move_storage(py, storage, Device::from(DeviceType::CPU))?
    };
    let bytes = PyBytes::new(py, &to_bytes(py, &on_cpu)?);
    let rebuild = py.import("torch2rust._C")?.getattr("_rebuild_storage")?;
    Ok((rebuild, (bytes, device.to_string())).into_pyobject(py)?.into_any())
}

/// A copy of all bytes on another device.
fn move_storage(py: Python<'_>, storage: &Storage, device: Device) -> PyResult<Storage> {
    without_gil(py, || {
        let nbytes = storage.nbytes() as i64;
        let bytes = view_of_storage(storage.clone(), ScalarType::Byte, 0, &[nbytes], &[1])?;
        bytes.try_to(device)?.try_storage()
    })
}

/// Makes the storage of a pickle.
#[pyfunction]
fn _rebuild_storage(bytes: &Bound<'_, PyBytes>, device: &str) -> PyResult<PyUntypedStorage> {
    let py = bytes.py();
    let device: Device = device.parse::<Device>().or_raise()?;
    let storage = from_bytes(py, bytes.as_bytes())?;
    Ok(PyUntypedStorage(if device.is_cpu() {
        storage
    } else {
        move_storage(py, &storage, device)?
    }))
}

/// Makes the tensor of a pickle or of a copy.
#[pyfunction]
#[pyo3(signature = (cls, storage, dtype, storage_offset, size, stride, requires_grad, state))]
#[expect(clippy::too_many_arguments, reason = "a pickle has them in one tuple")]
fn _rebuild_tensor<'py>(
    cls: &Bound<'py, PyType>,
    storage: &Bound<'py, PyUntypedStorage>,
    dtype: &str,
    storage_offset: i64,
    size: Vec<i64>,
    stride: Vec<i64>,
    requires_grad: bool,
    state: Option<&Bound<'py, PyDict>>,
) -> PyResult<Object<'py>> {
    let py = cls.py();
    crate::autograd::python_variable_methods::check_subtype(cls)?;
    let dtype = ScalarType::from_name(dtype)
        .ok_or_else(|| PyTypeError::new_err(format!("unknown data type {dtype}")))?;
    let storage = storage.get().0.clone();
    let tensor = without_gil(py, || {
        let tensor = view_of_storage(storage, dtype, storage_offset, &size, &stride)?;
        tensor.as_impl().set_requires_grad(requires_grad)?;
        Ok(tensor)
    })?;
    let object = wrap_with_class(tensor, cls)?;
    if let Some(state) = state {
        object.getattr("__dict__")?.cast::<PyDict>()?.update(state.as_mapping())?;
    }
    Ok(object)
}

/// The copy of a storage. All tensors of one call of `deepcopy` that share a storage share its copy.
fn copy_storage(py: Python<'_>, storage: &Storage, memo: &Bound<'_, PyDict>) -> PyResult<Storage> {
    let copies = match memo.get_item("torch")? {
        Some(copies) => copies.cast_into::<PyDict>()?,
        None => {
            let copies = PyDict::new(py);
            memo.set_item("torch", &copies)?;
            copies
        }
    };
    let key = std::sync::Arc::as_ptr(storage.as_arc()) as usize;
    if let Some(copy) = copies.get_item(key)? {
        return Ok(copy.cast::<PyUntypedStorage>()?.get().0.clone());
    }
    let copy = from_bytes(py, &to_bytes(py, storage)?)?;
    copies.set_item(key, Bound::new(py, PyUntypedStorage(copy.clone()))?)?;
    Ok(copy)
}

/// `Tensor.__deepcopy__`.
pub fn deepcopy<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, object, tensor) = (r.py(), r.self_object(), r.self_tensor());
    let memo = r.required(0)?.cast::<PyDict>()?.to_owned();
    let id = object.as_ptr() as usize;
    if let Some(copy) = memo.get_item(id)? {
        return Ok(copy);
    }
    if !without_gil(py, || Ok(tensor.is_leaf()))? {
        return Err(PyRuntimeError::new_err(
            "Only Tensors created explicitly by the user (graph leaves) support the deepcopy \
             protocol at the moment.  If you were attempting to deepcopy a module, this may be \
             because of a torch.nn.utils.weight_norm usage, see \
             https://github.com/pytorch/pytorch/pull/103001",
        ));
    }
    let class = object.get_type();
    if !(class.is(tensor_class(py)) || class.is(parameter_class(py))) {
        // The original asks the class for a new tensor, which has to be of the class again.
        let copy = object.call_method0("clone")?;
        if !copy.get_type().is(&class) {
            return Err(PyRuntimeError::new_err(
                "Type of deepcopy result does not match the type of the source tensor.",
            ));
        }
    }
    let copy = if tensor.is_cpu() {
        let storage = copy_storage(py, &tensor.try_storage().or_raise()?, &memo)?;
        let (sizes, strides): (DimVector, DimVector) = (tensor.sizes(), tensor.strides());
        without_gil(py, || {
            view_of_storage(storage, tensor.dtype(), tensor.storage_offset(), &sizes, &strides)
        })?
    } else {
        without_gil(py, || ops::clone::call(&ops::detach::call(tensor)?, None))?
    };
    without_gil(py, || copy.as_impl().set_requires_grad(tensor.requires_grad()))?;
    if let Some(grad) = tensor.grad() {
        let grad = wrap(py, grad)?.call_method1("__deepcopy__", (&memo,))?;
        let grad = tensor_of(&grad);
        without_gil(py, || copy.try_set_grad(Some(grad)))?;
    }
    let copy = wrap_with_class(copy, &class)?;
    memo.set_item(id, &copy)?;
    if let Some(attributes) = attributes(object)? {
        let copied = py.import("copy")?.call_method1("deepcopy", (attributes, &memo))?;
        copy.getattr("__dict__")?
            .cast::<PyDict>()?
            .update(copied.cast::<PyDict>()?.as_mapping())?;
    }
    Ok(copy)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_rebuild_storage, module)?)?;
    module.add_function(wrap_pyfunction!(_rebuild_tensor, module)?)
}
