// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/csrc/autograd/python_legacy_variable.h

//! The properties of tensors: `THPVariable_properties` of `python_variable.cpp`.

use crate::autograd::python_cpp_function::wrap_node;
use crate::autograd::python_hook;
use crate::binding::{FAILED, Object, guarded};
use crate::device::wrap_device;
use crate::dtype::wrap_dtype;
use crate::exceptions::{OrRaise, without_gil};
use crate::layout::wrap_layout;
use crate::python_variable::{as_tensor, tensor_class, tensor_of, wrap};
use crate::size::size_object;
use crate::utils::disable_torch_function::{dispatch, has_torch_function};
use crate::utils::python_arg_parser::{Overloaded, RawObject, type_name};
use crate::utils::python_numbers::is_bool;
use crate::utils::tensor_new::value_to_tensor;
use crate::utils::wrap_outputs::IntoObject;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::ffi::{CStr, c_int, c_void};
use std::ptr::null_mut;
use torch2rust::{Layout, Tensor};
use torch2rust_c10::torch_error;

type Get = for<'py> fn(&Bound<'py, PyAny>, &Tensor) -> PyResult<Object<'py>>;
/// Without a value, the program deletes the property.
type Set = for<'py> fn(&Bound<'py, PyAny>, &Tensor, Option<&Bound<'py, PyAny>>) -> PyResult<()>;

struct Property {
    name: &'static CStr,
    get: Get,
    set: Option<Set>,
}

const fn read(name: &'static CStr, get: Get) -> Property {
    Property { name, get, set: None }
}

const fn write(name: &'static CStr, get: Get, set: Set) -> Property {
    Property { name, get, set: Some(set) }
}

static PROPERTIES: &[Property] = &[
    read(c"T", numpy_t),
    read(c"H", matrix_h),
    read(c"mT", |object, tensor| adjoint(object, tensor, "mT")),
    read(c"mH", |object, tensor| adjoint(object, tensor, "mH")),
    read(c"_cdata", |object, tensor| {
        (std::sync::Arc::as_ptr(tensor.as_impl()) as usize).into_object(object.py())
    }),
    read(c"_version", |object, tensor| tensor.try_version().or_raise()?.into_object(object.py())),
    read(c"grad_fn", get_grad_fn),
    write(c"_grad_fn", get_grad_fn, set_grad_fn),
    read(c"is_leaf", |object, tensor| {
        without_gil(object.py(), || Ok(tensor.is_leaf()))?.into_object(object.py())
    }),
    read(c"retains_grad", |object, tensor| tensor.retains_grad().into_object(object.py())),
    write(c"data", |object, tensor| wrap(object.py(), tensor.try_data().or_raise()?), set_data),
    write(
        c"_grad",
        |object, tensor| tensor.as_impl().grad().map(Tensor::from_impl).into_object(object.py()),
        set_grad,
    ),
    write(c"grad", get_grad, set_grad),
    read(c"_base", |object, tensor| {
        let base = tensor.is_view().then(|| tensor.try_base().or_raise()).transpose()?;
        base.into_object(object.py())
    }),
    read(c"output_nr", |object, tensor| {
        without_gil(object.py(), || Ok(tensor.output_nr()))?.into_object(object.py())
    }),
    write(
        c"requires_grad",
        |o, tensor| tensor.requires_grad().into_object(o.py()),
        set_requires_grad,
    ),
    write(c"_backward_hooks", python_hook::get_backward_hooks, python_hook::set_backward_hooks),
    read(c"name", |object, _| Ok(object.py().None().into_bound(object.py()))),
    read(c"shape", |object, tensor| Ok(size_object(object.py(), &tensor.sizes())?.into_any())),
    read(c"is_cpu", |object, tensor| tensor.is_cpu().into_object(object.py())),
    read(c"is_cuda", |object, tensor| tensor.is_cuda().into_object(object.py())),
    read(c"is_mps", |object, tensor| tensor.is_mps().into_object(object.py())),
    read(c"is_meta", |object, tensor| tensor.is_meta().into_object(object.py())),
    read(c"is_xla", no),
    read(c"is_xpu", no),
    read(c"is_ipu", no),
    read(c"is_mtia", no),
    read(c"is_maia", no),
    read(c"is_vulkan", no),
    read(c"is_mkldnn", no),
    read(c"is_quantized", no),
    read(c"is_nested", no),
    read(c"_has_symbolic_sizes_strides", no),
    read(c"is_sparse", |object, tensor| {
        (tensor.layout() == Layout::Sparse).into_object(object.py())
    }),
    read(c"is_sparse_csr", |object, tensor| {
        (tensor.layout() == Layout::SparseCsr).into_object(object.py())
    }),
    read(c"dtype", |object, tensor| Ok(wrap_dtype(object.py(), tensor.dtype())?.into_any())),
    read(c"layout", |object, tensor| Ok(wrap_layout(object.py(), tensor.layout())?.into_any())),
    read(c"device", |object, tensor| Ok(wrap_device(object.py(), tensor.device())?.into_any())),
    read(c"ndim", |object, tensor| tensor.dim().into_object(object.py())),
    read(c"nbytes", |object, tensor| {
        (tensor.numel() * tensor.itemsize() as i64).into_object(object.py())
    }),
    read(c"itemsize", |object, tensor| tensor.itemsize().into_object(object.py())),
    write(c"real", get_real, set_real),
    write(c"imag", get_imag, set_imag),
];

fn no<'py>(object: &Bound<'py, PyAny>, _: &Tensor) -> PyResult<Object<'py>> {
    false.into_object(object.py())
}

fn numpy_t<'py>(object: &Bound<'py, PyAny>, tensor: &Tensor) -> PyResult<Object<'py>> {
    let (py, n) = (object.py(), tensor.dim());
    if n == 0 {
        let message = "Tensor.T is deprecated on 0-D tensors. This function is the identity in \
                       these cases.";
        without_gil(py, || {
            torch2rust_c10::torch_warn_once!("{message}");
            Ok(())
        })?;
    } else if n != 2 {
        let message = "The use of `x.T` on tensors of dimension other than 2 to reverse their \
                       shape is deprecated and it will throw an error in a future release. Consider \
                       `x.mT` to transpose batches of matrices or `x.permute(*torch.arange(x.ndim - \
                       1, -1, -1))` to reverse the dimensions of a tensor.";
        without_gil(py, || {
            torch2rust_c10::torch_warn_once!("{message}");
            Ok(())
        })?;
    }
    let dims: Vec<i64> = (0..n).rev().collect();
    without_gil(py, || tensor.try_permute(&dims[..]))?.into_object(py)
}

fn matrix_h<'py>(object: &Bound<'py, PyAny>, tensor: &Tensor) -> PyResult<Object<'py>> {
    match tensor.dim() {
        0 | 2 => adjoint(object, tensor, "H"),
        n => {
            let more =
                if n > 2 { " For batches of matrices, consider using tensor.mH" } else { "" };
            Err(PyRuntimeError::new_err(format!(
                "tensor.H is only supported on matrices (2-D tensors). Got {n}-D tensor.{more}"
            )))
        }
    }
}

/// The transposed matrices. For complex numbers, `H` and `mH` conjugate them as well.
fn adjoint<'py>(object: &Bound<'py, PyAny>, tensor: &Tensor, name: &str) -> PyResult<Object<'py>> {
    let n = tensor.dim();
    if n == 0 {
        without_gil(object.py(), || {
            match name {
                "mT" => torch2rust_c10::torch_warn_once!(
                    "Tensor.mT is deprecated on 0-D tensors. This function is the identity in these \
                     cases."
                ),
                "mH" => torch2rust_c10::torch_warn_once!(
                    "Tensor.mH is deprecated on 0-D tensors. Consider using x.conj()."
                ),
                _ => torch2rust_c10::torch_warn_once!(
                    "Tensor.H is deprecated on 0-D tensors. Consider using x.conj()."
                ),
            }
            Ok(())
        })?;
        if tensor.is_complex() && name != "mT" {
            return without_gil(object.py(), || tensor.try_conj())?.into_object(object.py());
        }
        return Ok(object.clone());
    }
    if n == 1 {
        return Err(PyRuntimeError::new_err(format!(
            "tensor.{name} is only supported on matrices or batches of matrices. Got 1-D tensor."
        )));
    }
    without_gil(object.py(), || {
        let t = tensor.try_transpose(-2, -1)?;
        if name == "mT" { Ok(t) } else { t.try_conj() }
    })?
    .into_object(object.py())
}

fn get_grad_fn<'py>(object: &Bound<'py, PyAny>, tensor: &Tensor) -> PyResult<Object<'py>> {
    let node = without_gil(object.py(), || torch2rust_autograd::grad_fn(tensor))?;
    match node {
        Some(node) => wrap_node(object.py(), &node),
        None => Ok(object.py().None().into_bound(object.py())),
    }
}

fn set_grad_fn(
    object: &Bound<'_, PyAny>,
    tensor: &Tensor,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    match value {
        None => {
            Err(PyRuntimeError::new_err("Deletion of _grad_fn not allowed. Detach tensor instead!"))
        }
        Some(value) if !value.is_none() => {
            Err(PyRuntimeError::new_err("_grad_fn can be only set to None"))
        }
        Some(_) => without_gil(object.py(), || tensor.try_detach_().map(drop)),
    }
}

fn set_data(
    object: &Bound<'_, PyAny>,
    tensor: &Tensor,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let value = value.ok_or_else(|| {
        PyRuntimeError::new_err("Deleting tensor data is not allowed. Delete tensor instead!")
    })?;
    let data = as_tensor(value).ok_or_else(|| {
        let name = type_name(value);
        PyTypeError::new_err(format!("Variable data has to be a tensor, but got {name}"))
    })?;
    without_gil(object.py(), || tensor.try_set_data(data))
}

fn get_grad<'py>(object: &Bound<'py, PyAny>, tensor: &Tensor) -> PyResult<Object<'py>> {
    let py = object.py();
    let grad = without_gil(py, || Ok(tensor.grad()))?;
    grad.into_object(py)
}

fn set_grad(
    object: &Bound<'_, PyAny>,
    tensor: &Tensor,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let value = value.filter(|value| !value.is_none());
    let grad = value.map(|value| {
        as_tensor(value).ok_or_else(|| {
            let name = type_name(value);
            PyTypeError::new_err(format!(
                "assigned grad expected to be a Tensor or None but got grad of type {name}"
            ))
        })
    });
    let grad = grad.transpose()?;
    without_gil(object.py(), || tensor.try_set_grad(grad))
}

fn set_requires_grad(
    object: &Bound<'_, PyAny>,
    tensor: &Tensor,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let Some(value) = value.filter(|value| is_bool(value)) else {
        return Err(PyRuntimeError::new_err("requires_grad must be a bool"));
    };
    let requires_grad = value.extract::<bool>()?;
    without_gil(object.py(), || {
        if !tensor.is_leaf() {
            let hint = if requires_grad {
                ""
            } else {
                " If you want to use a computed variable in a subgraph that doesn't require \
                 differentiation use var_no_grad = var.detach()."
            };
            return Err(torch_error!(
                Runtime,
                "you can only change requires_grad flags of leaf variables.{hint}"
            ));
        }
        tensor.as_impl().set_requires_grad(requires_grad)
    })
}

fn get_real<'py>(object: &Bound<'py, PyAny>, tensor: &Tensor) -> PyResult<Object<'py>> {
    without_gil(object.py(), || torch2rust_aten::ops::real::call(tensor))?.into_object(object.py())
}

fn get_imag<'py>(object: &Bound<'py, PyAny>, tensor: &Tensor) -> PyResult<Object<'py>> {
    without_gil(object.py(), || torch2rust_aten::ops::imag::call(tensor))?.into_object(object.py())
}

fn set_real(
    object: &Bound<'_, PyAny>,
    tensor: &Tensor,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let target = without_gil(object.py(), || torch2rust_aten::ops::real::call(tensor))?;
    set_component(object.py(), &target, value)
}

fn set_imag(
    object: &Bound<'_, PyAny>,
    tensor: &Tensor,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let target = without_gil(object.py(), || torch2rust_aten::ops::imag::call(tensor))?;
    set_component(object.py(), &target, value)
}

fn set_component(
    py: Python<'_>,
    target: &Tensor,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let value = value.ok_or_else(|| PyRuntimeError::new_err("component cannot be deleted"))?;
    let value = value_to_tensor(py, target, value)?;
    without_gil(py, || torch2rust_aten::ops::copy_::call(target, &value, false).map(drop))
}

/// Lets the class of the object take the place of the property (`handle_torch_function_getter`).
fn overridden<'py>(
    object: &Bound<'py, PyAny>,
    property: &Property,
    method: &str,
    value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Object<'py>> {
    let py = object.py();
    let name = property.name.to_str().unwrap_or_default();
    let function = tensor_class(py).getattr(name)?.getattr(method)?;
    let args = PyTuple::new(py, std::iter::once(object).chain(value).collect::<Vec<_>>())?;
    let mut overloaded = Overloaded::default();
    overloaded.append(object)?;
    dispatch(&function, &args, &PyDict::new(py), &overloaded)
}

unsafe extern "C" fn getter(slf: RawObject, closure: *mut c_void) -> RawObject {
    // SAFETY: Python calls this with its lock, with a tensor, and with the pointer from `definitions`.
    unsafe {
        guarded(null_mut(), |py| {
            let property = &*closure.cast::<Property>();
            let object = Borrowed::from_ptr(py, slf);
            if !crate::python_variable::is_exact_tensor(&object) && has_torch_function(&object)? {
                return overridden(&object, property, "__get__", None).map(Bound::into_ptr);
            }
            (property.get)(&object, tensor_of(&object)).map(Bound::into_ptr)
        })
    }
}

unsafe extern "C" fn setter(slf: RawObject, value: RawObject, closure: *mut c_void) -> c_int {
    // SAFETY: as for `getter`. The value is null when the program deletes the property.
    unsafe {
        guarded(FAILED, |py| {
            let property = &*closure.cast::<Property>();
            let object = Borrowed::from_ptr(py, slf);
            let value = Bound::from_borrowed_ptr_or_opt(py, value);
            if !crate::python_variable::is_exact_tensor(&object) && has_torch_function(&object)? {
                let method = if value.is_some() { "__set__" } else { "__delete__" };
                overridden(&object, property, method, value.as_ref())?;
                return Ok(0);
            }
            if let Some(set) = property.set {
                set(&object, tensor_of(&object), value.as_ref())?;
            }
            Ok(0)
        })
    }
}

/// The definitions for the class, with the one that marks their end.
pub fn definitions() -> Vec<ffi::PyGetSetDef> {
    let mut definitions = vec![ffi::PyGetSetDef {
        name: c"__dict__".as_ptr(),
        get: Some(ffi::PyObject_GenericGetDict),
        set: Some(ffi::PyObject_GenericSetDict),
        doc: std::ptr::null(),
        closure: null_mut(),
    }];
    definitions.extend(PROPERTIES.iter().map(|property| ffi::PyGetSetDef {
        name: property.name.as_ptr(),
        get: Some(getter),
        set: property.set.map(|_| setter as ffi::setter),
        doc: std::ptr::null(),
        closure: std::ptr::from_ref(property).cast_mut().cast(),
    }));
    // SAFETY: a definition full of zeros marks the end of the list.
    definitions.push(unsafe { std::mem::zeroed() });
    definitions
}
