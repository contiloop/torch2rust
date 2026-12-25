// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/Size.h
//   partial torch/csrc/Size.cpp (missing: tracing, symbolic sizes)

//! `torch.Size`: the shape of a tensor, a tuple of integers.
//!
//! PyO3 cannot make a subclass of `tuple` for all versions of Python at once, so this defines the class
//! by its slots.

use crate::binding::guarded;
use crate::utils::python_arg_parser::{RawObject, type_name};
use crate::utils::python_numbers::{check_long, unpack_long};
use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyTuple, PyType};
use std::ffi::{c_int, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicPtr, Ordering};

/// The class. The module never lets it go.
static SIZE: AtomicPtr<ffi::PyTypeObject> = AtomicPtr::new(null_mut());

/// A function of `tuple` that does the work.
///
/// # Safety
///
/// `F` is the type of the function in the slot.
unsafe fn slot_of_tuple<F: Copy>(slot: c_int) -> F {
    const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
    // SAFETY: `tuple` has all the slots that this file asks for, and the caller names their type.
    unsafe {
        let function = ffi::PyType_GetSlot(&raw mut ffi::PyTuple_Type, slot);
        std::mem::transmute_copy(&function)
    }
}

/// A `Size` with the items of a tuple.
fn from_tuple<'py>(tuple: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyTuple>> {
    let py = tuple.py();
    let args = PyTuple::new(py, [tuple])?;
    // SAFETY: this is the constructor of `tuple`, called for its subclass. It returns a new object or an
    // error.
    unsafe {
        let new: ffi::newfunc = slot_of_tuple(ffi::Py_tp_new);
        let object = new(SIZE.load(Ordering::Relaxed), args.as_ptr(), null_mut());
        Ok(Bound::from_owned_ptr_or_err(py, object)?.cast_into_unchecked())
    }
}

pub fn size_object<'py>(py: Python<'py>, sizes: &[i64]) -> PyResult<Bound<'py, PyTuple>> {
    from_tuple(&PyTuple::new(py, sizes)?)
}

/// Turns the result of a function of `tuple` into a `Size` if it is a tuple.
fn wrap_result<'py>(py: Python<'py>, result: RawObject) -> PyResult<RawObject> {
    // SAFETY: the function has returned a new reference, or null with an error.
    let result: Bound<'py, PyAny> = unsafe { Bound::from_owned_ptr_or_err(py, result)? };
    match result.cast::<PyTuple>() {
        Ok(tuple) => Ok(from_tuple(tuple)?.into_ptr()),
        Err(_) => Ok(result.into_ptr()),
    }
}

unsafe extern "C" fn new(
    class: *mut ffi::PyTypeObject,
    args: RawObject,
    kwargs: RawObject,
) -> RawObject {
    // SAFETY: Python calls this as a constructor, and `tuple` has one with the same arguments.
    unsafe {
        guarded(null_mut(), |py| {
            let make: ffi::newfunc = slot_of_tuple(ffi::Py_tp_new);
            let size = Bound::from_owned_ptr_or_err(py, make(class, args, kwargs))?;
            let mut items = Vec::new();
            let mut is_changed = false;
            for (i, item) in size.cast::<PyTuple>()?.iter().enumerate() {
                if check_long(&item)? {
                    items.push(item);
                    continue;
                }
                is_changed = true;
                let index = ffi::PyNumber_Index(item.as_ptr());
                items.push(Bound::from_owned_ptr_or_err(py, index).map_err(|_| {
                    PyTypeError::new_err(format!(
                        "torch.Size() takes an iterable of 'int' (item {i} is '{}')",
                        type_name(&item)
                    ))
                })?);
            }
            if !is_changed {
                return Ok(size.into_ptr());
            }
            Ok(from_tuple(&PyTuple::new(py, items)?)?.into_ptr())
        })
    }
}

unsafe extern "C" fn repr(slf: RawObject) -> RawObject {
    // SAFETY: Python calls this with a `Size`.
    unsafe {
        guarded(null_mut(), |py| {
            let size = Borrowed::from_ptr(py, slf);
            let mut items = Vec::new();
            for item in size.cast::<PyTuple>()?.iter() {
                items.push(unpack_long(&item)?.to_string());
            }
            let text = format!("torch.Size([{}])", items.join(", "));
            Ok(text.into_pyobject(py)?.into_any().into_ptr())
        })
    }
}

unsafe extern "C" fn concat(left: RawObject, right: RawObject) -> RawObject {
    // SAFETY: Python calls this with two objects, of which the left one is a tuple.
    unsafe {
        guarded(null_mut(), |py| {
            let other = Borrowed::from_ptr(py, right);
            if !other.is_instance_of::<PyTuple>() {
                return Err(PyTypeError::new_err(format!(
                    "can only concatenate tuple (not {}) to torch.Size",
                    type_name(&other)
                )));
            }
            let concat: ffi::binaryfunc = slot_of_tuple(ffi::Py_sq_concat);
            wrap_result(py, concat(left, right))
        })
    }
}

/// So that a tuple plus a `Size` is a `Size` too.
unsafe extern "C" fn add(left: RawObject, right: RawObject) -> RawObject {
    // SAFETY: Python calls this with two objects.
    unsafe {
        if ffi::PyTuple_Check(left) == 0 || ffi::PyTuple_Check(right) == 0 {
            return ffi::Py_NewRef(ffi::Py_NotImplemented());
        }
        concat(left, right)
    }
}

unsafe extern "C" fn repeat(slf: RawObject, count: ffi::Py_ssize_t) -> RawObject {
    // SAFETY: Python calls this with a `Size`.
    unsafe {
        guarded(null_mut(), |py| {
            let repeat: ffi::ssizeargfunc = slot_of_tuple(ffi::Py_sq_repeat);
            wrap_result(py, repeat(slf, count))
        })
    }
}

unsafe extern "C" fn subscript(slf: RawObject, index: RawObject) -> RawObject {
    // SAFETY: Python calls this with a `Size`.
    unsafe {
        guarded(null_mut(), |py| {
            let subscript: ffi::binaryfunc = slot_of_tuple(ffi::Py_mp_subscript);
            wrap_result(py, subscript(slf, index))
        })
    }
}

unsafe extern "C" fn numel(slf: RawObject, _: RawObject) -> RawObject {
    // SAFETY: Python calls this with a `Size`.
    unsafe {
        guarded(null_mut(), |py| {
            let size = Borrowed::from_ptr(py, slf);
            let mut numel = 1i64;
            for item in size.cast::<PyTuple>()?.iter() {
                numel = numel.wrapping_mul(unpack_long(&item)?);
            }
            Ok(numel.into_pyobject(py)?.into_any().into_ptr())
        })
    }
}

unsafe extern "C" fn reduce(slf: RawObject, _: RawObject) -> RawObject {
    // SAFETY: Python calls this with a `Size`.
    unsafe {
        guarded(null_mut(), |py| {
            let size = Borrowed::from_ptr(py, slf);
            let items: Vec<_> = size.cast::<PyTuple>()?.iter().collect();
            let args = (PyTuple::new(py, items)?,);
            Ok((size.get_type(), args).into_pyobject(py)?.into_any().into_ptr())
        })
    }
}

fn make_class(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    let method = |name: &'static std::ffi::CStr, function: ffi::PyCFunction| ffi::PyMethodDef {
        ml_name: name.as_ptr(),
        ml_meth: ffi::PyMethodDefPointer { PyCFunction: function },
        ml_flags: ffi::METH_NOARGS,
        ml_doc: null(),
    };
    // Python reads the list as long as the class lives, which is forever.
    let methods = Box::leak(Box::new([
        method(c"numel", numel),
        method(c"__reduce__", reduce),
        ffi::PyMethodDef::zeroed(),
    ]));
    let slot = |slot, pfunc| ffi::PyType_Slot { slot, pfunc };
    let mut slots = [
        slot(ffi::Py_tp_new, new as *mut c_void),
        slot(ffi::Py_tp_repr, repr as *mut c_void),
        slot(ffi::Py_nb_add, add as *mut c_void),
        slot(ffi::Py_sq_concat, concat as *mut c_void),
        slot(ffi::Py_sq_repeat, repeat as *mut c_void),
        slot(ffi::Py_mp_subscript, subscript as *mut c_void),
        slot(ffi::Py_tp_methods, methods.as_mut_ptr().cast()),
        slot(0, null_mut()),
    ];
    let mut spec = ffi::PyType_Spec {
        name: c"torch2rust.Size".as_ptr(),
        // Those of `tuple`.
        basicsize: 0,
        itemsize: 0,
        flags: ffi::Py_TPFLAGS_DEFAULT as std::ffi::c_uint,
        slots: slots.as_mut_ptr(),
    };
    let bases = PyTuple::new(py, [py.get_type::<PyTuple>()])?;
    // SAFETY: the description is complete. The result is a new reference or an error.
    unsafe {
        let class = ffi::PyType_FromSpecWithBases(&raw mut spec, bases.as_ptr());
        Ok(Bound::from_owned_ptr_or_err(py, class)?.cast_into_unchecked())
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let class = make_class(module.py())?;
    module.add("Size", &class)?;
    SIZE.store(class.into_ptr().cast(), Ordering::Relaxed);
    Ok(())
}
