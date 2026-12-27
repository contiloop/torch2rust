// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/autograd/utils/wrap_outputs.h
//   merged  torch/csrc/utils/structseq.h
//   merged  torch/csrc/utils/structseq.cpp

//! The results of operators as objects of Python.

use crate::binding::{Object, guarded};
use crate::dtype::wrap_dtype;
use crate::python_variable::wrap;
use crate::utils::python_arg_parser::RawObject;
use crate::utils::python_numbers::pack_scalar;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyString, PyTuple, PyType};
use std::ffi::CString;
use std::ptr::{null, null_mut};
use torch2rust::{Scalar, ScalarType, Tensor};

pub trait IntoObject {
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>>;
}

impl IntoObject for Tensor {
    #[inline]
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        wrap(py, self)
    }
}

impl IntoObject for Option<Tensor> {
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        self.map_or_else(|| Ok(py.None().into_bound(py)), |tensor| wrap(py, tensor))
    }
}

/// Python gets several tensors as a tuple.
impl IntoObject for Vec<Tensor> {
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        let items =
            self.into_iter().map(|tensor| wrap(py, tensor)).collect::<PyResult<Vec<_>>>()?;
        Ok(PyTuple::new(py, items)?.into_any())
    }
}

impl IntoObject for () {
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        Ok(py.None().into_bound(py))
    }
}

impl IntoObject for bool {
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        Ok(self.into_pyobject(py)?.to_owned().into_any())
    }
}

impl IntoObject for Scalar {
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        pack_scalar(py, self)
    }
}

impl IntoObject for ScalarType {
    fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
        Ok(wrap_dtype(py, self)?.into_any())
    }
}

macro_rules! numbers {
    ($($number:ty),*) => { $(
        impl IntoObject for $number {
            fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
                Ok(self.into_pyobject(py)?.into_any())
            }
        }
    )* };
}

numbers!(i64, u32, usize, f64, String);

macro_rules! tuples {
    ($($($name:ident)+;)*) => { $(
        impl<$($name: IntoObject),+> IntoObject for ($($name,)+) {
            #[allow(non_snake_case, reason = "the variables have the names of the types")]
            fn into_object(self, py: Python<'_>) -> PyResult<Object<'_>> {
                let ($($name,)+) = self;
                Ok(PyTuple::new(py, [$($name.into_object(py)?),+])?.into_any())
            }
        }
    )* };
}

tuples! {
    A B;
    A B C;
    A B C D;
    A B C D E;
    A B C D E F;
    A B C D E F G;
    A B C D E F G H;
    A B C D E F G H I;
}

/// A named tuple such as `torch.return_types.max`.
pub struct ReturnType {
    name: &'static str,
    fields: &'static [&'static str],
    class: PyOnceLock<Py<PyType>>,
}

impl ReturnType {
    pub const fn new(name: &'static str, fields: &'static [&'static str]) -> ReturnType {
        ReturnType { name, fields, class: PyOnceLock::new() }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn class<'py>(&self, py: Python<'py>) -> PyResult<&Bound<'py, PyType>> {
        Ok(self.class.get_or_try_init(py, || self.make_class(py))?.bind(py))
    }

    fn make_class(&self, py: Python<'_>) -> PyResult<Py<PyType>> {
        // Python keeps the texts for as long as the class lives, which is forever.
        let leak = |text: &str| -> PyResult<*const std::ffi::c_char> {
            Ok(CString::new(text)?.into_raw().cast_const())
        };
        let mut fields = Vec::new();
        for field in self.fields {
            let name = leak(field)?;
            fields.push(ffi::PyStructSequence_Field { name, doc: null() });
        }
        fields.push(ffi::PyStructSequence_Field { name: null(), doc: null() });
        let mut desc = ffi::PyStructSequence_Desc {
            name: leak(&format!("torch2rust.return_types.{}", self.name))?,
            doc: null(),
            fields: Box::leak(fields.into_boxed_slice()).as_mut_ptr(),
            n_in_sequence: self.fields.len() as i32,
        };
        // SAFETY: the description is complete and its texts live forever. The result is a new reference
        // or an error.
        let class = unsafe {
            let class = ffi::PyStructSequence_NewType(&raw mut desc);
            Bound::from_owned_ptr_or_err(py, class.cast())?
        };
        let class = class.cast_into::<PyType>()?;
        add_repr(&class)?;
        Ok(class.unbind())
    }

    /// Makes the named tuple from a tuple.
    pub fn wrap<'py>(&self, values: Object<'py>) -> PyResult<Object<'py>> {
        let py = values.py();
        let values = values.cast_into::<PyTuple>()?;
        let class = self.class(py)?;
        // SAFETY: the class is one of a named tuple with as many fields as the tuple has values. `SetItem`
        // takes over a reference.
        unsafe {
            let object = ffi::PyStructSequence_New(class.as_type_ptr());
            let object = Bound::from_owned_ptr_or_err(py, object)?;
            for (i, value) in values.iter().enumerate() {
                ffi::PyStructSequence_SetItem(object.as_ptr(), i as isize, value.into_ptr());
            }
            Ok(object)
        }
    }
}

/// `returned_structseq_repr`: one field per line. All named tuples share it.
unsafe extern "C" fn returned_structseq_repr(slf: RawObject, _: RawObject) -> RawObject {
    // SAFETY: Python calls the method with its lock and with an object that lives until it returns.
    unsafe {
        guarded(null_mut(), |py| {
            let values = Borrowed::from_ptr(py, slf);
            let class = values.get_type();
            let names = class.getattr("__match_args__")?;
            let mut lines = Vec::new();
            for (name, value) in names.try_iter()?.zip(values.try_iter()?) {
                lines.push(format!("{}={}", name?, value?.repr()?));
            }
            let text = format!("torch.return_types.{}(\n{})", class.name()?, lines.join(",\n"));
            Ok(PyString::new(py, &text).into_ptr())
        })
    }
}

fn add_repr(class: &Bound<'_, PyType>) -> PyResult<()> {
    let definition = Box::into_raw(Box::new(ffi::PyMethodDef {
        ml_name: c"__repr__".as_ptr(),
        ml_meth: ffi::PyMethodDefPointer { PyCFunction: returned_structseq_repr },
        ml_flags: ffi::METH_NOARGS,
        ml_doc: null(),
    }));
    // SAFETY: the class is valid and the definition lives forever. The result is a new reference or an
    // error.
    let method = unsafe {
        let method = ffi::PyDescr_NewMethod(class.as_type_ptr(), definition);
        Bound::from_owned_ptr_or_err(class.py(), method)?
    };
    class.setattr("__repr__", method)
}
