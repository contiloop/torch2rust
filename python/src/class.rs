// SPDX-License-Identifier: BSD-3-Clause

//! Classes that programs inherit from, such as `Module` and `Optimizer`.
//!
//! `type` of Python makes them, as for a class in a Python file. So an object has a `__dict__` and nothing
//! else, and inheriting from several classes, `pickle` and `copy` work without code of ours. The methods
//! are [`Binding`]s.

use crate::binding::{Binding, Object};
use pyo3::exceptions::PyAttributeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};

/// The description of a class.
pub struct NewClass<'a, 'py> {
    pub name: &'a str,
    /// The Python file where the class is, which `pickle` writes down.
    pub module: &'a str,
    pub doc: &'a str,
    /// `None` is `object`.
    pub base: Option<&'a Bound<'py, PyType>>,
    pub methods: Vec<&'static Binding>,
}

impl<'py> NewClass<'_, 'py> {
    pub fn make(self, py: Python<'py>) -> PyResult<Bound<'py, PyType>> {
        self.make_with_mixin(py, None)
    }

    pub fn make_with_mixin(
        self,
        py: Python<'py>,
        mixin: Option<&Bound<'py, PyType>>,
    ) -> PyResult<Bound<'py, PyType>> {
        let namespace = PyDict::new(py);
        namespace.set_item("__module__", self.module)?;
        namespace.set_item("__doc__", self.doc)?;
        let bases = PyTuple::new(py, mixin.into_iter().chain(self.base).collect::<Vec<_>>())?;
        let class = py.get_type::<PyType>().call1((self.name, bases, namespace))?;
        let class = class.cast_into::<PyType>()?;
        let mut has_constructor = false;
        for method in self.methods {
            method.add_to_class(&class)?;
            has_constructor |= method.name() == "__init__";
        }
        if has_constructor {
            let init = class.getattr("__init__")?.unbind();
            class.setattr("__signature__", Bound::new(py, ConstructorSignature { init })?)?;
        }
        Ok(class)
    }
}

/// `__signature__` of a class, which `inspect.signature(torch.optim.AdamW)` asks for. Python does not look
/// at the signature of an `__init__` that is no function of Python.
#[pyclass(frozen)]
struct ConstructorSignature {
    init: Py<PyAny>,
}

#[pymethods]
impl ConstructorSignature {
    fn __get__<'py>(
        &self,
        object: Option<&Bound<'py, PyAny>>,
        class: Option<&Bound<'py, PyAny>>,
        py: Python<'py>,
    ) -> PyResult<Object<'py>> {
        let class = class.filter(|_| object.is_none());
        let init = class.map(|class| class.getattr(intern!(py, "__init__"))).transpose()?;
        // A class that inherits from this one can have an `__init__` of its own.
        let Some(init) = init.filter(|init| init.is(&self.init)) else {
            return Err(PyAttributeError::new_err("__signature__"));
        };
        let signature = py.import("inspect")?.call_method1("signature", (init,))?;
        let parameters = signature.getattr("parameters")?.call_method0("values")?;
        let without_self =
            PyList::new(py, parameters.try_iter()?.skip(1).collect::<PyResult<Vec<_>>>()?)?;
        let options = PyDict::new(py);
        options.set_item("parameters", without_self)?;
        signature.call_method("replace", (), Some(&options))
    }
}

/// A class that the rest of the library asks for.
pub struct KnownClass(PyOnceLock<Py<PyType>>);

impl KnownClass {
    pub const fn new() -> KnownClass {
        KnownClass(PyOnceLock::new())
    }

    pub fn set(&self, class: &Bound<'_, PyType>) {
        let _ = self.0.set(class.py(), class.clone().unbind());
    }

    #[inline]
    pub fn get<'py>(&self, py: Python<'py>) -> &Bound<'py, PyType> {
        self.0.get(py).expect("the class is made when the library is imported").bind(py)
    }

    /// `isinstance(object, class)`, without `__instancecheck__`.
    #[inline]
    pub fn has(&self, object: &Bound<'_, PyAny>) -> bool {
        let class = self.get(object.py());
        let own = object.get_type();
        own.is(class) || is_subclass(&own, class)
    }
}

pub(crate) fn is_subclass(class: &Bound<'_, PyType>, base: &Bound<'_, PyType>) -> bool {
    // SAFETY: both pointers are those of living classes, and the function cannot fail.
    unsafe { pyo3::ffi::PyType_IsSubtype(class.as_type_ptr(), base.as_type_ptr()) != 0 }
}
