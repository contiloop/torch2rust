// SPDX-License-Identifier: BSD-3-Clause

//! Names that PyTorch has and torch2rust lacks.
//!
//! The list is in `missing_names.txt`, which `python/tools/missing_names.py` writes from the reference
//! PyTorch and the package. Asking for such a name is an error that is a `NotImplementedError` and an
//! `AttributeError` at once: a program that uses the name learns what is missing, and `hasattr` answers
//! `False`.

use pyo3::exceptions::{PyAttributeError, PyModuleNotFoundError, PyNotImplementedError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyTuple, PyType};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// A line for each place: `torch.nn: a b c`.
static MISSING: &str = include_str!("missing_names.txt");

fn names() -> &'static HashMap<&'static str, HashSet<&'static str>> {
    static NAMES: OnceLock<HashMap<&str, HashSet<&str>>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let lines = MISSING.lines().filter(|line| !line.starts_with('#'));
        let places = lines.filter_map(|line| line.split_once(':'));
        places.map(|(place, names)| (place, names.split_whitespace().collect())).collect()
    })
}

/// The error for something that PyTorch has and torch2rust lacks.
pub struct NotInTorch2rust;

impl NotInTorch2rust {
    pub fn error(name: &str) -> PyErr {
        Python::attach(|py| match Self::class(py) {
            Ok(class) => PyErr::from_type(class.clone(), (Self::message(name),)),
            Err(error) => error,
        })
    }

    fn message(name: &str) -> String {
        format!("torch2rust does not have {name} yet; PyTorch 2.12.1 has it")
    }

    fn class(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
        static CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        let bases = [py.get_type::<PyNotImplementedError>(), py.get_type::<PyAttributeError>()];
        make_class(py, &CLASS, "NotInTorch2rust", &bases)
    }

    /// For `import torch2rust.jit`.
    fn module_class(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
        static CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        let bases =
            [py.get_type::<PyNotImplementedError>(), py.get_type::<PyModuleNotFoundError>()];
        make_class(py, &CLASS, "ModuleNotInTorch2rust", &bases)
    }
}

fn make_class<'py>(
    py: Python<'py>,
    place: &'static PyOnceLock<Py<PyType>>,
    name: &str,
    bases: &[Bound<'py, PyType>],
) -> PyResult<&'py Bound<'py, PyType>> {
    let make = || -> PyResult<Py<PyType>> {
        let namespace = PyDict::new(py);
        namespace.set_item("__module__", "torch2rust")?;
        let class = py.get_type::<PyType>().call1((name, PyTuple::new(py, bases)?, namespace))?;
        Ok(class.cast_into::<PyType>()?.unbind())
    };
    Ok(place.get_or_try_init(py, make)?.bind(py))
}

/// The `__getattr__` of a module: Python calls it for a name that the module does not have.
#[pyfunction]
fn _missing_attribute(module: &str, name: &str) -> PyErr {
    let place = module.replacen("torch2rust", "torch", 1);
    if names().get(place.as_str()).is_some_and(|names| names.contains(name)) {
        return NotInTorch2rust::error(&format!("{place}.{name}"));
    }
    PyAttributeError::new_err(format!("module '{module}' has no attribute '{name}'"))
}

/// Finds modules that PyTorch has and torch2rust lacks, to say so. It comes last in `sys.meta_path`.
#[pyclass(frozen)]
struct MissingModules;

#[pymethods]
impl MissingModules {
    #[pyo3(signature = (fullname, path=None, target=None))]
    fn find_spec(
        &self,
        py: Python<'_>,
        fullname: &str,
        path: Option<&Bound<'_, PyAny>>,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let _ = (path, target);
        let Some(rest) = fullname.strip_prefix("torch2rust.") else { return Ok(()) };
        let known = names().get("modules").is_some_and(|modules| modules.contains(rest));
        if !known {
            return Ok(());
        }
        let class = NotInTorch2rust::module_class(py)?.clone();
        let message = NotInTorch2rust::message(&format!("the module torch.{rest}"));
        Err(PyErr::from_type(class, (message,)))
    }
}

/// Takes the place of a method or a property that tensors lack.
#[pyclass(frozen)]
struct MissingMember(String);

#[pymethods]
impl MissingMember {
    fn __get__(
        &self,
        _object: Option<&Bound<'_, PyAny>>,
        _class: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        Err(NotInTorch2rust::error(&self.0))
    }
}

/// Gives the class a member for each name of `place` that it lacks.
pub fn add_missing_members(class: &Bound<'_, PyType>, place: &str) -> PyResult<()> {
    let py = class.py();
    for name in names().get(place).into_iter().flatten() {
        // The list can be older than the class.
        if class.hasattr(*name)? {
            continue;
        }
        class.setattr(*name, Bound::new(py, MissingMember(format!("{place}.{name}")))?)?;
    }
    Ok(())
}

/// Whether the class has the name only to say that it is missing.
pub fn is_missing_member(place: &str, name: &str) -> bool {
    names().get(place).is_some_and(|names| names.contains(name))
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("NotInTorch2rust", NotInTorch2rust::class(py)?)?;
    module.add_function(wrap_pyfunction!(_missing_attribute, module)?)?;
    module.add("_missing_modules", Bound::new(py, MissingModules)?)
}
