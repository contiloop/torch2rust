// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/utils/_contextlib.py

//! `no_grad`, `enable_grad`, `set_grad_enabled` and `inference_mode`: as `with torch.no_grad():` and as
//! `@torch.no_grad()` in front of a function.

use crate::binding::Object;
use pyo3::exceptions::{PyStopIteration, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple, PyType};
use std::cell::RefCell;
use torch2rust_c10::{GradMode, InferenceMode};

/// A setting of the thread that holds within a context.
#[derive(Debug, Clone, Copy)]
enum Setting {
    GradMode(bool),
    InferenceMode(bool),
}

/// What was before a context, to go back to.
enum Previous {
    GradMode(bool),
    /// Ends the mode when it is dropped.
    InferenceMode(#[expect(dead_code, reason = "it is there to be dropped")] InferenceMode),
}

thread_local! {
    /// The contexts that the thread has entered and not left. They end in the opposite order.
    static ENTERED: RefCell<Vec<Previous>> = const { RefCell::new(Vec::new()) };
}

impl Setting {
    fn enter(self) {
        let previous = match self {
            Setting::GradMode(mode) => {
                let previous = GradMode::is_enabled();
                GradMode::set_enabled(mode);
                Previous::GradMode(previous)
            }
            Setting::InferenceMode(mode) => Previous::InferenceMode(InferenceMode::new(mode)),
        };
        ENTERED.with_borrow_mut(|entered| entered.push(previous));
    }

    fn exit() {
        let previous = ENTERED.with_borrow_mut(Vec::pop);
        if let Some(Previous::GradMode(mode)) = previous {
            GradMode::set_enabled(mode);
        }
    }

    /// Runs something within the context.
    fn within<T>(self, run: impl FnOnce() -> T) -> T {
        struct Exit;
        impl Drop for Exit {
            fn drop(&mut self) {
                Setting::exit();
            }
        }
        self.enter();
        let _exit = Exit;
        run()
    }
}

/// What the classes `no_grad`, `enable_grad` and `inference_mode` have in common.
#[pyclass(name = "_ContextDecorator", module = "torch2rust._C", subclass, frozen, dict)]
struct ContextDecorator(Setting);

#[pymethods]
impl ContextDecorator {
    #[new]
    fn new(is_inference_mode: bool, mode: bool) -> ContextDecorator {
        let setting =
            if is_inference_mode { Setting::InferenceMode(mode) } else { Setting::GradMode(mode) };
        ContextDecorator(setting)
    }

    fn clone<'py>(slf: &Bound<'py, Self>) -> PyResult<Object<'py>> {
        match slf.get().0 {
            Setting::GradMode(_) => slf.get_type().call0(),
            Setting::InferenceMode(mode) => slf.get_type().call1((mode,)),
        }
    }
    #[getter]
    fn mode(&self) -> bool {
        match self.0 {
            Setting::GradMode(mode) | Setting::InferenceMode(mode) => mode,
        }
    }

    fn __enter__(&self) {
        self.0.enter();
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyTuple>) {
        Setting::exit();
    }

    fn __call__<'py>(&self, orig_func: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        decorate(self.0, orig_func)
    }
}

/// Makes the class of a context. Its constructor takes the mode, or the function in `@torch.no_grad`
/// without parentheses, which it returns with the context around it.
fn make_class<'py>(
    py: Python<'py>,
    name: &str,
    is_inference_mode: bool,
    default: bool,
) -> PyResult<Bound<'py, PyType>> {
    let base = py.get_type::<ContextDecorator>();
    let make = base.getattr("__new__")?.unbind();
    let new = move |args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>| {
        let make = make.bind(args.py());
        let class = args.get_item(0)?;
        let argument = match (args.get_item(1), kwargs) {
            (Ok(argument), _) => Some(argument),
            (Err(_), Some(kwargs)) => kwargs.values().iter().next(),
            (Err(_), None) => None,
        };
        let argument = argument.filter(|argument| !argument.is_none());
        match argument {
            Some(function) if function.is_callable() => {
                make.call1((class, is_inference_mode, default))?.call1((function,))
            }
            Some(mode) if is_inference_mode => {
                make.call1((class, is_inference_mode, mode.extract::<bool>()?))
            }
            Some(_) => Err(PyTypeError::new_err("a context can only stand in front of a function")),
            None => make.call1((class, is_inference_mode, default)),
        }
        .map(Bound::unbind)
    };
    let new = PyCFunction::new_closure(py, Some(c"__new__"), None, new)?;
    let namespace = PyDict::new(py);
    namespace.set_item("__module__", "torch2rust.autograd.grad_mode")?;
    namespace.set_item("__new__", new)?;
    Ok(py.get_type::<PyType>().call1((name, (base,), namespace))?.cast_into::<PyType>()?)
}

/// `context_decorator`.
fn decorate<'py>(setting: Setting, function: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let py = function.py();
    if !function.is_callable() {
        return Err(PyTypeError::new_err("a context can only stand in front of a function"));
    }
    if function.is_instance_of::<PyType>() {
        let message = c"Decorating classes is deprecated and will be disabled in future versions. You \
                        should only decorate functions or methods. To preserve the current behavior of \
                        class decoration, you can directly decorate the `__init__` method and nothing \
                        else.";
        PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyFutureWarning>(), message, 1)?;
        function.setattr("__init__", decorate(setting, &function.getattr("__init__")?)?)?;
        return Ok(function.clone());
    }
    let inspect = py.import("inspect")?;
    let is_generator = inspect.call_method1("isgeneratorfunction", (function,))?.extract()?;
    let decorated = Decorated { setting, function: function.clone().unbind(), is_generator };
    let decorated = Bound::new(py, decorated)?;
    py.import("functools")?.call_method1("update_wrapper", (decorated, function))
}

/// A function with a context around each call. It becomes a method in a class, like a function.
#[pyclass(name = "function", module = "torch2rust._C", frozen, dict, weakref)]
struct Decorated {
    setting: Setting,
    function: Py<PyAny>,
    is_generator: bool,
}

#[pymethods]
impl Decorated {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Object<'py>> {
        let function = self.function.bind(args.py());
        let result = self.setting.within(|| function.call(args, kwargs))?;
        if !self.is_generator {
            return Ok(result);
        }
        let generator = DecoratedGenerator { setting: self.setting, generator: result.unbind() };
        Ok(Bound::new(args.py(), generator)?.into_any())
    }

    fn __get__<'py>(
        slf: Bound<'py, Decorated>,
        object: Option<&Bound<'py, PyAny>>,
        _class: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Object<'py>> {
        match object {
            None => Ok(slf.into_any()),
            Some(object) => slf.py().import("types")?.getattr("MethodType")?.call1((slf, object)),
        }
    }

    fn __repr__(slf: &Bound<'_, Decorated>) -> PyResult<String> {
        Ok(slf.get().function.bind(slf.py()).repr()?.to_string())
    }

    /// Where `pickle` finds the function, as for a function of Python.
    fn __reduce__<'py>(slf: &Bound<'py, Decorated>) -> PyResult<Object<'py>> {
        slf.getattr("__qualname__")
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.function)
    }
}

/// A generator whose every step runs within a context (`_wrap_generator`).
#[pyclass(name = "generator", module = "torch2rust._C", frozen, weakref)]
struct DecoratedGenerator {
    setting: Setting,
    generator: Py<PyAny>,
}

impl DecoratedGenerator {
    fn step<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Object<'py>> {
        self.setting.within(|| self.generator.bind(py).call_method1(name, args))
    }
}

#[pymethods]
impl DecoratedGenerator {
    fn __iter__(slf: Bound<'_, DecoratedGenerator>) -> Bound<'_, DecoratedGenerator> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Object<'py>>> {
        match self.step(py, "__next__", &PyTuple::empty(py)) {
            Ok(value) => Ok(Some(value)),
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                // The value that the generator returns goes on with the exception.
                if error.value(py).getattr("value")?.is_none() { Ok(None) } else { Err(error) }
            }
            Err(error) => Err(error),
        }
    }

    fn send<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        self.step(value.py(), "send", &PyTuple::new(value.py(), [value])?)
    }

    #[pyo3(signature = (*args))]
    fn throw<'py>(&self, args: &Bound<'py, PyTuple>) -> PyResult<Object<'py>> {
        self.step(args.py(), "throw", args)
    }

    fn close<'py>(&self, py: Python<'py>) -> PyResult<Object<'py>> {
        self.step(py, "close", &PyTuple::empty(py))
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.generator)
    }
}

/// Changes the mode at once, and goes back at the end of a context.
#[pyclass(name = "set_grad_enabled", module = "torch2rust", frozen, dict)]
struct SetGradEnabled {
    #[pyo3(get)]
    mode: bool,
    #[pyo3(get)]
    prev: bool,
}

#[pymethods]
impl SetGradEnabled {
    #[new]
    fn new(mode: bool) -> SetGradEnabled {
        let prev = GradMode::is_enabled();
        GradMode::set_enabled(mode);
        SetGradEnabled { mode, prev }
    }

    fn __call__<'py>(&self, orig_func: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        GradMode::set_enabled(self.prev);
        decorate(Setting::GradMode(self.mode), orig_func)
    }

    fn clone(&self) -> Self {
        Self::new(self.mode)
    }
    fn __enter__(&self) {
        GradMode::set_enabled(self.mode);
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyTuple>) {
        GradMode::set_enabled(self.prev);
    }

    fn __repr__(&self) -> String {
        let mode = if self.mode { "True" } else { "False" };
        format!("torch.autograd.grad_mode.set_grad_enabled(mode={mode})")
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("no_grad", make_class(py, "no_grad", false, false)?)?;
    module.add("enable_grad", make_class(py, "enable_grad", false, true)?)?;
    module.add("inference_mode", make_class(py, "inference_mode", true, true)?)?;
    module.add_class::<SetGradEnabled>()
}
