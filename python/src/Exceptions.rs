// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/Exceptions.h (missing: the errors of torch.distributed)
//   partial torch/csrc/Exceptions.cpp (missing: the errors of torch.distributed)

//! Errors on their way from Rust to Python and back. This is the only place where a kind of error
//! becomes an exception.

use pyo3::create_exception;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyUserWarning};
use pyo3::prelude::*;
use pyo3::types::PyType;
use std::any::Any;
use std::collections::HashMap;
use std::ffi::CString;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError};
use torch2rust_c10::{Error, ErrorKind, Result, torch_error};

create_exception!(
    torch2rust._C,
    _LinAlgError,
    PyRuntimeError,
    "A linear algebra operation failed, for example because a matrix was singular."
);

create_exception!(torch2rust, AcceleratorError, PyRuntimeError, "A device operation failed");

create_exception!(
    torch2rust,
    OutOfMemoryError,
    PyRuntimeError,
    "Raised when a device is out of memory"
);

/// Exceptions of Python that travel through Rust code, for example from a hook through `backward`. An
/// [`Error`] has only a message, so it has the number of the exception.
static TRAVELLING: Mutex<Option<(u64, HashMap<u64, PyErr>)>> = Mutex::new(None);

const TRAVELLER: &str = "an exception of Python with the number ";

/// Wraps an exception for the way through Rust.
pub fn from_python(error: PyErr) -> Error {
    let mut travelling = TRAVELLING.lock().unwrap_or_else(PoisonError::into_inner);
    let (next, errors) = travelling.get_or_insert_default();
    *next += 1;
    errors.insert(*next, error);
    torch_error!(Runtime, "{TRAVELLER}{next}")
}

fn traveller(error: &Error) -> Option<PyErr> {
    let number = error.message().strip_prefix(TRAVELLER)?.parse().ok()?;
    let mut travelling = TRAVELLING.lock().unwrap_or_else(PoisonError::into_inner);
    travelling.as_mut()?.1.remove(&number)
}

/// The exception for an error. Its class is the one that [`ErrorKind::python_name`] names.
#[cold]
pub fn to_python(error: Error) -> PyErr {
    if let Some(original) = traveller(&error) {
        return original;
    }
    let message = error.message().to_owned();
    if error.is_not_found() {
        return PyFileNotFoundError::new_err(message);
    }
    Python::attach(|py| match exception_class(py, error.kind()) {
        Ok(class) => PyErr::from_type(class, message),
        Err(error) => error,
    })
}

fn exception_class(py: Python<'_>, kind: ErrorKind) -> PyResult<Bound<'_, PyType>> {
    if kind == ErrorKind::Accelerator {
        return Ok(py.get_type::<AcceleratorError>());
    }
    let name = kind.python_name();
    let (module, name) = name.rsplit_once('.').unwrap_or(("builtins", name));
    Ok(py.import(module)?.getattr(name)?.cast_into()?)
}

/// The exception for a panic, which is a mistake in torch2rust and never the user's fault.
#[cold]
pub fn from_panic(panic: Box<dyn Any + Send>) -> PyErr {
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("unknown panic");
    PyRuntimeError::new_err(format!("internal error of torch2rust: {message}"))
}

/// `?` for errors of torch2rust in functions that return exceptions.
pub trait OrRaise<T> {
    fn or_raise(self) -> PyResult<T>;
}

impl<T> OrRaise<T> for Result<T> {
    #[inline]
    fn or_raise(self) -> PyResult<T> {
        self.map_err(to_python)
    }
}

/// Runs something that computes, waits or takes a lock of torch2rust. Other threads of Python can run
/// meanwhile, and a panic becomes an exception.
///
/// Every call of an operator goes through here. A thread must not wait for one of our locks while it
/// has that of the interpreter, because the owner of our lock may need the interpreter to go on.
#[inline]
pub fn without_gil<T: Send>(py: Python<'_>, run: impl FnOnce() -> Result<T> + Send) -> PyResult<T> {
    let _trace = if torch2rust_autograd::anomaly_mode::is_anomaly_enabled() {
        let stack =
            py.import("traceback")?.call_method0("format_stack")?.extract::<Vec<String>>()?;
        Some(torch2rust_autograd::anomaly_mode::forward_trace(stack.concat()))
    } else {
        None
    };
    let (result, pending) =
        detached(py, || torch2rust_c10::warnings::collect(|| catch_unwind(AssertUnwindSafe(run))));
    for warning in pending.into_iter().filter_map(torch2rust_c10::warnings::Pending::commit) {
        let issued = match warning.category {
            torch2rust::WarningCategory::UserWarning => warn(py, &warning.message),
            torch2rust::WarningCategory::DeprecationWarning => PyErr::warn(
                py,
                &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
                &CString::new(warning.message)?,
                1,
            ),
        };
        // Preserve the original failure if a filter also raised an exception.
        if matches!(result, Ok(Ok(_))) {
            issued?;
        }
    }
    match result {
        Ok(result) => result.map_err(to_python),
        Err(panic) => Err(from_panic(panic)),
    }
}

/// Gives up the lock of the interpreter for something that may take a lock of torch2rust. A copy of the
/// process, such as a worker of a `DataLoader`, is only made while no thread is in here, because it would
/// have the locks but not the thread that releases them.
#[inline]
pub fn detached<T: Send>(py: Python<'_>, run: impl FnOnce() -> T + Send) -> T {
    py.detach(|| {
        let _inside = torch2rust_c10::fork::enter();
        run()
    })
}

/// Calls Python from inside of [`detached`]. `None` means that the program ends, and there is no Python
/// left to call.
pub fn call_python<T>(run: impl FnOnce(Python<'_>) -> T) -> Option<T> {
    torch2rust_c10::fork::outside(|| Python::try_attach(run))
}

/// `TORCH_WARN`: a `UserWarning` at the place in the user's program.
pub fn warn(py: Python<'_>, message: &str) -> PyResult<()> {
    let message = CString::new(message)?;
    PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, 1)
}
