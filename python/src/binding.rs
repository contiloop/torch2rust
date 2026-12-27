// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced torch/csrc/utils/pycfunction_helpers.h

//! Functions as Python calls them.
//!
//! A [`Binding`] has the signatures of a function and the code that runs once the arguments are parsed.
//! Python calls it through a small function of its own, which the macro [`binding!`] makes, because the
//! interface of Python has no place for data next to the pointer of a method.

use crate::exceptions::{from_panic, without_gil};
use crate::utils::disable_torch_function::handle_torch_function;
use crate::utils::python_arg_parser::{CallArguments, LazyParser, PythonArgs, RawObject, Texts};
use crate::utils::wrap_outputs::{IntoObject, ReturnType};
use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyTuple, PyType};
use std::ffi::{CStr, CString, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::null_mut;
use torch2rust::Result;

pub type Object<'py> = Bound<'py, PyAny>;

/// The code of a function: it takes the parsed arguments.
pub type Run = for<'a, 'py> fn(&PythonArgs<'a, 'py>) -> PyResult<Object<'py>>;

/// The code of a method that takes any arguments, such as `Module.__call__`.
pub type RunAny =
    for<'a, 'py> fn(&Bound<'py, PyAny>, CallArguments<'a, 'py>) -> PyResult<Object<'py>>;

/// The two kinds of code.
pub enum Code {
    Parsed(Run),
    Any(RunAny),
}

/// How Python calls a function with an array of arguments (`METH_FASTCALL | METH_KEYWORDS`).
pub type Entry =
    unsafe extern "C" fn(RawObject, *const RawObject, ffi::Py_ssize_t, RawObject) -> RawObject;

/// Where a function is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// A method of tensors.
    Tensor,
    /// `torch`.
    Torch,
    /// `torch._C._nn`.
    Nn,
    /// `torch._C._linalg`.
    Linalg,
    Fft,
    Special,
    /// A method of another class, such as `Module`.
    Class,
}

pub struct Binding {
    pub place: Place,
    pub name: &'static CStr,
    parser: LazyParser,
    code: Code,
    entry: Entry,
    /// What `help` says, for those that are not generated.
    text: &'static str,
    /// The function or the method of the class, for `__torch_function__`.
    object: PyOnceLock<Py<PyAny>>,
}

/// Makes a `&'static Binding` from the place, the name, the signatures and the code. A function can stand
/// for the signature, if its defaults come from elsewhere. `any` before the code says that it takes all
/// arguments as they are. A text for `help` can follow.
macro_rules! binding {
    ($place:ident, $name:literal, [$($signature:literal),+ $(,)?], any $run:path $(, $text:literal)?) => {
        $crate::binding::binding!(
            @new $place, $name, $crate::utils::python_arg_parser::Texts::Constant(&[$($signature),+]),
            $crate::binding::Code::Any($run), concat!($($text)?)
        )
    };
    ($place:ident, $name:literal, [$($signature:literal),+ $(,)?], $run:path $(, $text:literal)?) => {
        $crate::binding::binding!(
            @new $place, $name, $crate::utils::python_arg_parser::Texts::Constant(&[$($signature),+]),
            $crate::binding::Code::Parsed($run), concat!($($text)?)
        )
    };
    ($place:ident, $name:literal, $signature:expr, $run:expr, $text:expr) => {
        $crate::binding::binding!(
            @new $place, $name, $crate::utils::python_arg_parser::Texts::Made($signature),
            $crate::binding::Code::Parsed($run), $text
        )
    };
    (@new $place:ident, $name:literal, $texts:expr, $code:expr, $text:expr) => {{
        static BINDING: $crate::binding::Binding = $crate::binding::Binding::new(
            $crate::binding::Place::$place, $name, $texts, $code, entry, $text,
        );
        unsafe extern "C" fn entry(
            slf: $crate::utils::python_arg_parser::RawObject,
            args: *const $crate::utils::python_arg_parser::RawObject,
            nargs: ::pyo3::ffi::Py_ssize_t,
            names: $crate::utils::python_arg_parser::RawObject,
        ) -> $crate::utils::python_arg_parser::RawObject {
            // SAFETY: Python calls this function by its rules, which are those of `call`.
            unsafe { BINDING.call(slf, args, nargs, names) }
        }
        &BINDING
    }};
}
pub(crate) use binding;

/// Runs a function that Python calls. An error becomes the exception of the thread, and a panic one too.
///
/// # Safety
///
/// The thread has the lock of the interpreter.
#[inline]
pub unsafe fn guarded<'py, T>(failure: T, run: impl FnOnce(Python<'py>) -> PyResult<T>) -> T {
    // SAFETY: the caller guarantees it.
    let py = unsafe { Python::assume_attached() };
    let error = match catch_unwind(AssertUnwindSafe(|| run(py))) {
        Ok(Ok(value)) => return value,
        Ok(Err(error)) => error,
        Err(panic) => from_panic(panic),
    };
    error.restore(py);
    failure
}

/// The array of arguments that Python passes. Without arguments the pointer may be null.
///
/// # Safety
///
/// `pointer` is null, or there are `len` pointers that live for `'a`.
unsafe fn slice<'a>(pointer: *const RawObject, len: usize) -> &'a [RawObject] {
    if len == 0 {
        return &[];
    }
    // SAFETY: the caller guarantees it, and Python passes no null with a positive length.
    unsafe { std::slice::from_raw_parts(pointer, len) }
}

impl Binding {
    pub const fn new(
        place: Place,
        name: &'static CStr,
        signatures: Texts,
        code: Code,
        entry: Entry,
        text: &'static str,
    ) -> Binding {
        let parser = LazyParser::from_texts(signatures);
        let object = PyOnceLock::new();
        Binding { place, name, parser, code, entry, text, object }
    }

    /// The name without the bytes of C.
    pub fn name(&self) -> &'static str {
        self.name.to_str().unwrap_or_default()
    }

    /// # Safety
    ///
    /// The arguments are those that Python passes to a function with the flags of [`Entry`]. For a method,
    /// `slf` is an object of its class.
    pub unsafe fn call(
        &self,
        slf: RawObject,
        args: *const RawObject,
        nargs: ffi::Py_ssize_t,
        names: RawObject,
    ) -> RawObject {
        // SAFETY: Python calls functions with its lock.
        unsafe {
            guarded(null_mut(), |py| {
                let nargs = nargs as usize;
                let names = Bound::from_borrowed_ptr_or_opt(py, names);
                let names = names.map(|names| names.cast_into_unchecked::<PyTuple>());
                let count = names.as_ref().map_or(0, |names| names.len());
                let positional = slice(args, nargs);
                let keywords = if count == 0 { &[] } else { slice(args.add(nargs), count) };
                let call = CallArguments::new(py, positional, keywords, names.as_ref());
                let is_method = matches!(self.place, Place::Tensor | Place::Class);
                let self_ = is_method.then(|| Borrowed::from_ptr(py, slf));
                self.invoke(self_.as_deref(), call).map(Bound::into_ptr)
            })
        }
    }

    #[inline]
    pub fn invoke<'py>(
        &self,
        self_: Option<&Bound<'py, PyAny>>,
        call: CallArguments<'_, 'py>,
    ) -> PyResult<Object<'py>> {
        let py = call.py();
        let run = match (&self.code, self_) {
            (Code::Parsed(run), _) => run,
            (Code::Any(run), Some(self_)) => return run(self_, call),
            (Code::Any(_), None) => return Err(PyTypeError::new_err("a method needs its object")),
        };
        let tensor = self_.filter(|_| self.place == Place::Tensor);
        let mut r = self.parser.get(py).parse(tensor, call)?;
        r.self_ = self_;
        if !r.overloaded.is_empty() {
            return handle_torch_function(self.object(py)?, self_, &call, &r.overloaded);
        }
        run(&r)
    }

    /// Calls a method or a function from Rust with arguments that have no names.
    pub fn call_with<'py>(
        &self,
        py: Python<'py>,
        self_: Option<&Bound<'py, PyAny>>,
        args: &[&Bound<'py, PyAny>],
    ) -> PyResult<Object<'py>> {
        let pointers: smallvec::SmallVec<[RawObject; 4]> =
            args.iter().map(|object| object.as_ptr()).collect();
        // SAFETY: `args` holds the objects during the call.
        self.invoke(self_, unsafe { CallArguments::new(py, &pointers, &[], None) })
    }

    /// The definition for Python, which needs it as long as the program runs.
    fn definition(&self) -> *mut ffi::PyMethodDef {
        let documentation = match self.place {
            Place::Class => self.parser.text_signature() + "\n--\n\n" + self.text,
            _ if self.text.is_empty() => self.parser.documentation(),
            _ => format!("{}\n\n{}", self.parser.documentation(), self.text),
        };
        let documentation = CString::new(documentation).unwrap_or_default();
        Box::into_raw(Box::new(ffi::PyMethodDef {
            ml_name: self.name.as_ptr(),
            ml_meth: ffi::PyMethodDefPointer { PyCFunctionFastWithKeywords: self.entry },
            ml_flags: ffi::METH_FASTCALL | ffi::METH_KEYWORDS,
            ml_doc: documentation.into_raw(),
        }))
    }

    /// Adds the method to a class.
    pub fn add_to_class(&self, class: &Bound<'_, PyType>) -> PyResult<()> {
        let py = class.py();
        // SAFETY: the class and the definition are valid, and the result is a new reference or an error.
        let method = unsafe {
            let method = ffi::PyDescr_NewMethod(class.as_type_ptr(), self.definition());
            Bound::from_owned_ptr_or_err(py, method)?
        };
        class.setattr(self.name(), &method)?;
        let _ = self.object.set(py, method.unbind());
        Ok(())
    }

    /// Makes the function for a module.
    pub fn function<'py>(&self, py: Python<'py>, module: &str) -> PyResult<Object<'py>> {
        let module = pyo3::types::PyString::new(py, module);
        // SAFETY: the definition is valid, and the result is a new reference or an error.
        let function = unsafe {
            let function = ffi::PyCFunction_NewEx(self.definition(), null_mut(), module.as_ptr());
            Bound::from_owned_ptr_or_err(py, function)?
        };
        let _ = self.object.set(py, function.clone().unbind());
        Ok(function)
    }

    fn object<'py>(&self, py: Python<'py>) -> PyResult<&Bound<'py, PyAny>> {
        let object = self.object.get(py).map(|object| object.bind(py));
        object.ok_or_else(|| PyTypeError::new_err("the function is not in Python"))
    }
}

impl<'py> PythonArgs<'_, 'py> {
    /// Runs an operator and hands its result to Python.
    #[inline]
    pub fn call<T: IntoObject + Send>(
        &self,
        run: impl FnOnce() -> Result<T> + Send,
    ) -> PyResult<Object<'py>> {
        without_gil(self.py(), run)?.into_object(self.py())
    }

    /// Like [`PythonArgs::call`], for an operator whose results have names.
    pub fn call_named<T: IntoObject + Send>(
        &self,
        ty: &ReturnType,
        run: impl FnOnce() -> Result<T> + Send,
    ) -> PyResult<Object<'py>> {
        ty.wrap(without_gil(self.py(), run)?.into_object(self.py())?)
    }
}

/// `TypeError_to_NotImplemented_`: an operator such as `+` that does not know the type of the other
/// side leaves the decision to it.
pub fn not_implemented_for_type_error<'py>(
    py: Python<'py>,
    result: PyResult<Object<'py>>,
) -> PyResult<Object<'py>> {
    match result {
        Err(error) if error.is_instance_of::<PyTypeError>(py) => {
            Ok(py.NotImplemented().into_bound(py))
        }
        other => other,
    }
}

/// The result of a function that Python calls with a number as the sign of an error.
pub const FAILED: c_int = -1;
