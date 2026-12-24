// SPDX-License-Identifier: BSD-3-Clause

//! Calls whose arguments come as a tuple and a dictionary, as Python passes them to constructors.

use crate::utils::python_arg_parser::{CallArguments, LazyParser, PythonArgs, RawObject};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use smallvec::SmallVec;

/// Parses the arguments and hands them to the function.
pub fn parse_tuple<'py, T>(
    parser: &LazyParser,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
    then: impl FnOnce(&PythonArgs<'_, 'py>) -> PyResult<T>,
) -> PyResult<T> {
    let py = args.py();
    let positional: SmallVec<[RawObject; 8]> =
        args.iter_borrowed().map(|object| object.as_ptr()).collect();
    let (names, values) = match kwargs {
        Some(kwargs) => {
            let (names, values): (Vec<_>, Vec<_>) = kwargs.iter().unzip();
            (Some(PyTuple::new(py, names)?), values)
        }
        None => (None, Vec::new()),
    };
    let keywords: SmallVec<[RawObject; 8]> = values.iter().map(Bound::as_ptr).collect();
    // SAFETY: the tuple, which the caller holds, and `values` own the objects while the call lasts.
    let call = unsafe { CallArguments::new(py, &positional, &keywords, names.as_ref()) };
    then(&parser.get(py).parse(None, call)?)
}
