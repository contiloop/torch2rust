// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/utils/invalid_arguments.h (missing: colours, which argument has the wrong type)
//   partial torch/csrc/utils/invalid_arguments.cpp (missing: colours, which argument has the wrong type)

//! The message for a call that fits none of several signatures.

use crate::utils::python_arg_parser::{CallArguments, type_name};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

/// The type of an argument, with those of its items for a tuple or a list.
fn describe(object: &Bound<'_, PyAny>) -> String {
    let names =
        |items: Vec<Bound<'_, PyAny>>| items.iter().map(type_name).collect::<Vec<_>>().join(", ");
    if let Ok(tuple) = object.cast::<PyTuple>() {
        let comma = if tuple.len() == 1 { "," } else { "" };
        format!("tuple of ({}{comma})", names(tuple.iter().collect()))
    } else if let Ok(list) = object.cast::<PyList>() {
        format!("list of [{}]", names(list.iter().collect()))
    } else {
        type_name(object)
    }
}

/// `options` are the signatures without the name of the function.
pub fn format_invalid_args(call: &CallArguments, function: &str, options: &[String]) -> String {
    let mut given: Vec<String> = call.positional().map(|object| describe(&object)).collect();
    given.extend(call.keywords().map(|(name, object)| format!("{name}={}", describe(&object))));
    let given = given.join(", ");
    let head = format!("{function} received an invalid combination of arguments - got ({given})");
    match options {
        [only] => format!("{head}, but expected {only}"),
        _ => {
            let list: String = options.iter().map(|option| format!(" * {option}\n")).collect();
            format!("{head}, but expected one of:\n{list}")
        }
    }
}
