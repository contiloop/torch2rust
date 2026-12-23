// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torchgen/api/cpp.py (missing: valuetype_type, argumenttype_type, argument_type, returntype_type, return_type, returns_type, default_expr, argument, arguments)

//! The names that the C++ interface gives to functions and results. Formulas in
//! `derivatives.yaml` use them. The types of the C++ interface have no counterpart here; see
//! [`crate::rust::types`] for those of Rust.

use crate::torchgen::model::{FunctionSchema, NativeFunction};

/// The name of a function without its overload, as in `add_out` for `add.out`.
pub fn name(func: &FunctionSchema) -> String {
    let name = func.name.name.to_string();
    if func.is_out_fn() { name + "_out" } else { name }
}

/// The names of the results. They must not collide with those of the arguments.
pub fn return_names(f: &NativeFunction) -> Vec<String> {
    let name = |(i, r): (usize, &crate::torchgen::model::Return)| {
        if f.func.name.name.inplace {
            return "self".to_owned();
        }
        if f.func.is_out_fn() {
            return f.func.arguments.out[i].name.clone();
        }
        match &r.name {
            Some(name) if f.func.schema_order_arguments().any(|a| a.name == *name) => {
                format!("{name}_return")
            }
            Some(name) => name.clone(),
            None if f.func.returns.len() == 1 => "result".to_owned(),
            None => format!("result{i}"),
        }
    };
    f.func.returns.iter().enumerate().map(name).collect()
}
