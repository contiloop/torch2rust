// SPDX-License-Identifier: BSD-3-Clause

//! The calls of the suites for `mps`, for another GPU.

use serde_json::Value;
use torch2rust_parity::Case;

/// The same calls, with `cuda` where an argument names the device `mps`.
pub fn on_cuda(case: &Case) -> Case {
    let mut case = case.clone();
    rename(&mut case.args["calls"]);
    case
}

fn rename(value: &mut Value) {
    match value {
        Value::Object(fields) if fields.len() == 1 && fields.contains_key("device") => {
            if fields["device"] == "mps" {
                fields["device"] = "cuda".into();
            }
        }
        Value::Object(fields) => fields.values_mut().for_each(rename),
        Value::Array(items) => items.iter_mut().for_each(rename),
        _ => {}
    }
}
