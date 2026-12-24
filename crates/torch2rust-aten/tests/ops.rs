// SPDX-License-Identifier: BSD-3-Clause

//! Compares thousands of operator calls with the reference PyTorch: the size, stride, offset and type
//! of every result, whether it shares memory with an argument, the kind of the error, and on the CPU
//! also the elements. See `tests/parity/suites/aten_ops.py`.

mod common;

use common::boxed::{Arguments, IValue, call_boxed};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::str::FromStr;
use torch2rust_aten::Tensor;
use torch2rust_c10::{Device, Result, Scalar};
use torch2rust_parity::{Case, Suite};

/// The tests of `torch2rust-cpu` include this file to compare its kernels, and have their own version
/// of these two items.
#[allow(dead_code)]
fn register_backend() {
    common::reference::register();
}

#[allow(dead_code)]
const HAS_ALL_TYPES: bool = true;

/// Calls whose result differs from PyTorch on purpose, with the reason.
fn is_known_difference(family: &str, call: &Value, expected: &Value) -> bool {
    let (op, device) = (call["op"].as_str().unwrap(), call["device"].as_str().unwrap());
    let message = expected["message"].as_str().unwrap_or("");
    let argument = |name: &str, key: &str| call["args"][name][key].clone();
    // Which types a kernel has is a matter of the backend.
    if family == "computed" && crate::HAS_ALL_TYPES && message.contains(" not implemented for '") {
        return true;
    }
    match op {
        // Only without memory, the original does not add the bias in place, and so accepts one with
        // more dimensions than the product.
        "linear" => {
            let length = |value: Value| value.as_array().map_or(0, Vec::len);
            device == "meta" && length(argument("bias", "size")) > length(argument("input", "size"))
        }
        // The original fails to copy its result into an output that cannot be viewed as a matrix.
        "linear.out" | "matmul.out" => message.contains("must match the size of tensor b"),
        // Half precision can be stored, but not computed with.
        "uniform_" => argument("self", "dtype").as_str().is_some_and(|dtype| dtype.contains("16")),
        // C++ does not define this conversion for negative numbers. In one tensor, the original lets
        // some of them wrap and turns others into 0. `torch2rust-c10` lets all of them wrap.
        "to.dtype" | "copy_" | "copy_.default" | "copy" | "to.other" => {
            let is_float =
                |dtype: Value| dtype.as_str().is_some_and(|dtype| dtype.contains("float"));
            let to =
                [argument("dtype", "dtype"), argument("other", "dtype"), argument("self", "dtype")];
            (is_float(argument("self", "dtype")) || is_float(argument("src", "dtype")))
                && to.iter().any(|dtype| dtype == "uint8")
        }
        _ => false,
    }
}

fn number(value: Scalar) -> Value {
    match value {
        Scalar::Bool(value) => json!(value),
        Scalar::Long(value) => json!(value),
        Scalar::Double(value) if value.is_finite() => json!(value),
        Scalar::Double(value) => json!(value.to_string()),
        other => panic!("no operator returns {other:?}"),
    }
}

fn elements(tensor: &Tensor) -> Result<Vec<Value>> {
    torch2rust_aten::at_dispatch_stored_types!(tensor.dtype(), "elements", T => {
        Ok(tensor.try_to_vec::<T>()?.into_iter().map(|value| match value.into() {
            Scalar::Bool(value) => json!(i64::from(value)),
            other => number(other),
        }).collect())
    })
}

fn describe(result: &IValue, arguments: &Arguments, with_values: bool) -> Result<Value> {
    let tensor = match result {
        IValue::None => return Ok(json!({"value": null})),
        IValue::Scalar(value) => return Ok(json!({"value": number(*value)})),
        IValue::Tensor(tensor) => tensor,
    };
    let arguments = arguments.tensors.borrow();
    let alias = arguments.iter().find(|(_, argument)| argument.is_alias_of(tensor));
    let mut record = json!({
        "size": tensor.sizes().to_vec(),
        "stride": tensor.strides().to_vec(),
        "offset": tensor.storage_offset(),
        "dtype": tensor.dtype().name(),
        "alias": alias.map(|(name, _)| name),
        "is_same": arguments.iter().any(|(_, argument)| argument.is_same(tensor)),
    });
    if with_values {
        record["values"] = elements(tensor)?.into();
    }
    Ok(record)
}

/// `None` for an operator that is not in `selection.rs`.
fn run(call: &Value) -> Option<Value> {
    let name = call["op"].as_str().unwrap();
    let device = Device::from_str(call["device"].as_str().unwrap()).unwrap();
    let with_values = device.is_cpu() && call.get("without_values").is_none();
    torch2rust_aten::manual_seed(1).unwrap();
    let arguments = Arguments::new(&call["args"], device);
    let results = call_boxed(name, &arguments)
        .or_else(|| call_boxed(name.strip_suffix(".default").unwrap_or(name), &arguments))?;
    let described = results.and_then(|results| {
        results.iter().map(|result| describe(result, &arguments, with_values)).collect()
    });
    Some(match described {
        Ok::<Vec<Value>, _>(results) => json!({"results": results}),
        Err(error) => {
            json!({"error": error.kind().python_name(), "message": error.message()})
        }
    })
}

fn is_close(actual: &Value, expected: &Value, dtype: &str) -> bool {
    if actual == expected {
        return true;
    }
    let as_number = |value: &Value| value.as_f64().or_else(|| value.as_str()?.parse().ok());
    let (Some(a), Some(e)) = (as_number(actual), as_number(expected)) else { return false };
    let tolerance = match dtype {
        "float16" => 1e-3,
        "bfloat16" => 1e-2,
        "float32" => 1e-5,
        _ => 1e-9,
    };
    a == e || (a.is_nan() && e.is_nan()) || (a - e).abs() <= tolerance * e.abs().max(1.0)
}

fn has_mixed_types(call: &Value) -> bool {
    let mut dtypes = call["args"].as_object().unwrap().values().filter_map(|v| v.get("dtype"));
    dtypes.next().is_some_and(|first| dtypes.any(|dtype| dtype != first))
}

/// What differs, or `None`.
fn difference(call: &Value, actual: &Value, expected: &Value) -> Option<String> {
    if let Some(error) = expected.get("error") {
        return (actual.get("error") != Some(error)).then(|| "error".to_owned());
    }
    if actual.get("error").is_some() {
        return Some("unexpected error".to_owned());
    }
    // PyTorch lacks the shape function, so the reference ran on the CPU. There, arguments of another
    // type are converted first, which can give them other strides, and with them the result.
    let strides_depend_on_device = expected.get("ran_on").is_some() && has_mixed_types(call);
    let list = |value: &Value| value["results"].as_array().cloned().unwrap_or_default();
    let (actual, expected) = (list(actual), list(expected));
    if actual.len() != expected.len() {
        return Some("number of results".to_owned());
    }
    for (a, e) in actual.iter().zip(&expected) {
        if let Some(value) = e.get("value") {
            if !is_close(&a["value"], value, "float32") {
                return Some("value".to_owned());
            }
            continue;
        }
        let mut keys = vec!["size", "offset", "dtype", "alias", "is_same"];
        if !strides_depend_on_device {
            keys.push("stride");
        }
        if let Some(key) = keys.into_iter().find(|key| a[key] != e[key]) {
            return Some(key.to_owned());
        }
        if let (Some(Value::Array(a_values)), Some(Value::Array(e_values))) =
            (a.get("values"), e.get("values"))
        {
            // A computation is as exact as its least exact argument.
            let has_float32 = call["args"].to_string().contains("float32");
            let dtype = e["dtype"].as_str().unwrap();
            let dtype = if dtype == "float64" && has_float32 { "float32" } else { dtype };
            let mut pairs = a_values.iter().zip(e_values);
            if a_values.len() != e_values.len() || !pairs.all(|(a, e)| is_close(a, e, dtype)) {
                return Some("values".to_owned());
            }
        }
    }
    None
}

fn compare(case: &Case) {
    crate::register_backend();
    let calls = case.args["calls"].as_array().unwrap();
    let expected: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
    assert_eq!(calls.len(), expected.len());
    let mut wrong: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    let (mut skipped, mut failed) = (0, 0);
    for (call, expected) in calls.iter().zip(&expected) {
        if expected.get("skipped").is_some() || is_known_difference(&case.name, call, expected) {
            skipped += 1;
            continue;
        }
        let Some(actual) = run(call) else {
            // The suite finds the variants by itself, and so also those that nobody selected.
            assert_eq!(case.name, "variants", "there is no operator {}", call["op"]);
            skipped += 1;
            continue;
        };
        // Half precision can be stored, but not computed with.
        if !crate::HAS_ALL_TYPES
            && actual["error"] == "NotImplementedError"
            && call["args"].to_string().contains("float16")
        {
            skipped += 1;
            continue;
        }
        if let Some(what) = difference(call, &actual, expected) {
            failed += 1;
            let key = (call["op"].as_str().unwrap().to_owned(), what);
            wrong
                .entry(key)
                .or_default()
                .push(format!("    {call}\n      got      {actual}\n      expected {expected}"));
        }
    }
    println!("{}: {} calls, {skipped} skipped, {failed} wrong", case.name, calls.len());
    if !wrong.is_empty() {
        let mut text = String::new();
        for ((op, what), examples) in &wrong {
            text += &format!("  {op}: {what} ({} calls)\n{}\n", examples.len(), examples[0]);
        }
        panic!("{failed} of {} calls in {} differ:\n{text}", calls.len(), case.name);
    }
}

/// One test for each family, so that they run at the same time and fail one by one.
macro_rules! families {
    ($($name:ident)*) => {
        $(#[test]
        fn $name() {
            let suite = Suite::load("aten_ops");
            compare(suite.cases.iter().find(|case| case.name == stringify!($name)).unwrap());
        })*

        #[test]
        fn every_family_has_a_test() {
            let names = [$(stringify!($name)),*];
            let suite = Suite::load("aten_ops");
            assert!(suite.cases.iter().all(|case| names.contains(&case.name.as_str())));
        }
    };
}

families! {
    binary unary clamps ternary reductions matrices einsums views concatenations indexing softmaxes
    losses sorting factories conversions backwards others
    overlaps variants computed
}
