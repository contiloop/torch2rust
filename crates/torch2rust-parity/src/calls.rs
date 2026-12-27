// SPDX-License-Identifier: BSD-3-Clause

//! Makes the operator calls of a suite such as `aten_ops` and compares the results with those of
//! PyTorch.

use crate::Case;
use crate::boxed::{Arguments, IValue, call_boxed};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::{PoisonError, RwLock};
use torch2rust_aten::Tensor;
use torch2rust_c10::{Device, Result, Scalar};

/// How a test makes the calls and what it accepts.
pub trait Setting {
    /// Where the tensors of the call are.
    fn device(&self, call: &Value) -> Device {
        Device::from_str(call["device"].as_str().unwrap()).unwrap()
    }

    /// Calls the operator with this name. `None` if there is none.
    fn call(&self, name: &str, arguments: &Arguments) -> Option<Result<Vec<IValue>>> {
        call_operator(name, arguments)
    }

    /// Choose the same representative for non-unique factors before comparing every element.
    fn align_factors(&self, _call: &Value, _actual: &mut Value, _expected: &Value) {}

    /// Whether the result differs from PyTorch on purpose. Every case needs its reason in the code.
    fn is_known_difference(&self, family: &str, call: &Value, expected: &Value) -> bool;

    /// Like [`Setting::is_known_difference`], when it depends on what this side returned.
    fn accepts(&self, _call: &Value, _actual: &Value, _expected: &Value) -> bool {
        false
    }

    /// Why a call is not compared, for those who read the output of a test on an NVIDIA GPU.
    fn reason(&self, _call: &Value, _actual: Option<&Value>, _expected: &Value) -> &'static str {
        "a known difference"
    }

    /// Waits until the device has done everything. It may report an error of the call only then.
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    /// Whether the strides must be those of PyTorch.
    fn compares_strides(&self, call: &Value, expected: &Value) -> bool {
        // PyTorch lacks the shape function, so the reference ran on the CPU. There, arguments of
        // another type are converted first, which can give them other strides, and with them the
        // result.
        !(expected.get("ran_on").is_some() && has_mixed_types(call)) && has_defined_strides(call)
    }

    /// Optional independent arithmetic proof after a values-only mismatch.
    fn verified_values(
        &self,
        _call: &Value,
        _dtype: &str,
        _actual: &[Value],
        _expected: &[Value],
    ) -> bool {
        false
    }

    /// How far an element of the type may be from that of PyTorch, which is `expected`.
    fn tolerance(&self, _call: &Value, dtype: &str, expected: f64) -> f64 {
        cpu_tolerance(dtype, expected)
    }
}

/// Whether the elements of a tensor follow each other row by row.
fn is_contiguous(tensor: &Value) -> bool {
    follow_each_other(tensor, false)
}

/// Whether they do so with the channels as the last dimension. PyTorch has other kernels of batch norm for that.
fn has_channels_last(tensor: &Value) -> bool {
    follow_each_other(tensor, true)
}

fn follow_each_other(tensor: &Value, moves_channels: bool) -> bool {
    let numbers = |key: &str| tensor[key].as_array().unwrap().clone();
    let mut dims: Vec<(Value, Value)> =
        numbers("size").into_iter().zip(numbers("stride")).collect();
    if moves_channels && dims.len() > 1 {
        let channels = dims.remove(1);
        dims.push(channels);
    }
    let mut step = 1;
    dims.iter().rev().all(|(size, stride)| {
        let is_next = *size == 1 || *stride == step;
        step *= size.as_i64().unwrap();
        is_next
    })
}

/// The strides of a result. With groups, the original puts the results of several convolutions together,
/// each with a memory format that it guesses. The strides of a dimension with one element can tell, and
/// they mean nothing.
fn strides(call: &Value, result: &Value) -> Vec<Value> {
    let has_groups = call["args"]["groups"].as_i64().is_some_and(|groups| groups != 1);
    let dims = result["size"].as_array().unwrap().iter().zip(result["stride"].as_array().unwrap());
    dims.map(|(size, stride)| if has_groups && *size == 1 { json!(0) } else { stride.clone() })
        .collect()
}

/// Whether the results should have the strides of PyTorch. The gradients of `_convolution_double_backward`
/// come from transposed convolutions there, and are transposed views.
pub fn has_defined_strides(call: &Value) -> bool {
    call["op"] != "_convolution_double_backward"
}

/// Calls of a batch norm whose result is wrong in PyTorch 2.12.1. Its other ways to compute the same give
/// what torch2rust returns.
pub fn is_wrong_batch_norm(call: &Value) -> bool {
    let args = &call["args"];
    match call["op"].as_str().unwrap() {
        // In training, an input with gaps gets the numbers that `save_mean` held before as its mean. One
        // with the channels last is written in that order, whatever the strides of the output are.
        "native_batch_norm.out" => {
            let input = &args["input"];
            !is_contiguous(input) && (args["training"] == true || has_channels_last(input))
        }
        // The kernel for channels last reads the weight as if its elements were neighbours.
        "native_batch_norm_backward" => {
            args["weight"]["stride"][0].as_i64().is_some_and(|stride| stride > 1)
                && has_channels_last(&args["input"])
                && has_channels_last(&args["grad_out"])
        }
        _ => false,
    }
}

/// Whether a convolution refuses tensors of different types that PyTorch takes. There it depends on the
/// path: one with a dilation takes any bias, and a backward pass any weight if only the gradient of the
/// bias is wanted.
pub fn refuses_mixed_convolution(call: &Value, actual: &Value) -> bool {
    call["op"].as_str().unwrap().contains("conv")
        && actual["error"] == "RuntimeError"
        && has_mixed_types(call)
}

/// Whether the original multiplies the minus infinity of a causal mask by a scale that is not positive.
///
/// Its kernel for the CPU first hides the places after the own one and then applies the scale, so a scale
/// of 0 or below makes every row NaN. `_scaled_dot_product_attention_math`, which it uses for the same call
/// with three dimensions, applies the scale first. The suite has these calls for both, and here both
/// compute what the latter does.
pub fn gives_nan_for_a_causal_mask(call: &Value) -> bool {
    let args = &call["args"];
    call["op"].as_str().unwrap() != "_scaled_dot_product_attention_math"
        && args["is_causal"] == true
        && args["scale"].as_f64().is_some_and(|scale| scale <= 0.0)
}

/// The calls of `aten_ops` on the CPU and on tensors without memory.
pub struct AtenOps {
    /// Whether the kernels compute with every type, as those of [`crate::reference`] do. Those of
    /// PyTorch accept a different set for each operator.
    pub has_all_types: bool,
}

impl Setting for AtenOps {
    fn is_known_difference(&self, family: &str, call: &Value, expected: &Value) -> bool {
        let (op, device) = (call["op"].as_str().unwrap(), call["device"].as_str().unwrap());
        let message = expected["message"].as_str().unwrap_or("");
        let argument = |name: &str, key: &str| call["args"][name][key].clone();
        // Which types a kernel has is a matter of the backend.
        let needs_types = ["computed", "normalizations", "attentions"].contains(&family);
        let is_type = message.contains(" not implemented for '")
            || message.starts_with("expected scalar type");
        if needs_types && self.has_all_types && is_type {
            return true;
        }
        if gives_nan_for_a_causal_mask(call) {
            return true;
        }
        if is_wrong_batch_norm(call) {
            return true;
        }
        match op {
            // Only without memory, the original does not add the bias in place, and so accepts one with
            // more dimensions than the product.
            "linear" => {
                let length = |value: Value| value.as_array().map_or(0, Vec::len);
                device == "meta"
                    && length(argument("bias", "size")) > length(argument("input", "size"))
            }
            // The original fails to copy its result into an output that cannot be viewed as a matrix.
            "linear.out" | "matmul.out" => message.contains("must match the size of tensor b"),
            // C++ does not define this conversion for negative numbers. In one tensor, the original lets
            // some of them wrap and turns others into 0. `torch2rust-c10` lets all of them wrap.
            "to.dtype" | "copy_" | "copy_.default" | "copy" | "to.other" => {
                let is_float =
                    |dtype: Value| dtype.as_str().is_some_and(|dtype| dtype.contains("float"));
                let to = [
                    argument("dtype", "dtype"),
                    argument("other", "dtype"),
                    argument("self", "dtype"),
                ];
                let input = if op.starts_with("copy") { "src" } else { "self" };
                let in_range = argument(input, "value").as_array().is_some_and(|values| {
                    values.iter().all(|v| v.as_f64().is_some_and(|x| (0.0..=255.0).contains(&x)))
                });
                is_float(argument(input, "dtype"))
                    && to.iter().any(|dtype| dtype == "uint8")
                    && !in_range
            }
            _ => false,
        }
    }

    fn accepts(&self, call: &Value, actual: &Value, _expected: &Value) -> bool {
        refuses_mixed_convolution(call, actual)
    }
}

/// Defines a test for each family of calls in `aten_ops`, so that they run at the same time and fail
/// one by one. The first argument registers the backend, and the second is the [`AtenOps`].
#[macro_export]
macro_rules! aten_ops_tests {
    ($register:expr, $setting:expr) => {
        $crate::suite_cases! { aten, $crate::aten_ops_tests, @families $register, $setting, variants computed }
    };
    (@families $register:expr, $setting:expr, $($name:ident)*) => {
        $(#[test]
        fn $name() {
            $register();
            let suite = $crate::Suite::load("aten_ops");
            let case = suite.cases.iter().find(|case| case.name == stringify!($name)).unwrap();
            $crate::calls::compare(case, &$setting);
        })*

        #[test]
        fn every_family_has_a_test() {
            let names = [$(stringify!($name)),*];
            let suite = $crate::Suite::load("aten_ops");
            assert!(suite.cases.iter().all(|case| names.contains(&case.name.as_str())));
        }
    };
}

fn number(value: Scalar) -> Value {
    match value {
        Scalar::Bool(value) => json!(value),
        Scalar::Long(value) => json!(value),
        // describe() converts integer tensors to int64 before serializing them.
        Scalar::UInt64(value) => json!(value as i64),
        Scalar::Double(value) if value.is_finite() => json!(value),
        Scalar::Double(value) => json!(value.to_string()),
        other => panic!("no operator returns {other:?}"),
    }
}

fn elements(tensor: &Tensor) -> Result<Vec<Value>> {
    if tensor.is_complex() {
        let resolved = tensor.try_clone()?;
        return elements(&torch2rust_aten::ops::view_as_real::call(&resolved)?);
    }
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
        // The suite does not say which tensor of a list it is.
        "alias": alias.map(|(name, _)| name.split('.').next()),
        "is_same": arguments.iter().any(|(_, argument)| argument.is_same(tensor)),
    });
    if with_values {
        record["values"] = elements(tensor)?.into();
    }
    Ok(record)
}

/// Calls the operator that PyTorch calls by this name. `None` if it is not in `selection.rs`.
pub fn call_operator(name: &str, arguments: &Arguments) -> Option<Result<Vec<IValue>>> {
    call_boxed(name, arguments)
        .or_else(|| call_boxed(name.strip_suffix(".default").unwrap_or(name), arguments))
}

/// Calls the operator with a name. `None` if there is none.
type CallOperator<'a> = dyn Fn(&str, &Arguments) -> Option<Result<Vec<IValue>>> + 'a;

/// Makes a call and describes what it returns as the suites do. `None` for an operator that is not
/// in `selection.rs`.
pub fn run(call: &Value, device: Device) -> Option<Value> {
    run_with(call, device, &call_operator)
}

/// Like [`run`], with another way to call the operator.
fn run_with(call: &Value, device: Device, call_operator: &CallOperator) -> Option<Value> {
    // The tests of other families draw from the same generator at the same time, which only matters for a
    // call that is compared by its random numbers.
    static GENERATOR: RwLock<()> = RwLock::new(());
    let is_random = call["args"]["dropout_p"].as_f64().is_some_and(|p| p > 0.0)
        || call["args"].get("generator").is_some()
        || call.get("draws").is_some();
    let _alone = is_random.then(|| GENERATOR.write().unwrap_or_else(PoisonError::into_inner));
    let _others = (!is_random).then(|| GENERATOR.read().unwrap_or_else(PoisonError::into_inner));
    let name = call["op"].as_str().unwrap();
    let with_values = !device.is_meta() && call.get("without_values").is_none();
    torch2rust_aten::manual_seed(1);
    let arguments = Arguments::new(&call["args"], device);
    let results = call_operator(name, &arguments)?;
    let described = results.and_then(|mut results| {
        // Arguments that the operator changes although its schema does not say so.
        for changed in call["changes"].as_array().into_iter().flatten() {
            let tensors = arguments.tensors.borrow();
            let tensor = tensors.iter().find(|(name, _)| name == changed);
            results.extend(tensor.map(|(_, tensor)| IValue::Tensor(tensor.shallow_clone())));
        }
        results.iter().map(|result| describe(result, &arguments, with_values)).collect()
    });
    Some(match described {
        Ok::<Vec<Value>, _>(results) => json!({"results": results}),
        Err(error) => {
            json!({"error": error.kind().python_name(), "message": error.message()})
        }
    })
}

pub use crate::cpu_tolerance;

fn is_close(actual: &Value, expected: &Value, tolerance: impl Fn(f64) -> f64) -> bool {
    if actual == expected {
        return true;
    }
    // Integers are equal or wrong. Those above 2^53 would lose digits below.
    if !actual.is_f64() && expected.is_i64() {
        return false;
    }
    let as_number = |value: &Value| value.as_f64().or_else(|| value.as_str()?.parse().ok());
    let (Some(a), Some(e)) = (as_number(actual), as_number(expected)) else { return false };
    // Next to an infinite number, any distance would be allowed.
    let is_near = e.is_finite() && (a - e).abs() <= tolerance(e);
    a == e || (a.is_nan() && e.is_nan()) || is_near
}

pub fn has_mixed_types(call: &Value) -> bool {
    let mut dtypes = call["args"].as_object().unwrap().values().filter_map(|v| v.get("dtype"));
    dtypes.next().is_some_and(|first| dtypes.any(|dtype| dtype != first))
}

/// What differs, or `None`.
pub fn difference(
    call: &Value,
    actual: &Value,
    expected: &Value,
    setting: &impl Setting,
) -> Option<String> {
    if let Some(error) = expected.get("error") {
        return (actual.get("error") != Some(error)).then(|| "error".to_owned());
    }
    if actual.get("error").is_some() {
        return Some("unexpected error".to_owned());
    }
    let compares_strides = setting.compares_strides(call, expected);
    let list = |value: &Value| value["results"].as_array().cloned().unwrap_or_default();
    let (actual, expected) = (list(actual), list(expected));
    if actual.len() != expected.len() {
        return Some("number of results".to_owned());
    }
    for (a, e) in actual.iter().zip(&expected) {
        if let Some(value) = e.get("value") {
            if !is_close(&a["value"], value, |e| setting.tolerance(call, "float32", e)) {
                return Some("value".to_owned());
            }
            continue;
        }
        let mut keys = ["size", "offset", "dtype", "alias", "is_same"].into_iter();
        if let Some(key) = keys.find(|key| a[key] != e[key]) {
            return Some(key.to_owned());
        }
        if compares_strides && strides(call, a) != strides(call, e) {
            return Some("stride".to_owned());
        }
        if let (Some(Value::Array(a_values)), Some(Value::Array(e_values))) =
            (a.get("values"), e.get("values"))
        {
            // A computation is as exact as its least exact argument.
            let has_float32 = call["args"].to_string().contains("float32");
            let dtype = e["dtype"].as_str().unwrap();
            let dtype = if dtype == "float64" && has_float32 { "float32" } else { dtype };
            let tolerance = |e| setting.tolerance(call, dtype, e);
            let mut pairs = a_values.iter().zip(e_values).enumerate();
            // Any of several values for one place may win.
            let could_win = |place: usize, a: &Value| {
                let others = e["candidates"][place.to_string()].as_array();
                others.is_some_and(|others| others.iter().any(|e| is_close(a, e, tolerance)))
            };
            if a_values.len() != e_values.len()
                || (!pairs.all(|(i, (a, e))| is_close(a, e, tolerance) || could_win(i, a))
                    && !setting.verified_values(call, dtype, a_values, e_values))
            {
                return Some("values".to_owned());
            }
        }
    }
    None
}

/// Makes the calls of a case and compares the results. Panics with an example of each difference.
/// The backends must be registered.
pub fn compare(case: &Case, setting: &impl Setting) {
    let calls = case.args["calls"].as_array().unwrap();
    let expected: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
    assert_eq!(calls.len(), expected.len());
    let mut wrong: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    let (mut skipped, mut failed) = (0, 0);
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut leave_out = |call: &Value, reason: &str| {
        if setting.device(call).is_cuda() {
            println!("left out, {reason}: {call}");
            *reasons.entry(reason.to_owned()).or_default() += 1;
        }
    };
    for (call, expected) in calls.iter().zip(&expected) {
        let reason = expected["skipped"].as_str();
        if reason.is_some() || setting.is_known_difference(&case.name, call, expected) {
            leave_out(call, reason.unwrap_or_else(|| setting.reason(call, None, expected)));
            skipped += 1;
            continue;
        }
        let call_operator = |name: &str, arguments: &Arguments| setting.call(name, arguments);
        let Some(mut actual) = run_with(call, setting.device(call), &call_operator) else {
            // The suites find the variants by themselves, and so also those that nobody selected.
            let is_found = ["variants", "values"].contains(&case.name.as_str());
            assert!(is_found, "there is no operator {}", call["op"]);
            leave_out(call, "torch2rust does not have the operator yet");
            skipped += 1;
            continue;
        };
        if let Err(error) = setting.synchronize() {
            actual = json!({"error": error.kind().python_name(), "message": error.message()});
        }
        setting.align_factors(call, &mut actual, expected);
        if let Some(what) = difference(call, &actual, expected, setting) {
            if setting.accepts(call, &actual, expected) {
                leave_out(call, setting.reason(call, Some(&actual), expected));
                skipped += 1;
                continue;
            }
            if setting.device(call).is_cuda() {
                println!("different: {call}");
            }
            failed += 1;
            let key = (call["op"].as_str().unwrap().to_owned(), what);
            wrong
                .entry(key)
                .or_default()
                .push(format!("    {call}\n      got      {actual}\n      expected {expected}"));
        }
    }
    println!("{}: {} calls, {skipped} skipped, {failed} wrong", case.name, calls.len());
    for (reason, count) in reasons {
        println!("  {count} left out: {reason}");
    }
    if !wrong.is_empty() {
        let mut text = String::new();
        for ((op, what), examples) in &wrong {
            text += &format!("  {op}: {what} ({} calls)\n{}\n", examples.len(), examples[0]);
        }
        panic!("{failed} of {} calls in {} differ:\n{text}", calls.len(), case.name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_are_equal_and_numbers_as_close_as_required() {
        let close = |a: Value, e: Value, dtype| is_close(&a, &e, |e| cpu_tolerance(dtype, e));
        assert!(!close(json!(5_000_000_001_i64), json!(5_000_000_000_i64), "int64"));
        assert!(!close(json!(i64::MAX), json!(i64::MAX - 1), "int64"));
        assert!(close(json!(1.000_009), json!(1.0), "float32"));
        assert!(!close(json!(1.000_02), json!(1.0), "float32"));
        // 1.3e-6 of the number, and 1e-5.
        assert!(close(json!(1000.0012), json!(1000.0), "float32"));
        assert!(!close(json!(1000.002), json!(1000.0), "float32"));
        assert!(close(json!("inf"), json!("inf"), "float32"));
        assert!(!close(json!(1e30), json!("inf"), "float32"));
        assert!(!close(json!("nan"), json!(0.0), "float32"));
    }
}
