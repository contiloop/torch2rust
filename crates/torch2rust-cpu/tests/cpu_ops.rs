// SPDX-License-Identifier: BSD-3-Clause

//! Compares calls that need more than a few elements to go wrong with the reference PyTorch. See
//! `tests/parity/suites/cpu_ops.py`.

mod common;

use common::{Threads, levels};
use serde_json::Value;
use std::collections::BTreeMap;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Device, DeviceType, Result, Scalar, ScalarType};
use torch2rust_parity::boxed::{Arguments, IValue, call_boxed};
use torch2rust_parity::tensors::data;
use torch2rust_parity::{Case, Suite, TensorData, Tolerance};

fn storage(data: &TensorData) -> Tensor {
    let dtype = ScalarType::from_name(&data.dtype).unwrap();
    let count = data.bytes.len() as i64 / dtype.element_size() as i64;
    let bytes = Tensor::from_slice(&data.bytes, [data.bytes.len() as i64]);
    // A tensor of bytes has the alignment of every type.
    let tensor = ops::empty::call(&[count], Some(dtype), None, None, None, None).unwrap();
    let target = ops::view_dtype::call(&tensor, ScalarType::Byte).unwrap();
    ops::copy_::call(&target, &bytes, false).unwrap();
    tensor
}

fn number(value: Scalar) -> Tensor {
    let dtype = value.scalar_type();
    ops::scalar_tensor::call(value, Some(dtype), None, None, None).unwrap()
}

/// Makes a call with storages of its own.
fn run(case: &Case, call: &Value) -> (Vec<Tensor>, Result<Vec<Tensor>>) {
    let device = Device::from(DeviceType::CPU);
    let arguments = Arguments::new(&call["args"], device);
    // The descriptions say with `shares` which of them a tensor is a view of.
    let text = call["args"].to_string();
    let used = case.inputs.iter().filter(|(name, _)| text.contains(&format!("\"{name}\"")));
    arguments.tensors.borrow_mut().extend(used.map(|(name, data)| (name.clone(), storage(data))));
    let name = call["op"].as_str().unwrap();
    let results = call_boxed(name, &arguments).unwrap_or_else(|| panic!("no operator {name}"));
    let results = results.map(|results| {
        let tensor = |result| match result {
            IValue::Tensor(tensor) => Some(tensor),
            IValue::Scalar(value) => Some(number(value)),
            // A gradient that the call does not want. The suite leaves it out as well.
            IValue::None => None,
        };
        results.into_iter().filter_map(tensor).collect()
    });
    let arguments =
        arguments.tensors.borrow().iter().map(|(_, tensor)| tensor.shallow_clone()).collect();
    (arguments, results)
}

/// The numbers of the type between two results, or none if both are NaN.
fn distance(a: f32, b: f32) -> u32 {
    let place = |x: f32| {
        let bits = x.to_bits() as i32;
        if bits < 0 { i32::MIN.wrapping_sub(bits) } else { bits }
    };
    if a.is_nan() && b.is_nan() { 0 } else { place(a).abs_diff(place(b)) }
}

fn f32s(data: &TensorData) -> Vec<f32> {
    data.bytes.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect()
}

/// PyTorch does not define the places of equal elements, but they have to hold the values.
fn check_places(
    call: &Value,
    input: &Tensor,
    results: &[Tensor],
) -> std::result::Result<(), String> {
    let dim = call["args"]["dim"].as_i64().unwrap();
    let found = ops::gather::call(input, dim, &results[1], false).unwrap();
    data(&found).check(&data(&results[0]), Tolerance::EXACT)
}

/// Compares sums of many products, for each of which the suite says how far rounding may lead.
fn check_sums(
    actual: &TensorData,
    expected: &TensorData,
    allowed: &TensorData,
    tolerance: Tolerance,
) -> std::result::Result<(), String> {
    if actual.dtype != expected.dtype || actual.shape != expected.shape {
        return Err(format!("{} {:?}", actual.dtype, actual.shape));
    }
    let numbers = actual.to_f64().into_iter().zip(expected.to_f64()).zip(allowed.to_f64());
    for (i, ((actual, expected), allowed)) in numbers.enumerate() {
        let limit = tolerance.atol + tolerance.rtol * expected.abs() + allowed;
        if (actual - expected).abs() > limit || actual.is_nan() {
            return Err(format!("element {i} is {actual}, expected {expected} ± {limit:e}"));
        }
    }
    Ok(())
}

/// What is wrong with the results of a call, or nothing.
fn check(case: &Case, call: &Value, expected: &[TensorData]) -> std::result::Result<(), String> {
    let (arguments, results) = run(case, call);
    let results = match (results, call.get("error").and_then(Value::as_str)) {
        (Err(error), Some(expected)) if error.kind().python_name() == expected => return Ok(()),
        (Err(error), expected) => return Err(format!("{error} instead of {expected:?}")),
        (Ok(_), Some(expected)) => return Err(format!("no {expected}")),
        (Ok(results), None) => results,
    };
    let has_rounding = call.get("has_rounding").is_some_and(|value| value == true);
    let (expected, allowed) =
        if has_rounding { expected.split_at(expected.len() / 2) } else { (expected, &[][..]) };
    if results.len() != expected.len() {
        return Err(format!("{} results instead of {}", results.len(), expected.len()));
    }
    if call.get("values_only").is_some() {
        // The storage comes first among the arguments, and its view second.
        check_places(call, &arguments[1], &results)?;
        return data(&results[0]).check(&expected[0], Tolerance::EXACT);
    }
    for (i, (result, expected)) in results.iter().zip(expected).enumerate() {
        let actual = data(result);
        if let Some(limit) = call.get("ulps").and_then(Value::as_u64) {
            let pairs = f32s(&actual).into_iter().zip(f32s(expected));
            let worst = pairs.map(|(a, b)| distance(a, b)).max().unwrap();
            if u64::from(worst) > limit {
                return Err(format!("{worst} units in the last place"));
            }
        }
        let tolerance = Tolerance::cpu(&expected.dtype);
        match allowed.get(i) {
            Some(allowed) => check_sums(&actual, expected, allowed, tolerance),
            None => actual.check(expected, tolerance),
        }
        .map_err(|why| format!("result {i}: {why}"))?;
    }
    Ok(())
}

/// Calls `f` with every call of a family and the results that PyTorch has for it.
fn for_each_call(
    family: &str,
    mut f: impl FnMut(&'static Case, &'static Value, &'static [TensorData]),
) {
    let cases = suite().cases.iter().filter(|case| case.name.split(' ').next() == Some(family));
    let mut count = 0;
    for case in cases {
        let mut outputs = &case.outputs[..];
        for call in case.args["calls"].as_array().unwrap() {
            let own = call.get("outputs").map_or(0, |count| count.as_u64().unwrap() as usize);
            let own =
                if call.get("has_rounding") == Some(&Value::Bool(true)) { 2 * own } else { own };
            let (expected, rest) = outputs.split_at(own);
            outputs = rest;
            // Other processors convert numbers outside of the range differently.
            if call.get("only_on_mac").is_none() || cfg!(target_vendor = "apple") {
                f(case, call, expected);
            }
            count += 1;
        }
        assert!(outputs.is_empty(), "every output belongs to a call");
    }
    assert!(count > 0, "the suite has no family {family}");
}

fn compare(family: &str) {
    torch2rust_cpu::register();
    let mut wrong: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut count = 0;
    for_each_call(family, |case, call, expected| {
        count += 1;
        if let Err(why) = check(case, call, expected) {
            let name = call["op"].as_str().unwrap().to_owned();
            wrong.entry(name).or_default().push(format!("    {}: {why}", call["args"]));
        }
    });
    println!("{family}: {count} calls");
    let mut text = String::new();
    for (name, examples) in &wrong {
        let first = examples[..examples.len().min(3)].join("\n");
        text += &format!("  {name}: {} calls\n{first}\n", examples.len());
    }
    assert!(wrong.is_empty(), "calls in {family} differ:\n{text}");
}

fn suite() -> &'static Suite {
    static SUITE: std::sync::OnceLock<Suite> = std::sync::OnceLock::new();
    SUITE.get_or_init(|| Suite::load("cpu_ops"))
}

/// One test for each family, so that they run at the same time and fail one by one.
macro_rules! families {
    ($($name:ident)*) => {
        $(#[test]
        fn $name() {
            compare(stringify!($name));
        })*

        const FAMILIES: &[&str] = &[$(stringify!($name)),*];
    };
}

torch2rust_parity::suite_cases! { cpu, families, }

#[test]
fn every_family_has_a_test() {
    let families = suite().cases.iter().map(|case| case.name.split(' ').next().unwrap());
    assert!(families.into_iter().all(|family| FAMILIES.contains(&family)));
}

/// The bits of every result are the same, however many threads there are.
#[test]
fn results_do_not_depend_on_the_number_of_threads() {
    torch2rust_cpu::register();
    let results = |count: usize| {
        let _threads = Threads::set(count);
        let mut all = Vec::new();
        for family in FAMILIES {
            for_each_call(family, |case, call, _| {
                let results = run(case, call).1.map(|results| {
                    results.iter().map(|result| data(result).bytes).collect::<Vec<_>>()
                });
                all.push((call, results.ok()));
            });
        }
        all
    };
    let alone = results(1);
    for count in [2, 3, 8] {
        for ((call, expected), (_, actual)) in alone.iter().zip(results(count)) {
            assert!(*expected == actual, "with {count} threads: {call}");
        }
    }
}

/// The gradients are large and nearly cancel each other. PyTorch adds them in `f32`, so its own result
/// depends on the length of its vectors.
#[test]
fn gradients_of_softmax_keep_the_digits_of_their_sum() {
    torch2rust_cpu::register();
    let count = 40_003;
    let numbers = |f: fn(i64) -> f64| {
        let numbers: Vec<f64> = (0..count).map(|i| f64::from(f(i) as f32)).collect();
        Tensor::from_slice(&numbers, [count])
    };
    let grad = numbers(|i| (if i % 2 == 0 { 1e3 } else { -1e3 }) + (i % 7) as f64 * 0.1);
    let y = numbers(|i| if i == 5 { 0.5 } else { 1e-5 });
    let (single, double) = (ScalarType::Float, ScalarType::Double);
    let results = [single, double].map(|dtype| {
        let (grad, y, log) = (grad.to(dtype), y.to(dtype), y.log().to(dtype));
        [
            ops::_softmax_backward_data::call(&grad, &y, 0, dtype).unwrap(),
            ops::_log_softmax_backward_data::call(&grad, &log, 0, dtype).unwrap(),
        ]
    });
    for (single, double) in results[0].iter().zip(&results[1]) {
        let exact = data(&double.to(ScalarType::Float));
        data(single).check(&exact, Tolerance::cpu("float32")).unwrap();
    }
}

#[test]
fn the_other_tests_pass_on_every_level() {
    levels::run_on_every_level();
}

#[test]
fn overlapping_outputs_match_pytorch_at_each_thread_count() {
    for count in [1, 2, 3, 8] {
        let _threads = Threads::set(count);
        compare("overlapping_outputs");
    }
}
