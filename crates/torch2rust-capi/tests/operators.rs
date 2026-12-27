// SPDX-License-Identifier: BSD-3-Clause

//! The calls of the suites `aten_ops` and `capi_ops` in `tests/parity/suites`, made by code in C with the
//! declarations of the header, next to the results of PyTorch.
//!
//! The first call of each operator is also made with every mistake that a program can make with a pointer or a
//! length. See `Call::check_mistakes`.

#[path = "support/glue.rs"]
mod glue;
#[path = "support/linalg.rs"]
mod linalg;
mod support;

use glue::{OPERATORS, call_c};
use serde_json::Value;
use std::collections::BTreeSet;
use torch2rust_c10::{Device, ErrorKind, Result};
use torch2rust_parity::boxed::{Arguments, IValue};
use torch2rust_parity::calls::{AtenOps, Setting, compare};
use torch2rust_parity::{Suite, aten_ops_tests};

/// The comparison is that of the kernels for the CPU.
struct InC(AtenOps);

impl Setting for InC {
    fn call(&self, name: &str, arguments: &Arguments) -> Option<Result<Vec<IValue>>> {
        call_c(name, arguments)
            .or_else(|| call_c(name.strip_suffix(".default").unwrap_or(name), arguments))
            // Internal operators, and `to`, whose variants are one function in C.
            .or_else(|| torch2rust_parity::calls::call_operator(name, arguments))
    }

    fn device(&self, call: &Value) -> Device {
        self.0.device(call)
    }

    fn is_known_difference(&self, family: &str, call: &Value, expected: &Value) -> bool {
        let args = &call["args"];
        match call["op"].as_str().unwrap() {
            // With an output of this type, PyTorch first turns the elements into `uint8`, so that 0.5 is false.
            // The kernels here look at the elements as they are.
            "all.out" | "any.out" if family == "values" => args["out"]["dtype"] == "uint8",
            _ => self.0.is_known_difference(family, call, expected),
        }
    }

    fn accepts(&self, call: &Value, actual: &Value, expected: &Value) -> bool {
        self.0.accepts(call, actual, expected)
    }
}

aten_ops_tests!(torch2rust::register, InC(AtenOps { has_all_types: false }));

/// What `aten_ops` leaves out.
#[test]
fn generators_and_the_others() {
    torch2rust::register();
    for case in &Suite::load("capi_ops").cases {
        let c = InC(AtenOps { has_all_types: false });
        if case.name == "linear_algebra" {
            compare(case, &linalg::LinearAlgebra(c));
        } else {
            compare(case, &c);
        }
    }
}

#[test]
fn linear_algebra_through_rust() {
    torch2rust::register();
    let suite = Suite::load("capi_ops");
    let case = suite.cases.iter().find(|case| case.name == "linear_algebra").unwrap();
    compare(case, &linalg::LinearAlgebra(AtenOps { has_all_types: false }));
}

/// Check the C conversion and list ownership against the same call through Rust.
#[test]
fn foreach_scalar_list_through_c_matches_rust() {
    torch2rust::register();
    let name = "_foreach_add.ScalarList";
    let variables = std::collections::HashMap::from([
        ("x".to_owned(), torch2rust_aten::Tensor::from_slice(&[1f32, 2.0], [2])),
        ("y".to_owned(), torch2rust_aten::Tensor::from_slice(&[3f32], [1])),
    ]);
    let json = serde_json::json!({"self": ["$x", "$y"], "scalars": [-3, 0.5]});
    let args = Arguments::new(&json, "cpu".parse().unwrap()).with_variables(&variables);
    let expected = torch2rust_parity::calls::call_operator(name, &args).unwrap().unwrap();
    let actual = call_c(name, &args).unwrap().unwrap();
    assert_eq!(actual.len(), variables.len());
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        let (IValue::Tensor(actual), IValue::Tensor(expected)) = (actual, expected) else {
            panic!("{name}");
        };
        assert_eq!(actual.sizes(), expected.sizes());
        assert_eq!(actual.to_vec::<f32>(), expected.to_vec::<f32>());
    }
}

/// CPU PyTorch rejects Philox. Exercise successful C calls on the same GPU and
/// keys as Rust, whose distribution and published key tests live in commands.rs.
#[test]
fn philox_through_c_matches_rust_on_mps() {
    torch2rust::register();
    if !torch2rust::mps::is_available() {
        println!("skipped Philox C results because MPS is unavailable");
        return;
    }
    let device = "mps".parse().unwrap();
    let suite = Suite::load("capi_ops");
    let case = suite.cases.iter().find(|c| c.name == "philox").unwrap();
    let calls = case.args["calls"].as_array().unwrap();
    assert!(!calls.is_empty());
    for call in calls {
        let name = call["op"].as_str().unwrap();
        let args = || Arguments::new(&call["args"], device);
        let expected = torch2rust_parity::calls::call_operator(name, &args()).unwrap().unwrap();
        let [IValue::Tensor(reference)] = expected.as_slice() else { panic!("{name}") };
        for _ in 0..2 {
            let actual = call_c(name, &args()).unwrap().unwrap();
            let [IValue::Tensor(result)] = actual.as_slice() else { panic!("{name}") };
            assert_eq!(result.sizes(), reference.sizes(), "{name}");
            assert_eq!(result.dtype(), reference.dtype(), "{name}");
            assert_eq!(result.device(), reference.device(), "{name}");
            if name.starts_with("_philox_key_") {
                assert_eq!(result.to_vec::<u64>(), reference.to_vec::<u64>(), "{name}");
            } else {
                assert_eq!(result.to_vec::<f32>(), reference.to_vec::<f32>(), "{name}");
            }
        }
    }
}

/// The operators that the suites call.
fn called() -> BTreeSet<String> {
    let mut called = BTreeSet::new();
    let suites = ["aten_ops", "capi_ops"].map(Suite::load);
    for case in suites.iter().flat_map(|suite| &suite.cases) {
        let expected: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
        for (call, expected) in case.args["calls"].as_array().unwrap().iter().zip(expected) {
            if expected.get("skipped").is_none() {
                let name = call["op"].as_str().unwrap();
                called.insert(name.strip_suffix(".default").unwrap_or(name).to_owned());
            }
        }
    }
    called
}

#[test]
fn every_operator_is_called() {
    let called = called();
    let missing: Vec<&str> = OPERATORS
        .iter()
        .filter(|(name, is_supported)| *is_supported && !called.contains(*name))
        .map(|(name, _)| *name)
        .collect();
    assert!(missing.is_empty(), "{} of {}: {missing:?}", missing.len(), OPERATORS.len());
}

#[test]
fn operators_with_named_dimensions_say_that_they_are_not_supported() {
    torch2rust::register();
    let nothing = Value::Object(serde_json::Map::new());
    let arguments = Arguments::new(&nothing, "cpu".parse().unwrap());
    let unsupported = OPERATORS.iter().filter(|(_, is_supported)| !is_supported);
    let mut count = 0;
    for (name, _) in unsupported {
        let error = call_c(name, &arguments).unwrap().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotImplemented, "{name}: {error}");
        count += 1;
    }
    println!("{count} operators");
}
