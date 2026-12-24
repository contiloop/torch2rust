// SPDX-License-Identifier: BSD-3-Clause

//! Compares thousands of operator calls with the reference PyTorch: the size, stride, offset and type
//! of every result, whether it shares memory with an argument, the kind of the error, and on the CPU
//! also the elements. See `tests/parity/suites/aten_ops.py`.

mod common;

use serde_json::Value;
use torch2rust_parity::Suite;
use torch2rust_parity::calls::{Setting, compare};

/// Calls whose result differs from PyTorch on purpose, with the reason.
fn is_known_difference(family: &str, call: &Value, expected: &Value) -> bool {
    let (op, device) = (call["op"].as_str().unwrap(), call["device"].as_str().unwrap());
    let message = expected["message"].as_str().unwrap_or("");
    let argument = |name: &str, key: &str| call["args"][name][key].clone();
    // Which types a kernel has is a matter of the backend, and the kernels of the tests have all.
    if family == "computed" && message.contains(" not implemented for '") {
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
        // The step becomes 0, and the original divides by it.
        "arange.start_step" => argument("dtype", "dtype") == "int64" && call["args"]["step"] == 0.3,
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

struct Reference;

impl Setting for Reference {
    fn is_known_difference(&self, family: &str, call: &Value, expected: &Value) -> bool {
        is_known_difference(family, call, expected)
    }
}

/// One test for each family, so that they run at the same time and fail one by one.
macro_rules! families {
    ($($name:ident)*) => {
        $(#[test]
        fn $name() {
            common::reference::register();
            let suite = Suite::load("aten_ops");
            let case = suite.cases.iter().find(|case| case.name == stringify!($name)).unwrap();
            compare(case, &Reference);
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
