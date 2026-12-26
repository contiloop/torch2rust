// SPDX-License-Identifier: BSD-3-Clause

//! CPU copies of complex elements, including the view of the same bytes as real components.

use torch2rust_c10::ScalarType;
use torch2rust_parity::{
    Suite,
    tensors::{data, tensor},
};

#[test]
fn copies_match_pytorch() {
    torch2rust_cpu::register();
    let suite = Suite::load("c10_scalar");
    let mut compared = 0;
    for case in suite.cases.iter().filter(|case| case.op == "cast") {
        let input = tensor(&case.inputs["self"]);
        let expected = &case.outputs[0];
        let dtype = ScalarType::from_name(&expected.dtype).unwrap();
        if !input.is_complex() && !dtype.is_complex_type() {
            continue;
        }
        let output = input.to(dtype);
        assert_eq!(data(&output).bytes, expected.bytes, "{}", case.name);
        let strided = input.unsqueeze(1).repeat([1, 2]).select(1, 1);
        assert_eq!(data(&strided.to(dtype)).bytes, expected.bytes, "{}", case.name);
        compared += 1;
    }
    assert_eq!(compared, 16 * 16 - 13 * 13);
}

#[test]
fn complex_half_fill_uses_single_precision_range() {
    use torch2rust_aten::ops;
    use torch2rust_c10::{ErrorKind, Scalar};
    torch2rust_cpu::register();
    let suite = Suite::load("c10_scalar");
    let mut count = 0;
    for case in suite.cases.iter().filter(|case| case.op == "fill_half") {
        let value = Scalar::Double(case.args["value"].as_str().unwrap().parse().unwrap());
        let out =
            ops::empty::call(&[2], Some(ScalarType::ComplexHalf), None, None, None, None).unwrap();
        let result = ops::fill__scalar::call(&out, value);
        if case.error.is_some() {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::Runtime);
        } else {
            assert_eq!(data(&result.unwrap()).bytes, case.outputs[0].bytes);
        }
        count += 1;
    }
    assert_eq!(count, 3);
}
