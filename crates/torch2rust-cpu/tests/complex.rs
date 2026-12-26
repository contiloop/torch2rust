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

#[test]
fn lazy_components_share_storage_and_require_resolution_for_slices() {
    use torch2rust_aten::{Tensor, functions};
    use torch2rust_c10::{Complex, ErrorKind};
    torch2rust_cpu::register();
    let suite = Suite::load("c10_scalar");
    let input = &suite
        .cases
        .iter()
        .find(|c| c.name == "cast torch.complex64 to torch.complex64")
        .unwrap()
        .inputs["self"];
    let x = tensor(input);
    let physical = x.to_vec::<Complex<f32>>();
    let y = x.conj();
    assert!(y.is_conj() && y.is_alias_of(&x));
    assert_eq!(y.try_with_data::<Complex<f32>, _>(|_| ()).unwrap_err().kind(), ErrorKind::Runtime);
    assert_eq!(
        y.try_with_data_mut::<Complex<f32>, _>(|_| ()).unwrap_err().kind(),
        ErrorKind::Runtime
    );
    assert!(functions::try_view_as_real(&y).is_err());
    let imag = functions::imag(&y);
    assert!(imag.is_neg() && imag.is_alias_of(&x));
    assert_eq!(imag.to_vec::<f32>(), physical.iter().map(|v| -v.im).collect::<Vec<_>>());
    assert_eq!(y.to_vec::<Complex<f32>>(), physical.iter().map(|v| v.conj()).collect::<Vec<_>>());
    assert_eq!(y.resolve_conj().to_vec::<Complex<f32>>(), y.to_vec::<Complex<f32>>());
    let pair = functions::view_as_real(&x);
    assert!(functions::view_as_complex(&pair).is_alias_of(&x));
    let real = Tensor::from_slice(&[1f32, 2., 3., 4.], [2, 2]);
    assert!(functions::try_view_as_complex(&real.t()).is_err());
    let original = imag.to_vec::<f32>();
    imag.add__scalar(1.);
    assert_eq!(imag.to_vec::<f32>(), original.iter().map(|v| v + 1.).collect::<Vec<_>>());
}
