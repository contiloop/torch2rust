// SPDX-License-Identifier: BSD-3-Clause

//! Compares the conversions of `Scalar` with the reference PyTorch.

mod common;

use common::dtype;
use torch2rust_c10::{Complex, Element, ErrorKind, Result, Scalar, ScalarType, bf16, convert, f16};
use torch2rust_parity::{Case, Suite, TensorData};

fn text<'a>(case: &'a Case, key: &str) -> &'a str {
    case.args[key].as_str().unwrap()
}

fn scalar(case: &Case) -> Scalar {
    let float = |key| text(case, key).parse::<f64>().unwrap();
    match text(case, "kind") {
        "bool" => Scalar::from(text(case, "value") == "true"),
        "int" => match text(case, "value").parse::<i64>() {
            Ok(value) => Scalar::from(value),
            Err(_) => Scalar::from(text(case, "value").parse::<u64>().unwrap()),
        },
        "float" => Scalar::from(float("value")),
        "complex" => Scalar::from(Complex::new(float("re"), float("im"))),
        other => panic!("unknown kind {other}"),
    }
}

fn bytes<const N: usize, T: Element>(
    scalar: Scalar,
    encode: impl Fn(T) -> [u8; N],
) -> Result<Vec<u8>> {
    scalar.to::<T>().map(|value| encode(value).repeat(2))
}

fn encode_as(scalar: Scalar, dtype: ScalarType) -> Result<Vec<u8>> {
    match dtype {
        ScalarType::Byte => bytes(scalar, u8::to_le_bytes),
        ScalarType::Char => bytes(scalar, i8::to_le_bytes),
        ScalarType::Short => bytes(scalar, i16::to_le_bytes),
        ScalarType::Int => bytes(scalar, i32::to_le_bytes),
        ScalarType::Long => bytes(scalar, i64::to_le_bytes),
        ScalarType::UInt16 => bytes(scalar, u16::to_le_bytes),
        ScalarType::UInt32 => bytes(scalar, u32::to_le_bytes),
        ScalarType::UInt64 => bytes(scalar, u64::to_le_bytes),
        ScalarType::Bool => bytes(scalar, |value: bool| [value.into()]),
        ScalarType::Half => bytes(scalar, f16::to_le_bytes),
        ScalarType::BFloat16 => bytes(scalar, bf16::to_le_bytes),
        ScalarType::Float => bytes(scalar, f32::to_le_bytes),
        ScalarType::Double => bytes(scalar, f64::to_le_bytes),
        ScalarType::ComplexHalf => scalar
            .to::<Complex<f16>>()
            .map(|z| [z.re.to_le_bytes(), z.im.to_le_bytes()].concat().repeat(2)),
        ScalarType::ComplexFloat => scalar
            .to::<Complex<f32>>()
            .map(|z| [z.re.to_le_bytes(), z.im.to_le_bytes()].concat().repeat(2)),
        ScalarType::ComplexDouble => scalar
            .to::<Complex<f64>>()
            .map(|z| [z.re.to_le_bytes(), z.im.to_le_bytes()].concat().repeat(2)),
        other => panic!("no conversion to {other} is tested"),
    }
}

/// The comparison tool reads no complex numbers, so look at them as pairs of reals.
fn as_real(tensor: &TensorData) -> TensorData {
    let (dtype, shape) = match tensor.dtype.as_str() {
        "complex32" => ("float16", vec![4]),
        "complex64" => ("float32", vec![4]),
        "complex128" => ("float64", vec![4]),
        other => (other, tensor.shape.clone()),
    };
    TensorData { dtype: dtype.to_owned(), shape, bytes: tensor.bytes.clone() }
}

fn check(case: &Case) -> std::result::Result<(), String> {
    let target = dtype(text(case, "dtype"));
    match (encode_as(scalar(case), target), &case.error) {
        (Err(error), Some(_)) if error.kind() == ErrorKind::Runtime => Ok(()),
        (Err(error), _) => Err(format!("unexpected error: {error}")),
        (Ok(bytes), Some(_)) => Err(format!("got {bytes:?} instead of an error")),
        (Ok(bytes), None) => {
            let expected = &case.outputs[0];
            // Both NaNs may carry any payload; every other value must be the same bit for bit.
            if bytes == expected.bytes {
                return Ok(());
            }
            let actual = as_real(&TensorData { bytes, ..expected.clone() }).to_f64();
            let expected = as_real(expected).to_f64();
            let is_same = |(a, e): (&f64, &f64)| a.is_nan() && e.is_nan();
            let nan = actual.iter().zip(&expected).all(|pair| pair.0 == pair.1 || is_same(pair));
            if nan && expected.iter().any(|value| value.is_nan()) {
                return Ok(());
            }
            Err(format!("got {actual:?}, expected {expected:?}"))
        }
    }
}

#[test]
fn conversions_match_pytorch() {
    let suite = Suite::load("c10_scalar");
    let wrong: Vec<String> = suite
        .cases
        .iter()
        .filter(|case| case.op == "to")
        .filter_map(|case| check(case).err().map(|error| format!("{}: {error}", case.name)))
        .collect();
    assert!(wrong.is_empty(), "{} conversions differ:\n{}", wrong.len(), wrong.join("\n"));
}

type Complex32 = Complex<f16>;
type Complex64 = Complex<f32>;
type Complex128 = Complex<f64>;

/// Calls a macro with every element type that the reference has values for.
macro_rules! for_each_element {
    ($call:ident $(, $argument:ident)*) => {
        $call!($($argument,)* u8, i8, i16, i32, i64, u16, u32, u64, bool, f16, bf16, f32, f64,
            Complex32, Complex64, Complex128)
    };
}

/// The value at the start of `bytes`.
fn read<T: Element>(bytes: &[u8]) -> T {
    assert!(bytes.len() >= size_of::<T>());
    // SAFETY: the bytes are there, and PyTorch wrote them as a value of this type.
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

fn check_casts<From: Element, To: Element>(suite: &Suite) {
    let name = |dtype: ScalarType| format!("torch.{}", dtype.name());
    let name = format!("cast {} to {}", name(From::SCALAR_TYPE), name(To::SCALAR_TYPE));
    let case = common::case(suite, &name);
    let (input, output) = (&case.inputs["self"], &case.outputs[0]);
    for i in 0..input.shape[0] {
        let from: From = read(&input.bytes[i * size_of::<From>()..]);
        let expected: To = read(&output.bytes[i * size_of::<To>()..]);
        assert_eq!(convert::<To, From>(from), expected, "{name}: {from:?}");
    }
}

#[test]
fn casts_between_element_types_match_pytorch() {
    let suite = Suite::load("c10_scalar");
    macro_rules! to_each {
        ($from:ident, $($to:ident),*) => { $(check_casts::<$from, $to>(&suite);)* };
    }
    macro_rules! from_each {
        ($($from:ident),*) => { $(for_each_element!(to_each, $from);)* };
    }
    for_each_element!(from_each);
}

#[test]
fn the_type_follows_the_category_of_the_number() {
    assert_eq!(Scalar::from(1i32).scalar_type(), ScalarType::Long);
    assert_eq!(Scalar::from(u64::MAX).scalar_type(), ScalarType::UInt64);
    assert_eq!(Scalar::from(1u64).scalar_type(), ScalarType::Long);
    assert_eq!(Scalar::from(1.0f32).scalar_type(), ScalarType::Double);
    assert_eq!(Scalar::from(true).scalar_type(), ScalarType::Bool);
    assert_eq!(Scalar::from(Complex::new(1.0f32, 0.0)).scalar_type(), ScalarType::ComplexDouble);
}

#[test]
fn arithmetic_of_scalars() {
    assert_eq!(Scalar::from(3).negate().unwrap(), Scalar::from(-3));
    assert_eq!(Scalar::from(0.5).negate().unwrap(), Scalar::from(-0.5));
    assert_eq!(Scalar::from(true).negate().unwrap_err().kind(), ErrorKind::Runtime);
    let z = Scalar::from(Complex::new(1.0, 2.0));
    assert_eq!(z.conj(), Scalar::from(Complex::new(1.0, -2.0)));
    assert_eq!(Scalar::from(1).log().unwrap(), Scalar::from(0.0));
}

#[test]
fn equality_compares_values_and_not_representations() {
    assert!(Scalar::from(1).equal(1.0));
    assert!(Scalar::from(1.0).equal(1i64));
    assert!(!Scalar::from(-1).equal(u8::MAX));
    assert!(!Scalar::from(true).equal(1i64));
    assert!(Scalar::from(true).equal(true));
    assert!(!Scalar::from(1).equal(true));
    assert!(Scalar::from(Complex::new(2.0, 0.0)).equal(2i64));
    assert!(!Scalar::from(Complex::new(2.0, 1.0)).equal(2i64));
}

#[test]
fn a_number_is_read_and_printed_in_the_type_that_is_wanted() {
    let half = Scalar::from(0.5f32);
    assert_eq!((half.to_double(), half.to_float(), half.to_long()), (0.5, 0.5, 0));
    assert!(half.to_bool());
    assert_eq!(Scalar::from(1e300).try_to_float().unwrap_err().kind(), ErrorKind::Runtime);
    assert_eq!(format!("{half} {half:.3} {}", Scalar::from(7)), "0.5 0.500 7");
    let complex = Scalar::from(Complex::new(1.0, -2.5));
    assert_eq!(format!("{complex} {}", Scalar::from(true)), "(1,-2.5) true");
}
