// SPDX-License-Identifier: BSD-3-Clause

//! Compares the tables of `ScalarType` with the reference PyTorch.

mod common;

use common::{case, dtype, numbers};
use torch2rust_c10::{
    ErrorKind, Result, ScalarType, can_cast, get_default_complex_dtype, get_default_dtype,
    promote_types, set_default_dtype, try_set_default_dtype,
};
use torch2rust_parity::Suite;

/// Stands for a `RuntimeError` in the reference tables.
const RAISES: i64 = -1;

fn encode(result: Result<i64>) -> i64 {
    match result {
        Ok(value) => value,
        Err(error) => {
            assert_eq!(error.kind(), ErrorKind::Runtime, "{error}");
            RAISES
        }
    }
}

fn number(dtype: ScalarType) -> i64 {
    dtype as i64
}

fn names(suite: &Suite) -> Vec<ScalarType> {
    let list = case(suite, "number").args["dtypes"].as_array().unwrap();
    list.iter().map(|name| dtype(name.as_str().unwrap())).collect()
}

#[test]
fn tables_match_pytorch() {
    let suite = Suite::load("c10_dtype");
    let dtypes = names(&suite);
    assert_eq!(
        dtypes.len(),
        ScalarType::ALL.len(),
        "every dtype except Undefined has a Python name"
    );

    let check = |name: &str, compute: &dyn Fn(ScalarType) -> i64| {
        let expected = numbers(&case(&suite, name).outputs[0]);
        for (dtype, expected) in dtypes.iter().zip(expected) {
            assert_eq!(compute(*dtype), expected, "{name} of {dtype}");
        }
    };
    check("number", &number);
    check("itemsize", &|t| t.element_size() as i64);
    check("is_signed", &|t| encode(t.is_signed_type().map(i64::from)));
    check("is_floating_point", &|t| t.is_floating_type().into());
    check("is_complex", &|t| t.is_complex_type().into());
    check("to_complex", &|t| encode(t.to_complex_type().map(number)));
    check("to_real", &|t| number(t.to_real_value_type()));
}

#[test]
fn promotion_and_casting_match_pytorch_for_every_pair() {
    let suite = Suite::load("c10_dtype");
    let dtypes = names(&suite);
    // Python reports the undefined result of a promotion as an error.
    let promote = |a, b| {
        let result = encode(promote_types(a, b).map(number));
        if result == number(ScalarType::Undefined) { RAISES } else { result }
    };
    let check = |name: &str, compute: &dyn Fn(ScalarType, ScalarType) -> i64| {
        let output = &case(&suite, name).outputs[0];
        assert_eq!(output.shape, [dtypes.len(), dtypes.len()]);
        let expected = numbers(output);
        for (i, a) in dtypes.iter().enumerate() {
            for (j, b) in dtypes.iter().enumerate() {
                assert_eq!(compute(*a, *b), expected[i * dtypes.len() + j], "{name}({a}, {b})");
            }
        }
    };
    check("promote_types", &promote);
    check("can_cast", &|a, b| can_cast(a, b).into());
}

#[test]
fn undefined_promotes_to_undefined() {
    for dtype in ScalarType::ALL {
        assert_eq!(promote_types(*dtype, ScalarType::Undefined).unwrap(), ScalarType::Undefined);
        assert_eq!(promote_types(ScalarType::Undefined, *dtype).unwrap(), ScalarType::Undefined);
    }
}

#[test]
fn every_name_of_pytorch_is_known() {
    let suite = Suite::load("c10_dtype");
    let names = case(&suite, "names").args["names"].as_object().unwrap();
    for (alias, name) in names {
        assert_eq!(dtype(alias), dtype(name.as_str().unwrap()), "{alias}");
        assert_eq!(Some(dtype(alias).name()), name.as_str());
    }
    assert_eq!(ScalarType::from_name("float128"), None);
    assert_eq!(ScalarType::from_name("Float"), None);
}

#[test]
fn numbers_convert_back() {
    for dtype in ScalarType::ALL {
        assert_eq!(ScalarType::from_i8(*dtype as i8), Some(*dtype));
    }
    assert_eq!(ScalarType::from_i8(ScalarType::Undefined as i8), Some(ScalarType::Undefined));
    assert_eq!(ScalarType::from_i8(ScalarType::Undefined as i8 + 1), None);
    assert_eq!(ScalarType::from_i8(-1), None);
}

#[test]
fn support_follows_the_specification() {
    use ScalarType::*;
    for dtype in ScalarType::ALL {
        let computes = matches!(
            dtype,
            Half | BFloat16
                | Float
                | Double
                | Long
                | Int
                | Short
                | Char
                | Byte
                | UInt16
                | UInt32
                | UInt64
                | Bool
                | ComplexHalf
                | ComplexFloat
                | ComplexDouble
        );
        let stores = computes;
        let kind = |result: Result<()>| result.err().map(|error| error.kind());
        let refused = |supported: bool| (!supported).then_some(ErrorKind::NotImplemented);
        assert_eq!(kind(dtype.check_storage_supported()), refused(stores), "{dtype}");
        assert_eq!(kind(dtype.check_compute_supported()), refused(computes), "{dtype}");
    }
}

#[test]
fn default_dtype_decides_the_complex_default() {
    assert_eq!(get_default_dtype(), ScalarType::Float);
    assert_eq!(get_default_complex_dtype(), ScalarType::ComplexFloat);
    for (dtype, complex) in [
        (ScalarType::Double, ScalarType::ComplexDouble),
        (ScalarType::Half, ScalarType::ComplexHalf),
        (ScalarType::BFloat16, ScalarType::ComplexFloat),
        (ScalarType::Float, ScalarType::ComplexFloat),
    ] {
        set_default_dtype(dtype);
        assert_eq!((get_default_dtype(), get_default_complex_dtype()), (dtype, complex));
    }
    let error = try_set_default_dtype(ScalarType::Long).unwrap_err();
    assert_eq!((error.kind(), get_default_dtype()), (ErrorKind::Type, ScalarType::Float));
}

#[test]
fn limits_match_pytorch() {
    let suite = Suite::load("c10_dtype");
    for (name, pair) in case(&suite, "limits").args.as_object().unwrap() {
        let t = dtype(name);
        if t.is_floating_type() {
            let (digits, max) = t.float_limits().unwrap();
            assert_eq!(digits, pair[0].as_u64().unwrap() as u32, "{name}");
            assert_eq!(max, pair[1].as_str().unwrap().parse::<f64>().unwrap(), "{name}");
        } else {
            let (min, max) = t.integer_limits().unwrap();
            assert_eq!(min, pair[0].as_i64().unwrap(), "{name}");
            assert_eq!(max, pair[1].as_u64().unwrap(), "{name}");
        }
    }
}
