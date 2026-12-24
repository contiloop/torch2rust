// SPDX-License-Identifier: BSD-3-Clause

//! The errors of the elementary functions, in units in the last place, for each kind of vector.
//!
//! The results in `f32` are compared with functions in `f64`, whose errors do not matter there, over
//! every 61st number of the type. Those in `f64` are compared with exact values
//! (`tests/parity/suites/cpu_elementary.py`).

mod common;

use common::capabilities;
use torch2rust_cpu::engine::CpuCapability;
use torch2rust_cpu::native::cpu::vec::{Isa, Kernel, Real, Vectorized, with_capability};
use torch2rust_parity::Suite;

#[derive(Debug, Clone, Copy)]
enum Function {
    Exp,
    Log,
    Log1p,
    Tanh,
    Sin,
    Cos,
    Erf,
}

use Function::*;

impl Function {
    #[inline(always)]
    fn apply<V: Vectorized>(self, x: V) -> V {
        match self {
            Exp => x.exp(),
            Log => x.log(),
            Log1p => x.log1p(),
            Tanh => x.tanh(),
            Sin => x.sin(),
            Cos => x.cos(),
            Erf => x.erf(),
        }
    }
}

struct Map<'a, T>(Function, &'a [T]);

impl<T: Real> Kernel for Map<'_, T> {
    type Output = Vec<T>;

    #[inline(always)]
    fn run<I: Isa>(self) -> Vec<T> {
        let mut out = self.1.to_vec();
        for part in out.chunks_mut(T::Vec::<I>::SIZE) {
            // SAFETY: the count is the length of the part.
            unsafe {
                let x = T::Vec::<I>::loadu_first(part.as_ptr(), part.len());
                self.0.apply(x).storeu_first(part.as_mut_ptr(), part.len());
            }
        }
        out
    }
}

fn apply<T: Real>(capability: CpuCapability, function: Function, x: &[T]) -> Vec<T> {
    with_capability(capability, Map(function, x)).unwrap()
}

/// How far neighbours of the type are apart at `exact`.
fn unit(exact: f64, digits: i32, lowest: i32) -> f64 {
    let exponent = (exact.abs().to_bits() >> 52) as i32 - 1023;
    f64::from((exponent - digits + 1).max(lowest)).exp2()
}

/// The functions in `f64`, of the system except for `erf`, which the standard library lacks.
fn reference(function: Function, x: &[f32]) -> Vec<f64> {
    let wide: Vec<f64> = x.iter().map(|x| f64::from(*x)).collect();
    let f = match function {
        Exp => f64::exp,
        Log => f64::ln,
        Log1p => f64::ln_1p,
        Tanh => f64::tanh,
        Sin => f64::sin,
        Cos => f64::cos,
        Erf => return apply(CpuCapability::Default, Erf, &wide),
    };
    wide.into_iter().map(f).collect()
}

/// The largest errors that are allowed. The table in `elementary.rs` has the measured ones.
const LIMITS: [(Function, f64, f64); 7] = [
    (Exp, 1.0, 1.0),
    (Log, 0.9, 0.9),
    (Log1p, 1.0, 0.9),
    (Tanh, 1.1, 1.0),
    (Sin, 0.8, 0.8),
    (Cos, 0.8, 0.8),
    (Erf, 1.1, 0.8),
];

#[test]
fn single_precision() {
    // Every kind of number: both signs, all exponents, infinities and NaN.
    let x: Vec<f32> = (0..=u32::MAX).step_by(61).map(f32::from_bits).collect();
    let mut too_large = false;
    for (function, limit, _) in LIMITS {
        let exact = reference(function, &x);
        for capability in capabilities() {
            let actual = apply(capability, function, &x);
            let (mut worst, mut place) = (0.0, 0.0);
            for ((x, actual), exact) in x.iter().zip(&actual).zip(&exact) {
                let nearest = *exact as f32;
                if nearest.is_nan() || nearest.is_infinite() || nearest == 0.0 {
                    let is_same = nearest.is_nan() && actual.is_nan()
                        || nearest.to_bits() == actual.to_bits();
                    assert!(is_same, "{function:?}({x:e}) is {actual:e} instead of {nearest:e}");
                    continue;
                }
                let error = (f64::from(*actual) - exact).abs() / unit(*exact, 24, -149);
                if error > worst || error.is_nan() {
                    (worst, place) = (error, *x);
                }
            }
            println!("{function:?} f32 {}: {worst:.3} at {place:e}", capability.name());
            too_large |= worst > limit || worst.is_nan();
        }
    }
    assert!(!too_large, "an error is larger than its limit");
}

fn numbers(bytes: &[u8]) -> Vec<f64> {
    bytes.as_chunks::<8>().0.iter().map(|chunk| f64::from_le_bytes(*chunk)).collect()
}

#[test]
fn double_precision() {
    let suite = Suite::load("cpu_elementary");
    let mut too_large = false;
    for (function, _, limit) in LIMITS {
        let name = format!("{function:?}").to_lowercase();
        let case = suite.cases.iter().find(|case| case.name == name).unwrap();
        let x = numbers(&case.inputs["x"].bytes);
        let [nearest, rest] = [0, 1].map(|i| numbers(&case.outputs[i].bytes));
        for capability in capabilities() {
            let actual = apply(capability, function, &x);
            let (mut worst, mut place) = (0.0, 0.0);
            for i in 0..x.len() {
                if nearest[i].is_infinite() || nearest[i] == 0.0 {
                    assert_eq!(actual[i], nearest[i], "{function:?}({:e})", x[i]);
                    continue;
                }
                let difference = (actual[i] - nearest[i]) - rest[i];
                let error = difference.abs() / unit(nearest[i], 53, -1074);
                // Large angles go to the function of the system, whose errors are its own.
                if matches!(function, Sin | Cos) && x[i].abs() > 1e6 {
                    assert!(error < 3.0, "{function:?}({:e}): {error}", x[i]);
                    continue;
                }
                if error > worst || error.is_nan() {
                    (worst, place) = (error, x[i]);
                }
            }
            println!("{function:?} f64 {}: {worst:.3} at {place:e}", capability.name());
            too_large |= worst > limit || worst.is_nan();
        }
    }
    assert!(!too_large, "an error is larger than its limit");
}

#[test]
fn special_values_in_double_precision() {
    let x = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let expected: [(Function, [f64; 5]); 7] = [
        (Exp, [1.0, 1.0, inf, 0.0, nan]),
        (Log, [-inf, -inf, inf, nan, nan]),
        (Log1p, [0.0, -0.0, inf, nan, nan]),
        (Tanh, [0.0, -0.0, 1.0, -1.0, nan]),
        (Sin, [0.0, -0.0, nan, nan, nan]),
        (Cos, [1.0, 1.0, nan, nan, nan]),
        (Erf, [0.0, -0.0, 1.0, -1.0, nan]),
    ];
    let is_same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    for capability in capabilities() {
        for (function, values) in expected {
            let actual = apply(capability, function, &x);
            for i in 0..values.len() {
                assert!(is_same(actual[i], values[i]), "{function:?}({}) is {}", x[i], actual[i]);
            }
        }
        let beyond = apply(capability, Log1p, &[-1.0, -2.0, 1e300]);
        assert!(beyond[0] == -inf && beyond[1].is_nan() && beyond[2] == 1e300f64.ln());
        assert_eq!(apply(capability, Log, &[5e-324])[0], -744.4400719213812);
        assert_eq!(apply(capability, Exp, &[1e300, -1e300]), [inf, 0.0]);
    }
}

struct Pow<'a, T>(&'a [T], &'a [T]);

impl<T: Real> Kernel for Pow<'_, T> {
    type Output = Vec<T>;

    #[inline(always)]
    fn run<I: Isa>(self) -> Vec<T> {
        let mut out = self.0.to_vec();
        let size = T::Vec::<I>::SIZE;
        for (part, exponents) in out.chunks_mut(size).zip(self.1.chunks(size)) {
            // SAFETY: the counts are the lengths of the parts.
            unsafe {
                let x = T::Vec::<I>::loadu_first(part.as_ptr(), part.len());
                let y = T::Vec::<I>::loadu_first(exponents.as_ptr(), part.len());
                x.pow(y).storeu_first(part.as_mut_ptr(), part.len());
            }
        }
        out
    }
}

#[test]
fn powers() {
    let mut random = common::Random::new(1);
    let mut real = |scale: f64| random.real() * scale;
    let special = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, 3.0, f32::INFINITY, f32::NEG_INFINITY];
    let mut pairs: Vec<(f32, f32)> =
        special.iter().flat_map(|x| special.iter().map(|y| (*x, *y))).collect();
    pairs.extend([(f32::NAN, 0.0), (1.0, f32::NAN), (f32::NAN, 1.0), (1e-45, 0.5), (1e-45, -0.1)]);
    pairs.extend((0..200_000).map(|_| (real(60.0).exp2() as f32, real(3.0) as f32)));
    pairs.extend((0..200_000).map(|_| (1.0 + real(1e-3) as f32, real(8e4) as f32)));
    let (x, y): (Vec<f32>, Vec<f32>) = pairs.iter().copied().unzip();
    for capability in capabilities() {
        let actual = with_capability(capability, Pow(&x, &y)).unwrap();
        let mut worst = 0f64;
        for ((x, y), actual) in pairs.iter().zip(actual) {
            let exact = f64::from(*x).powf(f64::from(*y));
            let nearest = exact as f32;
            if nearest.is_nan() || nearest.is_infinite() || nearest == 0.0 {
                let is_same =
                    nearest.is_nan() && actual.is_nan() || nearest.to_bits() == actual.to_bits();
                assert!(is_same, "{x:e} ^ {y:e} is {actual:e} instead of {nearest:e}");
            } else {
                worst = worst.max((f64::from(actual) - exact).abs() / unit(exact, 24, -149));
            }
        }
        println!("Pow f32 {}: {worst:.3}", capability.name());
        assert!(worst <= 0.6, "{worst}");
    }
}
