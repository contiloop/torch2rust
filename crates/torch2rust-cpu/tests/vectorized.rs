// SPDX-License-Identifier: BSD-3-Clause

//! Every operation of every kind of vector, compared with the same operation on single numbers.

mod common;

use common::capabilities;
use torch2rust_cpu::engine::CpuCapability;
use torch2rust_cpu::native::cpu::vec::{Bits, Isa, Kernel, Real, Vectorized, with_capability};

const SPECIAL: [f64; 16] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    1.5,
    2.5,
    -2.5,
    3.7,
    -3.7,
    1e-40,
    1e30,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
];

/// An operation on vectors, whatever their kind.
trait Operation {
    fn apply<V: Vectorized>(&self, a: V, b: V) -> V;
}

macro_rules! operations {
    ($($name:ident: |$a:ident, $b:ident| $vector:expr, $single:expr;)*) => {
        $(
            struct $name;
            impl Operation for $name {
                #[inline(always)]
                fn apply<V: Vectorized>(&self, $a: V, $b: V) -> V {
                    $vector
                }
            }
        )*

        #[test]
        fn operations_agree_with_those_on_single_numbers() {
            for capability in capabilities() {
                $(check(capability, stringify!($name), $name, $single, $single);)*
            }
        }
    };
}

/// Ones where the mask is set.
#[inline(always)]
fn ones<V: Vectorized>(mask: V::Bits) -> V {
    V::select(mask, V::one(), V::zero())
}

fn truth<T: From<u8>>(value: bool) -> T {
    T::from(u8::from(value))
}

operations! {
    Add: |a, b| a + b, |a, b| a + b;
    Sub: |a, b| a - b, |a, b| a - b;
    Mul: |a, b| a * b, |a, b| a * b;
    Div: |a, b| a / b, |a, b| a / b;
    Neg: |a, _b| -a, |a, _| -a;
    Abs: |a, _b| a.abs(), |a, _| a.abs();
    Copysign: |a, b| a.copysign(b), |a, b| a.copysign(b);
    Sqrt: |a, _b| a.sqrt(), |a, _| a.sqrt();
    Reciprocal: |a, _b| a.reciprocal(), |a, _| 1.0 / a;
    Round: |a, _b| a.round(), |a, _| a.round_ties_even();
    Floor: |a, _b| a.floor(), |a, _| a.floor();
    Ceil: |a, _b| a.ceil(), |a, _| a.ceil();
    Trunc: |a, _b| a.trunc(), |a, _| a.trunc();
    MulAdd: |a, b| a.mul_add(V::constant(2.0), b), |a, b| a * 2.0 + b;
    NegMulAdd: |a, b| a.neg_mul_add(V::constant(2.0), b), |a, b| b - a * 2.0;
    // The sign of a zero is not defined when the two differ in nothing else.
    Maximum: |a, b| a.maximum(b) + V::zero(),
        |a, b| if a.is_nan() || b.is_nan() { a + b } else { a.max(b) + 0.0 };
    Minimum: |a, b| a.minimum(b) + V::zero(),
        |a, b| if a.is_nan() || b.is_nan() { a + b } else { a.min(b) + 0.0 };
    Eq: |a, b| ones(a.eq(b)), |a, b| truth(a == b);
    Lt: |a, b| ones(a.lt(b)), |a, b| truth(a < b);
    Le: |a, b| ones(a.le(b)), |a, b| truth(a <= b);
    IsNan: |a, _b| ones(a.isnan()), |a, _| truth(a.is_nan());
    Not: |a, b| ones(!a.lt(b)), |a, b| truth(a >= b || a.is_nan() || b.is_nan());
    Both: |a, b| ones(a.lt(b) & b.lt(V::one())), |a, b| truth(a < b && b < 1.0);
    Either: |a, b| ones(a.lt(b) | b.lt(V::one())), |a, b| truth(a < b || b < 1.0);
    OnlyOne: |a, b| ones(a.lt(b) ^ b.lt(V::one())), |a, b| truth((a < b) != (b < 1.0));
    Select: |a, b| V::select(a.lt(b), b, a), |a, b| if a < b { b } else { a };
    ToAndFromBits: |a, _b| V::from_bits(a.to_bits()), |a, _| a;
    MapOne: |a, _b| a.map(|x| x + x), |a, _| a + a;
    MapTwo: |a, b| a.map2(b, |x, y| x - y), |a, b| a - b;
    WidenAndNarrow: |a, _b| V::narrow(a.widen()), |a, _| a;
}

struct Run<'a, F, T>(&'a F, &'a [T], &'a [T]);

impl<F: Operation, T: Real> Run<'_, F, T> {
    #[inline(always)]
    fn with<V: Vectorized<Element = T>>(&self) -> Vec<T> {
        let mut out = self.1.to_vec();
        for start in (0..out.len()).step_by(V::SIZE) {
            // SAFETY: the lengths are multiples of every vector size.
            unsafe {
                let a = V::loadu(self.1.as_ptr().add(start));
                let b = V::loadu(self.2.as_ptr().add(start));
                self.0.apply(a, b).storeu(out.as_mut_ptr().add(start));
            }
        }
        out
    }
}

impl<F: Operation, T: Real> Kernel for Run<'_, F, T> {
    /// The results with both kinds of vectors that a level has for a type.
    type Output = [Vec<T>; 2];

    #[inline(always)]
    fn run<I: Isa>(self) -> [Vec<T>; 2] {
        [self.with::<T::Vec<I>>(), self.with::<T::LongVec<I>>()]
    }
}

fn check(
    capability: CpuCapability,
    name: &str,
    operation: impl Operation,
    f32_: impl Fn(f32, f32) -> f32,
    f64_: impl Fn(f64, f64) -> f64,
) {
    let a: Vec<f64> = SPECIAL.iter().flat_map(|a| [*a; 16]).collect();
    let b: Vec<f64> = SPECIAL.iter().flat_map(|_| SPECIAL).collect();
    let results = with_capability(capability, Run(&operation, &a, &b)).unwrap();
    for (actual, i) in results.iter().flat_map(|actual| (0..a.len()).map(move |i| (actual, i))) {
        let expected = f64_(a[i], b[i]);
        let is_same =
            actual[i].to_bits() == expected.to_bits() || (actual[i].is_nan() && expected.is_nan());
        assert!(is_same, "{name}({}, {}) is {} on {capability:?}", a[i], b[i], actual[i]);
    }
    let [a, b] = [a, b].map(|x| x.into_iter().map(|x| x as f32).collect::<Vec<f32>>());
    let results = with_capability(capability, Run(&operation, &a, &b)).unwrap();
    for (actual, i) in results.iter().flat_map(|actual| (0..a.len()).map(move |i| (actual, i))) {
        let expected = f32_(a[i], b[i]);
        let is_same =
            actual[i].to_bits() == expected.to_bits() || (actual[i].is_nan() && expected.is_nan());
        assert!(is_same, "{name}({}, {}) is {} on {capability:?}", a[i], b[i], actual[i]);
    }
}

/// The partial accesses, the shifts and the functions that end a loop.
struct Rest;

impl Kernel for Rest {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        check_rest::<I::F32, I::F64>();
        check_rest::<I::LongF32, I::LongF64>();
    }
}

#[inline(always)]
fn check_rest<V: Vectorized<Element = f32>, W: Vectorized<Element = f64>>() {
    check_accesses::<V>();
    check_accesses::<W>();
    assert!(V::SIZE <= torch2rust_cpu::native::cpu::vec::MAX_SIZE);
    assert_eq!(V::SIZE, 2 * W::SIZE);
    let bits = V::splat(1.0).to_bits();
    let shifted = V::from_bits(bits.shr::<23>().shl::<23>());
    assert_eq!(shifted.sum(), V::SIZE as f32);
    let bits = W::splat(1.5).to_bits();
    let shifted = W::from_bits(bits.shr::<52>().shl::<52>());
    assert_eq!(shifted.sum(), W::SIZE as f64);
    let two = V::from_bits(bits_plus_one_exponent(V::one()));
    assert_eq!(two.largest(), 2.0);
}

#[inline(always)]
fn bits_plus_one_exponent<V: Vectorized<Element = f32>>(x: V) -> V::Bits {
    (x.to_bits() + V::Bits::splat(2 << 23)) - V::Bits::splat(1 << 23)
}

#[inline(always)]
fn check_accesses<V: Vectorized>() {
    let numbers: Vec<V::Element> =
        (1..=2 * V::SIZE).map(|i| V::Element::from_f64(i as f64)).collect();
    for count in 1..=V::SIZE {
        // The memory ends where the access has to end.
        let source = numbers[..count].to_vec().into_boxed_slice();
        let mut lanes = vec![V::Element::NAN; V::SIZE];
        let mut part = numbers.clone();
        // SAFETY: the places are inside the vectors.
        unsafe {
            let x = V::loadu_first(source.as_ptr(), count);
            x.storeu(lanes.as_mut_ptr());
            (-x).storeu_first(part.as_mut_ptr(), count);
        }
        for i in 0..2 * V::SIZE {
            let expected = if i < count { -numbers[i] } else { numbers[i] };
            assert_eq!(part[i], expected);
            if i < V::SIZE {
                assert_eq!(lanes[i], if i < count { numbers[i] } else { V::Element::ZERO });
            }
        }
        // SAFETY: as above.
        let x = unsafe { V::loadu(numbers.as_ptr()) };
        assert_eq!(x.first(), numbers[0]);
        assert_eq!(x.sum().to_f64(), (V::SIZE * (V::SIZE + 1) / 2) as f64);
        // The largest number and NaN are found in every lane.
        let is_lane = x.eq(V::constant(count as f64));
        let large = V::select(is_lane, V::constant(100.0), x);
        assert_eq!(large.largest().to_f64(), 100.0);
        assert!(V::select(is_lane, V::splat(V::Element::NAN), large).largest().is_nan());
        let is_last = x.eq(V::constant(count as f64));
        assert!(V::any(is_last));
        assert!(!V::all(is_last) && V::all(V::zero().lt(x)));
        assert!(!V::any(x.lt(V::one())));
    }
    // SAFETY: there are two vectors of numbers.
    let pair = unsafe { [0, V::SIZE].map(|start| V::loadu(numbers[start..].as_ptr())) };
    for (odd, own) in V::deinterleave2(pair[0], pair[1]).into_iter().enumerate() {
        let mut lanes = vec![V::Element::NAN; V::SIZE];
        // SAFETY: there is room for a vector.
        unsafe { own.storeu(lanes.as_mut_ptr()) };
        assert!((0..V::SIZE).all(|i| lanes[i] == numbers[2 * i + odd]));
    }
    for (half, own) in V::interleave2(pair[0], pair[1]).into_iter().enumerate() {
        let mut lanes = vec![V::Element::NAN; V::SIZE];
        // SAFETY: there is room for a vector.
        unsafe { own.storeu(lanes.as_mut_ptr()) };
        let expected = |i: usize| numbers[(half * V::SIZE + i) / 2 + (i % 2) * V::SIZE];
        assert!((0..V::SIZE).all(|i| lanes[i] == expected(i)));
        // SAFETY: as above.
        unsafe { own.flip().storeu(lanes.as_mut_ptr()) };
        assert!((0..V::SIZE).all(|i| lanes[i] == expected(V::SIZE - 1 - i)));
    }
    assert_eq!(V::Element::from_index(u32::MAX - 5).to_index(), u32::MAX - 5);
}

#[test]
fn accesses_shifts_and_masks() {
    for capability in capabilities() {
        with_capability(capability, Rest).unwrap();
    }
}

#[test]
fn levels_that_the_processor_lacks_are_refused() {
    for capability in CpuCapability::ALL {
        if !capability.is_available() {
            println!("skipped: this processor has no {}", capability.name());
            assert!(with_capability(capability, Rest).is_err());
        }
    }
}
