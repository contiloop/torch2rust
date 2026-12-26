// SPDX-License-Identifier: BSD-3-Clause

//! Elementary functions for vectors. They replace SLEEF, which the original calls, and the functions
//! that `aten/src/ATen/cpu/vec/` takes from Arm's Optimized Routines.
//!
//! | function | largest error, `f32` | `f64` | how |
//! |---|---|---|---|
//! | `exp` | 1.0 | 1.0 | `2^n e^r` with a polynomial for `e^r` |
//! | `log`, `log1p` | 1.0 | 0.9 | `k ln 2 + log(1 + f)` with a polynomial or a series in `f / (2 + f)` |
//! | `tanh` | 1.1 | 1.0 | an odd polynomial near 0, and `1 - 2 / (e^2x + 1)` |
//! | `sin`, `cos` | 0.8 | 0.8 | the rest modulo pi or a half of it, and a polynomial, in `f64` |
//! | `erf` | 1.1 | 0.8 | a polynomial near 0, and `1 - e^p(x)`; single numbers in `f64` |
//! | `pow` | 0.6 | of the system | through `f64`; single numbers in `f64` |
//!
//! The errors are in units in the last place, measured by `tests/elementary.rs` against exact values.
//! SLEEF promises 1.0 for the functions that the original calls. Infinities, NaN, numbers below the
//! normal range and the sign of zero give what the C standard says.
//!
//! The coefficients are minimax fits, computed with 200 bits by the algorithm of Remez. The
//! reductions are those of Cody and Waite: constants are split so that the products with the first
//! parts are exact. The series for the logarithm, the polynomials for `sin` and
//! `cos` in `f64` and the method for `erf` in `f64` come from fdlibm,
//! the splitting of `erf` in `f32` from N. Juffa's `my_erff`, and the scaling in `log1p` from Arm's
//! Optimized Routines.

use super::vec_base::{Bits, Isa, Real, Vectorized};
use std::f64::consts::{FRAC_1_PI, FRAC_2_PI};

/// `c0 + c1 x + ...` with the last coefficient first.
macro_rules! polynomial {
    ($x:expr; $last:expr $(, $c:expr)*) => {{
        let x = $x;
        let sum = V::splat($last);
        $(let sum = sum.mul_add(x, V::splat($c));)*
        sum
    }};
}

/// Adding this to a number that is not large rounds it to an integer, which is then in the low bits.
const SHIFT_F32: f32 = 12_582_912.0;
const SHIFT_F64: f64 = 6_755_399_441_055_744.0;

/// The first parts of the logarithm of 2 have so few digits that their products with exponents are
/// exact.
const LN_2_F32: [f32; 2] = [0.693_359_4, -2.121_944_4e-4];
const LN_2_F64: [f64; 2] = [6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10];

/// `x = n ln 2 + r`. Returns `n`, both as a number and in the low bits of one, and `e^r - 1`.
#[inline(always)]
fn reduce_exp_f32<V: Vectorized<Element = f32>>(x: V) -> (V, V) {
    let shifted = x.mul_add(V::splat(std::f32::consts::LOG2_E), V::splat(SHIFT_F32));
    let n = shifted - V::splat(SHIFT_F32);
    let r = n.neg_mul_add(V::splat(LN_2_F32[0]), x);
    let r = n.neg_mul_add(V::splat(LN_2_F32[1]), r);
    let p = polynomial!(r; 1.381_432_5e-3, 8.368_851e-3, 4.166_84e-2, 1.666_652e-1, 0.499_999_94);
    (shifted, (r * r).mul_add(p, r))
}

/// `e^x` for numbers whose result is in the normal range.
#[inline(always)]
fn exp_normal_f32<V: Vectorized<Element = f32>>(x: V) -> V {
    let (shifted, e) = reduce_exp_f32(x);
    let n = shifted.to_bits().shl::<23>();
    let scale = V::from_bits(n + V::one().to_bits());
    e.mul_add(scale, scale)
}

/// `k ln 2 + log(1 + f)` for `1 + f` between the square roots of 1/2 and 2, as a sum of two numbers.
#[inline(always)]
fn log_sum_f32<V: Vectorized<Element = f32>>(k: V, f: V) -> (V, V) {
    let p = polynomial!(
        f; 6.746_647_5e-2, -1.167_970_15e-1, 1.189_032_8e-1, -1.240_512_7e-1, 1.421_922_2e-1,
        -1.666_800_7e-1, 2.000_213_4e-1, -2.500_001e-1, 3.333_331_3e-1
    );
    let rest = f * f * f.mul_add(p, V::splat(-0.5));
    // What the first sum loses goes to the smaller numbers.
    let large = k * V::splat(LN_2_F32[0]);
    let sum = large + f;
    let lost = f - (sum - large);
    (sum, k.mul_add(V::splat(LN_2_F32[1]), rest) + lost)
}

/// The square root of 1/2, where the reduced arguments of the logarithm begin.
const SQRT_HALF_F32: u32 = std::f32::consts::FRAC_1_SQRT_2.to_bits();
const SQRT_HALF_F64: u64 = std::f64::consts::FRAC_1_SQRT_2.to_bits();

/// `k` with `x = 2^k m` for `m` from the square root of 1/2 to that of 2, as a number, and the bits
/// of `x` as a distance from the root, whose upper bits are `k + 256`.
#[inline(always)]
fn exponent_f32<V: Vectorized<Element = f32>>(x: V) -> (V, V::Bits) {
    let distance = x.to_bits() - V::Bits::splat(SQRT_HALF_F32.wrapping_add(256 << 23));
    let k = distance.shr::<23>() | V::Bits::splat(8_388_608f32.to_bits());
    (V::from_bits(k) - V::splat(8_388_608.0 + 256.0), distance)
}

/// The logarithm of `2^-shift x` for a number in the normal range.
#[inline(always)]
fn log_normal_f32<V: Vectorized<Element = f32>>(x: V, shift: V) -> V {
    let (k, distance) = exponent_f32(x);
    let mantissa = V::Bits::splat((1 << 23) - 1);
    let m = V::from_bits((distance & mantissa) + V::Bits::splat(SQRT_HALF_F32));
    let (sum, rest) = log_sum_f32(k - shift, m - V::one());
    sum + rest
}

/// `sin(x + shift * pi)`, where `shift` is 0 or 1/2. Computed in `f64`: in `f32`, the digits of the
/// rest modulo pi would need as many instructions and still round the result badly near 1.
#[inline(always)]
fn sin_f32<V: Vectorized<Element = f32>>(x: V, shift: f64) -> V {
    let [low, high] = x.widen();
    V::narrow([sin_of_half(low, shift), sin_of_half(high, shift)])
}

/// [`sin_f32`] for a half of the vector.
#[inline(always)]
fn sin_of_half<V: Vectorized<Element = f64>>(x: V, shift: f64) -> V {
    let turns = x.mul_add(V::splat(FRAC_1_PI), V::splat(shift));
    let shifted = turns + V::splat(SHIFT_F64);
    let n = (shifted - V::splat(SHIFT_F64)) - V::splat(shift);
    let r = n.neg_mul_add(V::splat(2.0 * HALF_PI[0]), x);
    let r = n.neg_mul_add(V::splat(2.0 * (HALF_PI[1] + HALF_PI[2])), r);
    // After an odd multiple of pi, the sine has the other sign.
    let r = V::from_bits(r.to_bits() ^ shifted.to_bits().shl::<63>());
    let square = r * r;
    const C: [f32; 4] = [2.605_48e-6, -1.980_947_4e-4, 8.333_065e-3, -1.666_666e-1];
    let [c0, c1, c2, c3] = C.map(f64::from);
    let p = polynomial!(square; c0, c1, c2, c3);
    (r * square).mul_add(p, r).copysign(r)
}

/// Half of pi in parts. The products of the first two with whole numbers up to 2^20 are exact.
const HALF_PI: [f64; 3] =
    [1.570_796_326_734_125_6, 6.077_100_506_303_966e-11, 2.022_266_248_795_950_6e-21];

/// Up to here, multiples of pi are few enough for these products.
const MAX_ANGLE: f64 = 1e6;

/// Leaves large angles, infinities and NaN to a function for single numbers.
#[inline(always)]
fn or_single<V: Vectorized>(
    x: V,
    limit: V::Element,
    result: V,
    single: impl Fn(V::Element) -> V::Element,
) -> V {
    let is_large = !x.abs().le(V::splat(limit));
    if V::any(is_large) { V::select(is_large, x.map(single), result) } else { result }
}

impl Real for f32 {
    type Lane = u32;
    type Vec<I: Isa> = I::F32;
    type LongVec<I: Isa> = I::LongF32;

    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    const NAN: f32 = f32::NAN;
    const INFINITY: f32 = f32::INFINITY;

    #[inline(always)]
    fn from_f64(value: f64) -> f32 {
        value as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.into()
    }
    #[inline(always)]
    fn from_index(index: u32) -> f32 {
        f32::from_bits(index)
    }
    #[inline(always)]
    fn to_index(self) -> u32 {
        self.to_bits()
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn sqrt(self) -> f32 {
        self.sqrt()
    }
    #[inline(always)]
    fn powf(self, exponent: f32) -> f32 {
        self.powf(exponent)
    }

    #[inline(always)]
    fn exp<V: Vectorized<Element = f32>>(x: V) -> V {
        if V::all(x.abs().le(V::splat(87.0))) {
            return exp_normal_f32(x);
        }
        // Beyond these limits the result is 0 or infinite.
        let x = x.maximum(V::splat(-110.0)).minimum(V::splat(100.0));
        let (shifted, e) = reduce_exp_f32(x);
        // 2^n itself may be outside the normal range, but not the powers of the two halves of n.
        let n = shifted.to_bits() - V::Bits::splat(SHIFT_F32.to_bits());
        let half = (n + V::Bits::splat(512)).shr::<1>() - V::Bits::splat(256);
        let power = |n: V::Bits| V::from_bits((n + V::Bits::splat(127)).shl::<23>());
        let scale = power(half);
        e.mul_add(scale, scale) * power(n - half)
    }

    #[inline(always)]
    fn log<V: Vectorized<Element = f32>>(x: V) -> V {
        let infinity = V::splat(f32::INFINITY);
        if V::all(V::splat(f32::MIN_POSITIVE).le(x) & x.lt(infinity)) {
            return log_normal_f32(x, V::zero());
        }
        let is_small = x.lt(V::splat(f32::MIN_POSITIVE));
        let normal = V::select(is_small, x * V::splat(8_388_608.0), x);
        let result = log_normal_f32(normal, V::select(is_small, V::splat(23.0), V::zero()));
        let result = V::select(x.eq(infinity), x, result);
        let result = V::select(x.eq(V::zero()), V::splat(f32::NEG_INFINITY), result);
        V::select(V::zero().le(x), result, V::splat(f32::NAN))
    }

    #[inline(always)]
    fn log1p<V: Vectorized<Element = f32>>(x: V) -> V {
        let sum = x + V::one();
        let (k, distance) = exponent_f32(sum);
        // f = 2^-k (1 + x) - 1, but from x itself, because the sum above has lost digits.
        let exponent = (distance - V::Bits::splat(256 << 23)) & V::Bits::splat(!((1 << 23) - 1));
        let scaled = V::from_bits(x.to_bits() - exponent);
        let four = V::from_bits(V::splat(4.0).to_bits() - exponent);
        let shift = four.mul_add(V::splat(0.25), V::splat(-1.0));
        let f = scaled + shift;
        // The derivative of log(1 + f) is close enough to 1 for what this sum loses.
        let lost = scaled - (f - shift);
        let (large, rest) = log_sum_f32(k, f);
        let result = large + (rest + lost);
        // The number itself, if it is that small. This keeps the sign of zero.
        let result = V::select(sum.eq(V::one()) | x.eq(V::splat(f32::INFINITY)), x, result);
        let result = V::select(sum.eq(V::zero()), V::splat(f32::NEG_INFINITY), result);
        V::select(V::zero().le(sum), result, V::splat(f32::NAN))
    }

    #[inline(always)]
    fn tanh<V: Vectorized<Element = f32>>(x: V) -> V {
        let size = x.abs();
        let square = x * x;
        let p = polynomial!(
            square; -3.580_069e-4, 2.299_929e-3, -7.944_305e-3, 2.148_555_2e-2, -5.387_946_3e-2,
            1.333_234e-1, -3.333_329_6e-1
        );
        let near = (x * square).mul_add(p, x);
        // From 10 on, the result is 1.
        let double = size.minimum(V::splat(10.0)) + size.minimum(V::splat(10.0));
        let far = V::one() - V::splat(2.0) / (exp_normal_f32(double) + V::one());
        V::select(size.lt(V::one()), near, far).copysign(x)
    }

    #[inline(always)]
    fn sin<V: Vectorized<Element = f32>>(x: V) -> V {
        or_single(x, MAX_ANGLE as f32, sin_f32(x, 0.0), |x| f64::from(x).sin() as f32)
    }

    #[inline(always)]
    fn cos<V: Vectorized<Element = f32>>(x: V) -> V {
        or_single(x, MAX_ANGLE as f32, sin_f32(x, 0.5), |x| f64::from(x).cos() as f32)
    }

    #[inline(always)]
    fn erf<V: Vectorized<Element = f32>>(x: V) -> V {
        let size = x.abs();
        let square = x * x;
        let p = polynomial!(
            square; 8.185_098e-5, -8.097_705_4e-4, 5.196_952_3e-3, -2.685_770_6e-2, 1.128_366_4e-1,
            -3.761_263_2e-1, 1.283_791_7e-1
        );
        let near = x.mul_add(p, x);
        // From 4 on, the result is 1.
        let t = size.minimum(V::splat(4.0));
        let q = polynomial!(
            t; -1.043_401_7e-5, 3.148_664_5e-4, -3.610_373e-3, 2.369_462_5e-2, -1.061_591_1e-1,
            -6.351_98e-1, -1.286_370_8e-1
        );
        let far = V::one() - exp_normal_f32(q.mul_add(t, -t));
        V::select(size.lt(V::splat(0.92)), near, far.copysign(x))
    }

    #[inline(always)]
    fn pow<V: Vectorized<Element = f32>>(x: V, exponent: V) -> V {
        let infinity = V::splat(f32::INFINITY);
        let is_simple = V::zero().lt(x) & x.lt(infinity) & exponent.abs().lt(infinity);
        let ([x0, x1], [e0, e1]) = (x.widen(), exponent.widen());
        // In `f64`, no number of `f32` is below the normal range.
        let halves = [exp_f64(e0 * log_normal_f64(x0)), exp_f64(e1 * log_normal_f64(x1))];
        let result = V::narrow(halves);
        if V::any(!is_simple) {
            return V::select(is_simple, result, x.map2(exponent, f32::powf));
        }
        result
    }
}

/// `e^x`.
#[inline(always)]
fn exp_f64<V: Vectorized<Element = f64>>(x: V) -> V {
    // As for `f32`.
    if V::all(x.abs().le(V::splat(708.0))) {
        return exp_normal_f64(x);
    }
    let x = x.maximum(V::splat(-760.0)).minimum(V::splat(720.0));
    let (shifted, e) = reduce_exp_f64(x);
    let n = shifted.to_bits() - V::Bits::splat(SHIFT_F64.to_bits());
    let half = (n + V::Bits::splat(4096)).shr::<1>() - V::Bits::splat(2048);
    let power = |n: V::Bits| V::from_bits((n + V::Bits::splat(1023)).shl::<52>());
    let scale = power(half);
    e.mul_add(scale, scale) * power(n - half)
}

#[inline(always)]
fn reduce_exp_f64<V: Vectorized<Element = f64>>(x: V) -> (V, V) {
    let shifted = x.mul_add(V::splat(std::f64::consts::LOG2_E), V::splat(SHIFT_F64));
    let n = shifted - V::splat(SHIFT_F64);
    let r = n.neg_mul_add(V::splat(LN_2_F64[0]), x);
    let r = n.neg_mul_add(V::splat(LN_2_F64[1]), r);
    let p = polynomial!(
        r; 2.119_573_660_011_747_3e-9, 2.510_227_423_995_092e-8, 2.755_651_131_227_002_7e-7,
        2.755_726_248_844_500_4e-6, 2.480_158_802_883_991_4e-5, 1.984_126_986_955_150_7e-4,
        1.388_888_888_862_294_1e-3, 8.333_333_333_327_428e-3, 4.166_666_666_666_702_5e-2,
        1.666_666_666_666_666_7e-1, 0.5
    );
    (shifted, (r * r).mul_add(p, r))
}

/// As for `f32`.
#[inline(always)]
fn exp_normal_f64<V: Vectorized<Element = f64>>(x: V) -> V {
    let (shifted, e) = reduce_exp_f64(x);
    let n = shifted.to_bits().shl::<52>();
    let scale = V::from_bits(n + V::one().to_bits());
    e.mul_add(scale, scale)
}

/// As for `f32`. With `s = f / (2 + f)`, the logarithm of `1 + f = (1 + s) / (1 - s)` is an odd series
/// in `s`.
#[inline(always)]
fn log_sum_f64<V: Vectorized<Element = f64>>(k: V, f: V) -> (V, V) {
    let s = f / (f + V::splat(2.0));
    let z = s * s;
    let series = z * polynomial!(
        z; 1.479_858_778_928_240_8e-1, 1.531_380_448_993_984e-1, 1.818_357_322_486_574_8e-1,
        2.222_219_841_647_886e-1, 2.857_142_874_376_54e-1, 3.999_999_999_940_919_7e-1,
        6.666_666_666_666_735e-1
    );
    let half_square = V::splat(0.5) * f * f;
    let rest = s.mul_add(half_square + series, -half_square);
    let large = k * V::splat(LN_2_F64[0]);
    let sum = large + f;
    let lost = f - (sum - large);
    (sum, k.mul_add(V::splat(LN_2_F64[1]), rest) + lost)
}

/// As for `f32`, with `k + 1024`.
#[inline(always)]
fn exponent_f64<V: Vectorized<Element = f64>>(x: V) -> (V, V::Bits) {
    const TWO_52: f64 = 4_503_599_627_370_496.0;
    let distance = x.to_bits() - V::Bits::splat(SQRT_HALF_F64.wrapping_sub(1024 << 52));
    let k = distance.shr::<52>() | V::Bits::splat(TWO_52.to_bits());
    (V::from_bits(k) - V::splat(TWO_52 + 1024.0), distance)
}

/// The logarithm of a positive number in the normal range.
#[inline(always)]
fn log_normal_f64<V: Vectorized<Element = f64>>(x: V) -> V {
    let (k, distance) = exponent_f64(x);
    let mantissa = V::Bits::splat((1 << 52) - 1);
    let m = V::from_bits((distance & mantissa) + V::Bits::splat(SQRT_HALF_F64));
    let (sum, rest) = log_sum_f64(k, m - V::one());
    sum + rest
}

/// `sin(x + quarters * pi / 2)`. The rest modulo a quarter of a turn is at most `pi / 4`, where the
/// polynomials of fdlibm for sine and cosine round well.
#[inline(always)]
fn sin_f64<V: Vectorized<Element = f64>>(x: V, quarters: u64) -> V {
    let shifted = x.mul_add(V::splat(FRAC_2_PI), V::splat(SHIFT_F64));
    let n = shifted - V::splat(SHIFT_F64);
    let r = n.neg_mul_add(V::splat(HALF_PI[0]), x);
    let product = n * V::splat(HALF_PI[1]);
    let rest = r - product;
    // What the subtraction loses is added again, times the derivative.
    let lost = n.neg_mul_add(V::splat(HALF_PI[2]), (r - rest) - product);
    let square = rest * rest;
    let p = polynomial!(
        square; 1.589_690_995_211_55e-10, -2.505_076_025_340_686_3e-8, 2.755_731_370_707_006_8e-6,
        -1.984_126_982_985_795e-4, 8.333_333_333_322_49e-3, -1.666_666_666_666_663_2e-1
    );
    let half = V::splat(0.5) * square;
    let large = V::one() - half;
    let sine = rest + (rest * square).mul_add(p, lost * large);
    let p = polynomial!(
        square; -1.135_964_755_778_819_5e-11, 2.087_572_321_298_175e-9, -2.755_731_435_139_066_3e-7,
        2.480_158_728_947_673e-5, -1.388_888_888_887_411e-3, 4.166_666_666_666_66e-2
    );
    let small = (square * square).mul_add(p, sine.neg_mul_add(lost, (V::one() - large) - half));
    let cosine = large + small;
    let quarter = shifted.to_bits() + V::Bits::splat(quarters);
    let is_even = V::from_bits(quarter & V::Bits::splat(1)).eq(V::zero());
    let result = V::select(is_even, sine.copysign(rest), cosine);
    V::from_bits(result.to_bits() ^ (quarter.shr::<1>().shl::<63>()))
}

impl Real for f64 {
    type Lane = u64;
    type Vec<I: Isa> = I::F64;
    type LongVec<I: Isa> = I::LongF64;

    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    const NAN: f64 = f64::NAN;
    const INFINITY: f64 = f64::INFINITY;

    #[inline(always)]
    fn from_f64(value: f64) -> f64 {
        value
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn from_index(index: u32) -> f64 {
        f64::from_bits(index.into())
    }
    #[inline(always)]
    fn to_index(self) -> u32 {
        self.to_bits() as u32
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn sqrt(self) -> f64 {
        self.sqrt()
    }
    #[inline(always)]
    fn powf(self, exponent: f64) -> f64 {
        self.powf(exponent)
    }

    #[inline(always)]
    fn exp<V: Vectorized<Element = f64>>(x: V) -> V {
        exp_f64(x)
    }

    #[inline(always)]
    fn log<V: Vectorized<Element = f64>>(x: V) -> V {
        const TWO_52: f64 = 4_503_599_627_370_496.0;
        let is_small = x.lt(V::splat(f64::MIN_POSITIVE));
        let normal = V::select(is_small, x * V::splat(TWO_52), x);
        let (k, distance) = exponent_f64(normal);
        let k = k - V::select(is_small, V::splat(52.0), V::zero());
        let mantissa = V::Bits::splat((1 << 52) - 1);
        let m = V::from_bits((distance & mantissa) + V::Bits::splat(SQRT_HALF_F64));
        let (sum, rest) = log_sum_f64(k, m - V::one());
        let result = sum + rest;
        let result = V::select(x.eq(V::splat(f64::INFINITY)), x, result);
        let result = V::select(x.eq(V::zero()), V::splat(f64::NEG_INFINITY), result);
        V::select(V::zero().le(x), result, V::splat(f64::NAN))
    }

    #[inline(always)]
    fn log1p<V: Vectorized<Element = f64>>(x: V) -> V {
        let sum = x + V::one();
        let (k, distance) = exponent_f64(sum);
        let exponent = (distance - V::Bits::splat(1024 << 52)) & V::Bits::splat(!((1 << 52) - 1));
        let scaled = V::from_bits(x.to_bits() - exponent);
        let four = V::from_bits(V::splat(4.0).to_bits() - exponent);
        let shift = four.mul_add(V::splat(0.25), V::splat(-1.0));
        let f = scaled + shift;
        let lost = scaled - (f - shift);
        let (large, rest) = log_sum_f64(k, f);
        let result = large + (rest + lost);
        let result = V::select(sum.eq(V::one()) | x.eq(V::splat(f64::INFINITY)), x, result);
        let result = V::select(sum.eq(V::zero()), V::splat(f64::NEG_INFINITY), result);
        V::select(V::zero().le(sum), result, V::splat(f64::NAN))
    }

    #[inline(always)]
    fn tanh<V: Vectorized<Element = f64>>(x: V) -> V {
        let size = x.abs();
        let square = x * x;
        let p = polynomial!(
            square; -1.772_836_533_099_765_3e-6, 1.043_224_326_634_223_8e-5,
            -3.497_669_719_336_226e-5, 9.458_713_375_858_15e-5, -2.382_402_133_702_357_3e-4,
            5.897_858_591_660_958e-4, -1.455_787_779_146_719e-3, 3.592_121_749_060_750_3e-3,
            -8.863_234_954_336_276e-3, 2.186_948_850_218_342_3e-2, -5.396_825_396_706_808e-2,
            1.333_333_333_333_124_3e-1, -3.333_333_333_333_333e-1
        );
        let near = (x * square).mul_add(p, x);
        // From 20 on, the result is 1.
        let double = size.minimum(V::splat(20.0)) + size.minimum(V::splat(20.0));
        let far = V::one() - V::splat(2.0) / (exp_normal_f64(double) + V::one());
        V::select(size.lt(V::splat(0.7)), near, far).copysign(x)
    }

    #[inline(always)]
    fn sin<V: Vectorized<Element = f64>>(x: V) -> V {
        or_single(x, MAX_ANGLE, sin_f64(x, 0), f64::sin)
    }

    #[inline(always)]
    fn cos<V: Vectorized<Element = f64>>(x: V) -> V {
        or_single(x, MAX_ANGLE, sin_f64(x, 1), f64::cos)
    }

    #[inline(always)]
    fn erf<V: Vectorized<Element = f64>>(x: V) -> V {
        x.map(erf)
    }

    #[inline(always)]
    fn pow<V: Vectorized<Element = f64>>(x: V, exponent: V) -> V {
        x.map2(exponent, f64::powf)
    }
}

/// The error function for one number, as `s_erf.c` of fdlibm computes it (Copyright (C) 1993 by Sun
/// Microsystems, Inc.; permission to use, copy, modify, and distribute this software is freely
/// granted, provided that this notice is preserved).
pub(crate) fn erf(x: f64) -> f64 {
    fn ratio(x: f64, p: &[f64], q: &[f64]) -> f64 {
        let sum = |c: &[f64]| c.iter().rev().fold(0.0, |sum, c| sum * x + c);
        sum(p) / sum(q)
    }
    const EFX: f64 = 1.283_791_670_955_126e-1;
    const ERX: f64 = 8.450_629_115_104_675e-1;
    const PP: [f64; 5] = [
        1.283_791_670_955_125_6e-1,
        -3.250_421_072_470_015e-1,
        -2.848_174_957_559_851e-2,
        -5.770_270_296_489_442e-3,
        -2.376_301_665_665_016_3e-5,
    ];
    const QQ: [f64; 6] = [
        1.0,
        3.979_172_239_591_553_5e-1,
        6.502_224_998_876_73e-2,
        5.081_306_281_875_766e-3,
        1.324_947_380_043_216_4e-4,
        -3.960_228_278_775_368e-6,
    ];
    const PA: [f64; 7] = [
        -2.362_118_560_752_659_4e-3,
        4.148_561_186_837_483_3e-1,
        -3.722_078_760_357_013e-1,
        3.183_466_199_011_617_5e-1,
        -1.108_946_942_823_966_8e-1,
        3.547_830_432_561_823_6e-2,
        -2.166_375_594_868_791e-3,
    ];
    const QA: [f64; 7] = [
        1.0,
        1.064_208_804_008_442_3e-1,
        5.403_979_177_021_71e-1,
        7.182_865_441_419_627e-2,
        1.261_712_198_087_616_4e-1,
        1.363_708_391_202_905e-2,
        1.198_449_984_679_910_7e-2,
    ];
    const RA: [f64; 8] = [
        -9.864_944_034_847_148e-3,
        -6.938_585_727_071_818e-1,
        -1.055_862_622_532_329_1e1,
        -6.237_533_245_032_600_6e1,
        -1.623_966_694_625_734_7e2,
        -1.846_050_929_067_110_4e2,
        -8.128_743_550_630_66e1,
        -9.814_329_344_169_145,
    ];
    const SA: [f64; 9] = [
        1.0,
        1.965_127_166_743_925_7e1,
        1.376_577_541_435_190_4e2,
        4.345_658_774_752_292_3e2,
        6.453_872_717_332_679e2,
        4.290_081_400_275_678_3e2,
        1.086_350_055_417_794_4e2,
        6.570_249_770_319_282,
        -6.042_441_521_485_81e-2,
    ];
    const RB: [f64; 7] = [
        -9.864_942_924_700_1e-3,
        -7.992_832_376_805_23e-1,
        -1.775_795_491_775_475_2e1,
        -1.606_363_848_558_219_2e2,
        -6.375_664_433_683_896e2,
        -1.025_095_131_611_077_2e3,
        -4.835_191_916_086_514e2,
    ];
    const SB: [f64; 8] = [
        1.0,
        3.033_806_074_348_246e1,
        3.257_925_129_965_739e2,
        1.536_729_586_084_437e3,
        3.199_858_219_508_595_5e3,
        2.553_050_406_433_164_4e3,
        4.745_285_412_069_553_7e2,
        -2.244_095_244_658_582e1,
    ];
    let size = x.abs();
    if size < 0.84375 {
        if size < 2f64.powi(-28) {
            return x + EFX * x;
        }
        return x + x * ratio(x * x, &PP, &QQ);
    }
    if size < 1.25 {
        return (ERX + ratio(size - 1.0, &PA, &QA)).copysign(x);
    }
    if size >= 6.0 {
        return 1f64.copysign(x);
    }
    if size.is_nan() {
        return x;
    }
    let inverse = 1.0 / (size * size);
    let r = if size < 1.0 / 0.35 { ratio(inverse, &RA, &SA) } else { ratio(inverse, &RB, &SB) };
    // The square of the upper half of the number is exact.
    let upper = f64::from_bits(size.to_bits() & 0xffff_ffff_0000_0000);
    let e = (-upper * upper - 0.5625).exp() * ((upper - size) * (upper + size) + r).exp();
    (1.0 - e / size).copysign(x)
}
