// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/UnaryOps.mm (missing: conj_physical, logit)
//   partial aten/src/ATen/native/mps/operations/UnaryKernel.mm (missing: angle, digamma, lgamma, polygamma)
//   partial aten/src/ATen/native/mps/kernels/UnaryKernel.metal (missing: angle, digamma, lgamma, polygamma)
//   replaced aten/src/ATen/native/cuda/AbsKernel.cu
//   partial aten/src/ATen/native/cuda/UnaryFractionKernels.cu (missing: round with decimals)
//   replaced aten/src/ATen/native/cuda/UnaryGeometricAcosKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricAcoshKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricAsinKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricAsinhKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricAtanKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricAtanhKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricCosKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricCoshKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricSinhKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricTanKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricSinKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryGeometricTanhKernel.cu
//   replaced aten/src/ATen/native/cuda/UnaryLogKernels.cu
//   partial aten/src/ATen/native/cuda/UnaryOpsKernel.cu (missing: frexp, nan_to_num)
//   replaced aten/src/ATen/native/cuda/UnarySignKernels.cu

//! Functions of one element.

use super::elem::Elem;
use super::loops::{elementwise, operations};
use cubecl::prelude::*;
use torch2rust_aten::TensorIterator;
use torch2rust_c10::{Result, Scalar};

operations! {
    /// Functions of real numbers.
    Real {
        Acos => acos(x),
        Asin => asin(x),
        Atan => atan(x),
        Acosh => acosh(x),
        Asinh => asinh(x),
        Atanh => atanh(x),
        Sinh => sinh(x),
        Cosh => cosh(x),
        Tan => tan(x),
        Exp2 => exp2(x),
        Expm1 => expm1(x),
        Log2 => log2(x),
        Log10 => log10(x),
        Sinc => sinc(x),
        Erf => erf(x),
        Erfc => erfc(x),
        Erfinv => erfinv(x),
        Entr => special_entr(x),
        Ndtri => special_ndtri(x),
        LogNdtr => special_log_ndtr(x),
        Erfcx => special_erfcx(x),
        Cos => cos(x),
        Ceil => ceil(x),
        Exp => exp(x),
        Trunc => trunc(x),
        Frac => frac(x),
        Floor => floor(x),
        Log => log(x),
        Logit => logit(x,eps),
        MetalLogit => metal_logit(x,eps),
        NanToNum => nan_to_num(x,nan,pos,neg),
        Log1p => log1p(x),
        Reciprocal => reciprocal(x),
        Round => round(x),
        // To a number of digits before or behind the point.
        RoundToDigits => round_to_digits(x, scale),
        RoundToTens => round_to_tens(x, scale),
        Rsqrt => rsqrt(x),
        Sigmoid => sigmoid(x),
        Sin => sin(x),
        Sqrt => sqrt(x),
        Tanh => tanh(x),
    }
}

operations! {
    /// Functions of numbers of any type.
    Unary {
        Abs => abs(x),
        LogicalNot => logical_not(x),
        Neg => neg(x),
        Sign => sign(x),
    }
}

#[cube]
fn acos<F: Float>(x: F) -> F {
    x.acos()
}

#[cube]
fn asin<F: Float>(x: F) -> F {
    x.asin()
}

#[cube]
fn atan<F: Float>(x: F) -> F {
    x.atan()
}

#[cube]
fn acosh<F: Float>(x: F) -> F {
    x.acosh()
}

#[cube]
fn asinh<F: Float>(x: F) -> F {
    x.asinh()
}

#[cube]
fn atanh<F: Float>(x: F) -> F {
    x.atanh()
}

#[cube]
fn sinh<F: Float>(x: F) -> F {
    x.sinh()
}

#[cube]
fn cosh<F: Float>(x: F) -> F {
    x.cosh()
}

#[cube]
fn tan<F: Float>(x: F) -> F {
    x.tan()
}

#[cube]
fn exp2<F: Float>(x: F) -> F {
    (x * F::cast_from(core::f64::consts::LN_2)).exp()
}

#[cube]
fn expm1<F: Float>(x: F) -> F {
    select(x == F::from_int(0), x, x.exp_m1())
}

#[cube]
fn log2<F: Float>(x: F) -> F {
    x.ln() / F::cast_from(core::f64::consts::LN_2)
}

#[cube]
fn log10<F: Float>(x: F) -> F {
    x.ln() / F::cast_from(core::f64::consts::LN_10)
}

#[cube]
fn sinc<F: Float>(x: F) -> F {
    let y = x * F::cast_from(core::f64::consts::PI);
    select(x == F::from_int(0), F::from_int(1), y.sin() / y)
}

#[cube]
fn cos<F: Float>(x: F) -> F {
    x.cos()
}

#[cube]
fn ceil<F: Float>(x: F) -> F {
    x.ceil()
}

#[cube]
fn exp<F: Float>(x: F) -> F {
    x.exp()
}

#[cube]
fn trunc<F: Float>(x: F) -> F {
    x.trunc()
}

#[cube]
fn frac<F: Float>(x: F) -> F {
    x - x.trunc()
}

#[cube]
fn floor<F: Float>(x: F) -> F {
    x.floor()
}

#[cube]
fn log<F: Float>(x: F) -> F {
    x.ln()
}

/// Corrects for the digits that `1 + x` loses, by the ratio of `x` to what was added in fact.
#[cube]
fn log1p<F: Float>(x: F) -> F {
    let one = F::new(1.0_f32);
    let sum = one + x;
    let added = sum - one;
    // Infinity divided by itself is no number, and nothing is lost for large numbers.
    let is_small = x.abs() < one;
    let corrected = select(added == F::new(0.0_f32), x, sum.ln() * (x / added));
    select(is_small, corrected, sum.ln())
}

#[cube]
fn reciprocal<F: Float>(x: F) -> F {
    x.recip()
}

#[cube]
fn round<F: Float>(x: F) -> F {
    x.round()
}

#[cube]
fn round_to_digits<F: Float>(x: F, scale: F) -> F {
    (x * scale).round() / scale
}

#[cube]
fn round_to_tens<F: Float>(x: F, scale: F) -> F {
    (x / scale).round() * scale
}

#[cube]
fn rsqrt<F: Float>(x: F) -> F {
    x.inverse_sqrt()
}

#[cube]
pub(crate) fn sigmoid<F: Float>(x: F) -> F {
    (F::new(1.0_f32) + (-x).exp()).recip()
}

#[cube]
fn sin<F: Float>(x: F) -> F {
    x.sin()
}

#[cube]
fn sqrt<F: Float>(x: F) -> F {
    x.sqrt()
}

#[cube]
fn tanh<F: Float>(x: F) -> F {
    x.tanh()
}

#[cube]
fn abs<E: Numeric>(x: E) -> E {
    x.abs()
}

#[cube]
fn logical_not<E: Numeric>(x: E) -> E {
    E::cast_from(x == E::from_int(0))
}

#[cube]
fn neg<E: Numeric>(x: E) -> E {
    // `0 - x` would lose the sign of zero.
    x * E::from_int(-1)
}

/// 0 for NaN, as in the original.
#[cube]
fn sign<E: Numeric>(x: E) -> E {
    let zero = E::from_int(0);
    E::cast_from(x > zero) - E::cast_from(x < zero)
}

pub(crate) fn real_kernel(iter: &TensorIterator, op: Real) -> Result<()> {
    use super::complex::{Op, pointwise};
    if iter.device(0).is_mps()
        && matches!(op, Real::Frac)
        && !iter.input_dtype(0).is_floating_type()
    {
        return Err(torch2rust_c10::torch_error!(
            Runtime,
            "frac requires floating point input on mps"
        ));
    }
    if iter.input_dtype(0).is_complex_type() {
        let op = match op {
            Real::Log => Op::Log,
            Real::Log1p => Op::Log1p,
            Real::Rsqrt => Op::Rsqrt,
            Real::Tanh => Op::Tanh,
            Real::Sin => Op::Sin,
            Real::Acos => Op::Acos,
            Real::Asin => Op::Asin,
            Real::Atan => Op::Atan,
            Real::Acosh => Op::Acosh,
            Real::Asinh => Op::Asinh,
            Real::Atanh => Op::Atanh,
            Real::Sinh => Op::Sinh,
            Real::Cosh => Op::Cosh,
            Real::Tan => Op::Tan,
            Real::Exp2 => Op::Exp2,
            Real::Expm1 => Op::Expm1,
            Real::Log2 => Op::Log2,
            Real::Log10 => Op::Log10,
            Real::Sinc => Op::Sinc,
            Real::Cos => Op::Cos,
            Real::Exp => Op::Exp,
            Real::Sqrt => Op::Sqrt,
            Real::Reciprocal => Op::Reciprocal,
            Real::Sigmoid => Op::Sigmoid,
            _ => {
                return Err(torch2rust_c10::torch_error!(
                    NotImplemented,
                    "{op:?} for complex on {}",
                    iter.device(0)
                ));
            }
        };
        return pointwise(iter, op, None);
    }
    let compute = Elem::real(iter.common_dtype(), &format!("{op:?}"))?;
    elementwise(iter, compute, op, &[])
}

pub(crate) fn unary_kernel(iter: &TensorIterator, op: Unary) -> Result<()> {
    use super::complex::{Op, pointwise};
    if iter.input_dtype(0).is_complex_type() {
        let op = match op {
            Unary::Abs => Op::Abs,
            Unary::Neg => Op::Neg,
            Unary::Sign => Op::Sign,
            Unary::LogicalNot => Op::LogicalNot,
        };
        return pointwise(iter, op, None);
    }
    let compute = Elem::computed(iter.input_dtype(0), &format!("{op:?}"))?;
    elementwise(iter, compute, op, &[])
}

pub(crate) fn abs_kernel(iter: &TensorIterator) -> Result<()> {
    super::elem::Dispatch::Abs.check(iter.device(0), iter.input_dtype(0))?;
    unary_kernel(iter, Unary::Abs)
}

pub(crate) fn round_decimals_kernel(iter: &TensorIterator, decimals: i64) -> Result<()> {
    let compute = Elem::real(iter.common_dtype(), "round")?;
    // A power of ten with a negative exponent would not be exact.
    let scale = Scalar::Double(10f64.powi(decimals.unsigned_abs().min(400) as i32));
    let op = if decimals >= 0 { Real::RoundToDigits } else { Real::RoundToTens };
    elementwise(iter, compute, op, &[scale])
}

operations! {
    Classify {
        Signed => negative(x),
        FloatSign => float_sign(x),
        DoubleSign => double_sign(x),
        PositiveInfinity => positive_infinity(x),
        NegativeInfinity => negative_infinity(x),
        Never => never(x),
    }
}

#[cube]
fn negative<E: Numeric>(x: E) -> E {
    E::cast_from(x < E::from_int(0))
}
#[cube]
fn float_sign<F: Float>(x: F) -> F {
    F::cast_from(i32::reinterpret(x) < 0)
}
#[cube]
fn double_sign<F: Float>(x: F) -> F {
    F::cast_from(i64::reinterpret(x) < 0i64)
}
#[cube]
fn positive_infinity<F: Float>(x: F) -> F {
    F::cast_from(x == F::new(f32::INFINITY))
}
#[cube]
fn negative_infinity<F: Float>(x: F) -> F {
    F::cast_from(x == F::new(f32::NEG_INFINITY))
}
#[cube]
fn never<E: Numeric>(_x: E) -> E {
    E::from_int(0)
}

pub(crate) fn classify(it: &TensorIterator, inf: Option<bool>) -> Result<()> {
    let elem = Elem::stored(it.dtype(1), "classify")?;
    let op = match inf {
        Some(_) if !elem.is_float() => Classify::Never,
        Some(true) => Classify::PositiveInfinity,
        Some(false) => Classify::NegativeInfinity,
        None if elem == Elem::F64 => Classify::DoubleSign,
        None if elem.is_float() => Classify::FloatSign,
        None => Classify::Signed,
    };
    elementwise(it, elem.opmath(), op, &[])
}

// CubeCL's default erf approximation loses about 1e-7 even for f64.
// Integrate the exponential series near zero, and use the continued
// fraction for the scaled complementary tail to avoid cancellation.
#[cube]
fn small_erf<F: Float>(x: F) -> F {
    let mut term = x;
    let mut sum = x;
    let mut n = 1i32;
    while n <= 22 {
        term *= (-x * x) / F::cast_from(n);
        sum += term / F::cast_from(2 * n + 1);
        n += 1;
    }
    sum * F::cast_from(core::f64::consts::FRAC_2_SQRT_PI)
}

#[cube]
fn scaled_tail<F: Float>(x: F) -> F {
    let mut r = F::from_int(0);
    let mut n = 80i32;
    while n > 0 {
        r = (F::new(0.5_f32) * F::cast_from(n)) / (x + r);
        n -= 1;
    }
    F::cast_from(0.5641895835477563_f64) / (x + r)
}

#[cube]
fn erf<F: Float>(x: F) -> F {
    if x.abs() < F::new(1.25_f32) {
        small_erf::<F>(x)
    } else {
        let result = F::from_int(1) - scaled_tail::<F>(x.abs()) * (-x * x).exp();
        select(x < F::from_int(0), -result, result)
    }
}

#[cube]
fn special_erfcx<F: Float>(x: F) -> F {
    if x.abs() < F::new(1.25_f32) {
        (F::from_int(1) - small_erf::<F>(x)) * (x * x).exp()
    } else {
        let y = scaled_tail::<F>(x.abs());
        select(x < F::from_int(0), F::from_int(2) * (x * x).exp() - y, y)
    }
}

#[cube]
fn erfc<F: Float>(x: F) -> F {
    if x.abs() < F::new(1.25_f32) {
        F::from_int(1) - small_erf::<F>(x)
    } else {
        let y = scaled_tail::<F>(x.abs()) * (-x * x).exp();
        select(x < F::from_int(0), F::from_int(2) - y, y)
    }
}

#[cube]
fn inverse_tail<F: Float>(log_p: F) -> F {
    let mut x = (-F::from_int(2) * log_p).sqrt();
    let half = F::new(0.5_f32);
    let mut n = 0i32;
    while n < 8 {
        let scaled = special_erfcx::<F>(x * F::cast_from(core::f64::consts::FRAC_1_SQRT_2));
        x += ((half * scaled).ln() - half * x * x - log_p)
            * scaled
            * F::cast_from(1.2533141373155001_f64);
        n += 1;
    }
    select(log_p == F::new(f32::NEG_INFINITY), F::new(f32::INFINITY), x)
}

#[cube]
fn erfinv<F: Float>(x: F) -> F {
    let a = x.abs();
    let magnitude = inverse_tail::<F>((F::new(0.5_f32) * (F::from_int(1) - a)).ln())
        * F::cast_from(core::f64::consts::FRAC_1_SQRT_2);
    select(
        a < F::new(0.001_f32),
        x * F::cast_from(0.886226925452758_f64),
        select(x < F::from_int(0), -magnitude, magnitude),
    )
}

#[cube]
fn special_ndtri<F: Float>(x: F) -> F {
    let half = F::new(0.5_f32);
    let p = select(x < half, x, F::from_int(1) - x);
    let y = inverse_tail::<F>(p.ln());
    select(x == half, F::from_int(0), select(x < half, -y, y))
}

#[cube]
fn special_log_ndtr<F: Float>(x: F) -> F {
    let t = x * F::cast_from(core::f64::consts::FRAC_1_SQRT_2);
    let half = F::new(0.5_f32);
    select(
        t < F::from_int(0),
        (half * special_erfcx::<F>(-t)).ln() - t * t,
        (-half * erfc::<F>(t)).log1p(),
    )
}

#[cube]
fn special_entr<F: Float>(x: F) -> F {
    let z = F::from_int(0);
    select(x == z, z, select(x < z, F::new(f32::NEG_INFINITY), -x * x.ln()))
}

pub(crate) fn special(it: &TensorIterator, op: Real) -> Result<()> {
    let mps = it.device(0).is_mps();
    let dtype = it.dtype(0);
    if (dtype.is_reduced_floating_type() && matches!(op, Real::Ndtri | Real::LogNdtr))
        || (!mps
            && dtype.is_reduced_floating_type()
            && matches!(op, Real::Ndtri | Real::LogNdtr | Real::Erfcx))
    {
        return Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "{op:?} for {dtype} on {}",
            it.device(0)
        ));
    }
    if mps && dtype.is_complex_type() {
        return Err(torch2rust_c10::torch_error!(
            Runtime,
            "{op:?} is not supported for {dtype} on mps"
        ));
    }
    real_kernel(it, op)
}

#[cube]
fn logit<F: Float>(x: F, eps: F) -> F {
    let one = F::from_int(1);
    let hi = one - eps;
    let v = select(eps < F::from_int(0), x, select(x < eps, eps, select(x > hi, hi, x)));
    (v / (one - v)).ln()
}
#[cube]
fn nan_to_num<F: Float>(x: F, nan: F, pos: F, neg: F) -> F {
    select(
        crate::native::elem::is_nan::<F>(x),
        nan,
        select(x == F::new(f32::INFINITY), pos, select(x == F::new(f32::NEG_INFINITY), neg, x)),
    )
}
pub(crate) fn logit_kernel(it: &mut TensorIterator, eps: Option<f64>) -> Result<()> {
    let elem = Elem::real(it.common_dtype(), "logit")?;
    let op = if it.device(0).is_mps() && eps.is_some() { Real::MetalLogit } else { Real::Logit };
    elementwise(it, elem, op, &[eps.unwrap_or(-1.).into()])
}
pub(crate) fn nan_to_num_kernel(it: &mut TensorIterator, values: [f64; 3]) -> Result<()> {
    let elem = Elem::real(it.dtype(1), "nan_to_num")?;
    elementwise(it, elem, Real::NanToNum, &values.map(Scalar::Double))
}

#[cube]
fn metal_logit<F: Float>(x: F, eps: F) -> F {
    logit::<F>(select(crate::native::elem::is_nan::<F>(x), eps, x), eps)
}
