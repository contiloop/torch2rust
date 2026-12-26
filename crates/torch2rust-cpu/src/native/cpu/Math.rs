// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Math.h (missing: functions outside pointwise)

use std::f64::consts::{PI, TAU};

/// Shift positive arguments to the region where the Stirling expansion
/// converges to working precision before its terms begin growing.
pub fn lgamma(x: f64) -> f64 {
    if x.is_infinite() || (x <= 0. && x.fract() == 0.) {
        return f64::INFINITY;
    }
    if x < 0.5 {
        return PI.ln() - (PI * x.fract()).sin().abs().ln() - lgamma(1. - x);
    }
    let mut v = x;
    let mut shift = 0.;
    while v < 12. {
        shift -= v.ln();
        v += 1.;
    }
    let t = 1. / (v * v);
    let correction = (1. / 12.
        + t * (-1. / 360.
            + t * (1. / 1260. + t * (-1. / 1680. + t * (1. / 1188. - 691. * t / 360360.)))))
        / v;
    shift + (v - 0.5) * v.ln() - v + 0.5 * TAU.ln() + correction
}

pub fn digamma(x: f64) -> f64 {
    if x == 0. {
        return -1. / x;
    }
    if x < 0. {
        if x.fract() == 0. {
            return f64::NAN;
        }
        return digamma(1. - x) - PI / (PI * x.fract()).tan();
    }
    let mut v = x;
    let mut shift = 0.;
    while v < 12. {
        shift -= 1. / v;
        v += 1.;
    }
    let t = 1. / (v * v);
    shift + v.ln()
        - 0.5 / v
        - t * (1. / 12. - t * (1. / 120. - t * (1. / 252. - t * (1. / 240. - t / 132.))))
}

/// Euler-Maclaurin tail of the Hurwitz zeta sum.
pub fn zeta(s: f64, q: f64) -> f64 {
    if s == 1. {
        return f64::INFINITY;
    }
    if s < 1. || (q < 0. && s.fract() != 0.) {
        return f64::NAN;
    }
    if q <= 0. && q.fract() == 0. {
        return f64::INFINITY;
    }
    if q == f64::INFINITY {
        return 0.;
    }
    let mut a = q;
    let mut y = 0.;
    if a < -64. {
        // Reflect the finite negative part of the sum to avoid iterating up to |q|.
        let f = -a.fract();
        let sign = if s % 2. == 0. { 1. } else { -1. };
        return sign * (zeta(s, f) - zeta(s, 1. - a)) + zeta(s, 1. - f);
    }
    for _ in 0..100 {
        y += a.powf(-s);
        a += 1.;
        if a >= 16. && a - q >= 12. {
            break;
        }
    }
    let mut term = a.powf(-s);
    y += term * (a / (s - 1.) + 0.5);
    let mut k = s;
    for c in
        [1. / 12., -1. / 720., 1. / 30240., -1. / 1209600., 1. / 47900160., -691. / 1307674368000.]
    {
        term *= k / a;
        y += term * c;
        term *= (k + 1.) / a;
        k += 2.;
    }
    y
}

pub fn polygamma(n: i64, x: f64) -> f64 {
    if n == 0 {
        return digamma(x);
    }
    if n == 1 && x < 0.5 {
        let sin = (PI * x).sin();
        return (PI / sin).powi(2) - polygamma(1, 1. - x);
    }
    let p = n as f64 + 1.;
    let sign = if n % 2 == 1 { 1. } else { -1. };
    sign * lgamma(p).exp() * zeta(p, x)
}

/// Series for the lower tail, continued fraction for the upper tail.
pub fn igamma(a: f64, x: f64, upper: bool) -> f64 {
    if x < 0. || a < 0. || a.is_nan() || x.is_nan() || (a == x && (x == 0. || x.is_infinite())) {
        return f64::NAN;
    }
    if a == 0. || x.is_infinite() {
        return f64::from(!upper);
    }
    if x == 0. || a.is_infinite() {
        return f64::from(upper);
    }
    let factor = (a * x.ln() - x - lgamma(a)).exp();
    let large = x >= a + 1.;
    let tail = if !large {
        let mut term = 1. / a;
        let mut sum = term;
        for k in 1..=10000 {
            term *= x / (a + f64::from(k));
            sum += term;
            if term <= sum * f64::EPSILON {
                break;
            }
        }
        sum * factor
    } else {
        let mut b = x + 1. - a;
        let mut c = 1e300;
        let mut d = b.recip();
        let mut h = d;
        for i in 1..=10000 {
            let k = f64::from(i);
            let u = k * (a - k);
            b += 2.;
            d = (u * d + b).recip();
            c = b + u / c;
            let delta = c * d;
            h *= delta;
            if (delta - 1.).abs() < 2. * f64::EPSILON {
                break;
            }
        }
        h * factor
    };
    if upper == large { tail } else { 1. - tail }
}

/// Modified Bessel functions of orders zero and one. Above 30 use
/// the asymptotic expansion of the scaled function before restoring exp(x).
pub fn bessel_i(x: f64, first: bool, scaled: bool) -> f64 {
    let a = x.abs();
    let mut y = if a > 30. {
        let mu = if first { 4. } else { 0. };
        let mut term = 1.;
        let mut sum = term;
        for k in 1..=16 {
            let j = f64::from(k);
            term *= ((2. * j - 1.).powi(2) - mu) / (8. * a * j);
            sum += term;
        }
        let value = sum / (TAU * a).sqrt();
        if scaled { value } else { value * a.exp() }
    } else {
        let mut term = if first { a * 0.5 } else { 1. };
        let mut sum = term;
        for k in 1..=100 {
            let j = f64::from(k);
            term *= a * a / (4. * j * (j + f64::from(first)));
            sum += term;
            if term <= sum * f64::EPSILON {
                break;
            }
        }
        if scaled { sum * (-a).exp() } else { sum }
    };
    if first {
        y = y.copysign(x);
    }
    y
}

fn converted<T: Into<f64>>(x: T) -> f64 {
    x.into()
}

use super::loops::{binary_kernel, grain, unary_kernel};
use torch2rust_aten::{TensorIterator, at_dispatch_floating_types};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{Result, bf16, f16};

#[derive(Clone, Copy)]
pub enum Op {
    Digamma,
    Lgamma,
    Polygamma,
    I0,
    I0e,
    I1,
    I1e,
    Igamma,
    Igammac,
    Zeta,
}
pub fn unary(it: &mut TensorIterator, op: Op, order: i64) -> Result<()> {
    // Unlike i0 and i1e the CPU i0e recurrence rounds after every
    // operation in the input dtype. Its derivative sees the rounded result.
    if matches!(op, Op::I0e) && it.dtype(0).is_reduced_floating_type() {
        return torch2rust_aten::at_dispatch!(it.dtype(0),"i0e_cpu",[Half:f16,BFloat16:bf16],T=>{
            unary_kernel(it,grain::FUNCTION,|x:T|{
                let x=T::from_f32(x.to_f32().abs());
                let two=T::from_f32(2.);
                let small=x<=T::from_f32(8.);
                let (z,coeffs)=if small{(x/two-two,I0E_A)}else{(T::from_f32(32.)/x-two,I0E_B)};
                let (mut a,mut b,mut c)=(T::ZERO,T::ZERO,T::ZERO);
                for &v in coeffs {(a,b,c)=(z*a-b+T::from_f64(v),a,b);}
                let value=(a-c)/two;
                if small{value}else{value/T::from_f32(x.to_f32().sqrt())}
            })
        });
    }
    at_dispatch_floating_types!(it.dtype(0),"special_cpu",[Half:f16,BFloat16:bf16],T=>{
        unary_kernel(it,grain::FUNCTION,|x:T|{
            let v=converted(x);
            let y=match op{
                Op::Digamma=>digamma(v),Op::Lgamma=>lgamma(v),Op::Polygamma=>polygamma(order,v),
                Op::I0|Op::I1|Op::I0e|Op::I1e=>bessel_i(v,matches!(op,Op::I1|Op::I1e),matches!(op,Op::I0e|Op::I1e)),
                _=>unreachable!(),
            };
            T::from_scalar(y.into())
        })
    })
}
pub fn binary(it: &mut TensorIterator, op: Op) -> Result<()> {
    if matches!(op, Op::Zeta) {
        return at_dispatch_floating_types!(it.common_dtype(),"zeta_cpu",T=>{
            binary_kernel(it,grain::FUNCTION,|a:T,b:T|T::from_scalar(zeta(converted(a),converted(b)).into()))
        });
    }
    at_dispatch_floating_types!(it.common_dtype(),"igamma_cpu",[Half:f16,BFloat16:bf16],T=>{
        binary_kernel(it,grain::FUNCTION,|a:T,b:T|T::from_scalar(igamma(converted(a),converted(b),matches!(op,Op::Igammac)).into()))
    })
}

use torch2rust_aten::native::math::*;

fn horner(x: f64, coef: &[f64]) -> f64 {
    coef.iter().fold(0., |v, c| v * x + c)
}
fn chebyshev(x: f64, coef: &[f64]) -> f64 {
    let (mut a, mut b, mut c) = (0., 0., 0.);
    for v in coef {
        (a, b, c) = (v + x * a - b, a, b);
    }
    (a - c) * 0.5
}

pub fn airy(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x > 103.892 {
        return 0.;
    }
    let t = 2. * x.abs() * x.abs().sqrt() / 3.;
    let z = 1. / t;
    let scale = 1. / (PI * x.abs().sqrt()).sqrt();
    if x < -2.09 {
        let w = z * z;
        let (s, c) = (t + PI / 4.).sin_cos();
        return scale
            * (s * (1. + w * horner(w, AI_AFN) / horner(w, AI_AFD))
                - c * z * horner(w, AI_AGN) / horner(w, AI_AGD));
    }
    if x >= 2.09 {
        return scale * 0.5 * horner(z, AI_AN) / horner(z, AI_AD) * (-t).exp();
    }
    let mut u = 0.355_028_053_887_817_2;
    let mut v = -0.258_819_403_792_806_8 * x;
    let mut sum = u + v;
    for k in 1..20 {
        let n = f64::from(3 * k);
        u *= x * x * x / (n * (n - 1.));
        v *= x * x * x / (n * (n + 1.));
        sum += u + v;
    }
    sum
}

pub fn bessel_jy(x: f64, first: bool, y: bool) -> f64 {
    if x < 0. {
        if y {
            return f64::NAN;
        }
        return if first { -bessel_jy(-x, true, false) } else { bessel_jy(-x, false, false) };
    }
    if x <= 5. {
        let t = x * x;
        let j = if first {
            x * (t - 14.681_970_642_123_893) * (t - 49.218_456_321_694_6) * horner(t, J1_RP)
                / horner(t, J1_RQ)
        } else {
            (t - 5.783_185_962_946_784) * (t - 30.471_262_343_662_087) * horner(t, J0_RP)
                / horner(t, J0_RQ)
        };
        if !y {
            return j;
        }
        if x == 0. {
            return f64::NEG_INFINITY;
        }
        return if first {
            x * horner(t, Y1_YP) / horner(t, Y1_YQ) + 2. / PI * (j * x.ln() - 1. / x)
        } else {
            horner(t, Y0_YP) / horner(t, Y0_YQ) + 2. / PI * x.ln() * j
        };
    }
    let (pp, pq, qp, qq) =
        if first { (J1_PP, J1_PQ, J1_QP, J1_QQ) } else { (J0_PP, J0_PQ, J0_QP, J0_QQ) };
    let t = 25. / (x * x);
    let p = horner(t, pp) / horner(t, pq);
    let q = 5. / x * horner(t, qp) / horner(t, qq);
    let (s, c) = (x - if first { 3. * PI / 4. } else { PI / 4. }).sin_cos();
    (if y { p * s + q * c } else { p * c - q * s }) * (2. / PI / x).sqrt()
}
pub fn bessel_k(x: f64, first: bool, scaled: bool) -> f64 {
    if x < 0. {
        return f64::NAN;
    }
    if x == 0. {
        return f64::INFINITY;
    }
    if x <= 2. {
        let log = (x * 0.5).ln() * bessel_i(x, first, false);
        let value = if first {
            chebyshev(x * x - 2., K1_A) / x + log
        } else {
            chebyshev(x * x - 2., K0_A) - log
        };
        if scaled { value * x.exp() } else { value }
    } else {
        let result = chebyshev(8. / x - 2., if first { K1_B } else { K0_B }) / x.sqrt();
        if scaled { result } else { result * (-x).exp() }
    }
}

pub fn bessel(it: &mut TensorIterator, f: fn(f64) -> f64) -> Result<()> {
    at_dispatch_floating_types!(it.dtype(0),"bessel_cpu",T=>{
        unary_kernel(it,grain::FUNCTION,|x:T|T::from_scalar(f(converted(x)).into()))
    })
}
