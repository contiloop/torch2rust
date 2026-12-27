// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/UnaryGammaKernels.cu
//   replaced aten/src/ATen/native/cuda/IGammaKernel.cu
//   replaced aten/src/ATen/native/cuda/ZetaKernel.cu

use super::elem::{Elem, is_nan};
use super::loops::{elementwise, operations};
use cubecl::prelude::*;
use torch2rust_aten::TensorIterator;
use torch2rust_c10::{Result, Scalar, torch_error};

operations! {
    Op{
        Lgamma=>lgamma(x),
        Digamma=>digamma(x),
        Polygamma=>polygamma(x,n),
        Zeta=>zeta(s,q),
        Igamma=>igamma(a,x),
        Igammac=>igammac(a,x),
        I0=>i0(x),
        I0e=>i0e(x),
        I1=>i1(x),
        I1e=>i1e(x),
    }
}

pub(crate) fn unary(it: &TensorIterator, op: Op, n: i64) -> Result<()> {
    let elem = Elem::real(it.dtype(1), "gamma")?;
    if op == Op::Polygamma {
        elementwise(it, elem, op, &[Scalar::Long(n)])
    } else {
        elementwise(it, elem, op, &[])
    }
}
pub(crate) fn binary(it: &TensorIterator, op: Op) -> Result<()> {
    let dtype = it.common_dtype();
    if it.device(0).is_mps() && !dtype.is_floating_type() {
        return Err(torch_error!(Runtime, "{op:?} does not support {dtype} on mps"));
    }
    // IGammaKernel.cu and ZetaKernel.cu dispatch on the promoted type.
    if it.device(0).is_cuda() && dtype.is_reduced_floating_type() {
        let name = match op {
            Op::Igamma => "igamma_cuda",
            Op::Igammac => "igammac_cuda",
            Op::Zeta => "zeta_cuda",
            _ => unreachable!("binary gamma operation"),
        };
        return Err(torch_error!(NotImplemented, "\"{name}\" not implemented for '{dtype}'"));
    }
    elementwise(it, Elem::real(dtype, "gamma")?, op, &[])
}

#[cube]
fn lgamma<F: Float>(x: F) -> F {
    let one = F::from_int(1);
    let half = F::new(0.5_f32);
    let pi = F::cast_from(core::f64::consts::PI);
    let reflect = x < half;
    let mut v = select(reflect, one - x, x);
    let mut shift = F::from_int(0);
    while v < F::from_int(8) {
        shift -= v.ln();
        v += one;
    }
    let t = one / (v * v);
    let correction = (one / F::from_int(12)
        + t * (-one / F::from_int(360) + t * (one / F::from_int(1260) - t / F::from_int(1680))))
        / v;
    let y = shift + (v - half) * v.ln() - v + F::cast_from(0.9189385332046727_f64) + correction;
    let sin = (pi * (x - x.trunc())).sin();
    let inf = F::new(f32::INFINITY);
    select(x.abs() == inf, inf, select(reflect, pi.ln() - sin.abs().ln() - y, y))
}

#[cube]
fn digamma<F: Float>(x: F) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let pi = F::cast_from(core::f64::consts::PI);
    let mut v = select(x < zero, one - x, x);
    let mut shift = zero;
    while v < F::from_int(10) {
        shift -= one / v;
        v += one;
    }
    let t = one / (v * v);
    let y = shift + v.ln()
        - F::new(0.5_f32) / v
        - t * (one / F::from_int(12)
            - t * (one / F::from_int(120) - t * (one / F::from_int(252) - t / F::from_int(240))));
    let frac = x - x.trunc();
    let reflected = select(frac == zero, F::new(f32::NAN), y - pi / (pi * frac).tan());
    select(x < zero, reflected, y)
}

#[cube]
fn positive_zeta<F: Float>(s: F, q: F) -> F {
    let one = F::from_int(1);
    let mut sum = F::from_int(0);
    let mut a = q;
    let mut i = 0i32;
    while i < 16 {
        sum += a.powf(-s);
        a += one;
        i += 1;
    }
    let y = a.powf(-s);
    let inv = one / a;
    let t = inv * inv;
    let two = F::from_int(2);
    let tail = one / F::from_int(12)
        - (s + one)
            * (s + two)
            * t
            * (one / F::from_int(720)
                - (s + F::from_int(3)) * (s + F::from_int(4)) * t / F::from_int(30240));
    sum + y * (a / (s - one) + F::new(0.5_f32) + s * inv * tail)
}

#[cube]
fn zeta<F: Float>(s: F, q: F) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let inf = F::new(f32::INFINITY);
    let nan = F::new(f32::NAN);
    let mut y = positive_zeta::<F>(s, q.abs());
    if q < zero {
        let f = q.trunc() - q;
        let sign = select(s % F::from_int(2) == zero, one, -one);
        y = sign * (positive_zeta::<F>(s, f) - positive_zeta::<F>(s, one - q))
            + positive_zeta::<F>(s, one - f);
    }
    select(
        s == one,
        inf,
        select(
            s < one || (q < zero && s != s.trunc()),
            nan,
            select(q <= zero && q == q.trunc(), inf, y),
        ),
    )
}

#[cube]
fn polygamma<F: Float>(x: F, n: F) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let sign = select(n % F::from_int(2) == zero, -one, one);
    let p = n + one;
    let value = sign * lgamma::<F>(p).exp() * zeta::<F>(p, x);
    select(n == zero, digamma::<F>(x), value)
}

#[cube]
fn incomplete<F: Float>(a: F, x: F, #[comptime] upper: bool) -> F {
    let z = F::from_int(0);
    let one = F::from_int(1);
    let inf = F::new(f32::INFINITY);
    let nan = F::new(f32::NAN);
    let factor = (a * x.ln() - x - lgamma::<F>(a)).exp();
    let large = x >= a + one;
    let tail = if large {
        let mut b = x + one - a;
        let mut c = F::new(1e30_f32);
        let mut d = one / b;
        let mut h = d;
        let mut i = 1i32;
        while i <= 128 {
            let k = F::cast_from(i);
            let u = k * (a - k);
            b += F::from_int(2);
            d = one / (u * d + b);
            c = b + u / c;
            let delta = c * d;
            h *= delta;
            if (delta - one).abs() < F::new(1e-8_f32) {
                break;
            }
            i += 1;
        }
        h * factor
    } else {
        let mut term = one / a;
        let mut sum = term;
        let mut i = 1i32;
        while i <= 512 {
            term *= x / (a + F::cast_from(i));
            sum += term;
            if term <= sum * F::new(1e-10_f32) {
                break;
            }
            i += 1;
        }
        sum * factor
    };
    let value = if comptime!(upper) {
        select(large, tail, one - tail)
    } else {
        select(large, one - tail, tail)
    };
    let low = if comptime!(upper) { one } else { z };
    let invalid =
        x < z || a < z || is_nan::<F>(x) || is_nan::<F>(a) || (a == x && (a == z || a == inf));
    select(
        invalid,
        nan,
        select(a == z || x == inf, one - low, select(x == z || a == inf, low, value)),
    )
}
#[cube]
fn igamma<F: Float>(a: F, x: F) -> F {
    incomplete::<F>(a, x, false)
}
#[cube]
fn igammac<F: Float>(a: F, x: F) -> F {
    incomplete::<F>(a, x, true)
}

#[cube]
pub(super) fn bessel_i<F: Float>(x: F, #[comptime] first: bool, #[comptime] scaled: bool) -> F {
    let a = x.abs();
    let z = F::from_int(0);
    let one = F::from_int(1);
    let two = F::from_int(2);
    let order = if comptime!(first) { one } else { z };
    let value = if a > F::from_int(30) {
        let mut term = one;
        let mut sum = one;
        let mut k = 1i32;
        while k <= 16 {
            let j = F::cast_from(k);
            let r = two * j - one;
            term *= (r * r - F::from_int(4) * order) / (F::from_int(8) * a * j);
            sum += term;
            k += 1;
        }
        let v = sum / (F::cast_from(core::f64::consts::TAU) * a).sqrt();
        if comptime!(scaled) { v } else { v * a.exp() }
    } else {
        let mut term = if comptime!(first) { a / two } else { one };
        let mut sum = term;
        let mut k = 1i32;
        while k <= 64 {
            let j = F::cast_from(k);
            term *= a * a / (F::from_int(4) * j * (j + order));
            sum += term;
            k += 1;
        }
        if comptime!(scaled) { sum * (-a).exp() } else { sum }
    };
    if comptime!(first) { select(x < z, -value, value) } else { value }
}
#[cube]
fn i0<F: Float>(x: F) -> F {
    bessel_i::<F>(x, false, false)
}
#[cube]
fn i0e<F: Float>(x: F) -> F {
    bessel_i::<F>(x, false, true)
}
#[cube]
fn i1<F: Float>(x: F) -> F {
    bessel_i::<F>(x, true, false)
}
#[cube]
fn i1e<F: Float>(x: F) -> F {
    bessel_i::<F>(x, true, true)
}
