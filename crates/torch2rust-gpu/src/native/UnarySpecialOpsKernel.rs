// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/UnarySpecialOpsKernel.cu
//   replaced aten/src/ATen/native/cuda/airy_ai.cu
//   replaced aten/src/ATen/native/cuda/bessel_j0.cu
//   replaced aten/src/ATen/native/cuda/bessel_j1.cu
//   replaced aten/src/ATen/native/cuda/bessel_y0.cu
//   replaced aten/src/ATen/native/cuda/bessel_y1.cu
//   replaced aten/src/ATen/native/cuda/modified_bessel_i0.cu
//   replaced aten/src/ATen/native/cuda/modified_bessel_i1.cu
//   replaced aten/src/ATen/native/cuda/modified_bessel_k0.cu
//   replaced aten/src/ATen/native/cuda/modified_bessel_k1.cu
//   replaced aten/src/ATen/native/cuda/scaled_modified_bessel_k0.cu
//   replaced aten/src/ATen/native/cuda/scaled_modified_bessel_k1.cu
//   replaced aten/src/ATen/native/cuda/spherical_bessel_j0.cu

//! Cephes approximations use the same tables on the CPU and both GPU targets.

use super::elem::Elem;
use super::loops::{elementwise, operations};
use cubecl::prelude::*;
use torch2rust_aten::{TensorIterator, native::math::*};
use torch2rust_c10::{Result, torch_error};

// CubeCL unrolls indexed coefficient loads at compile time.
#[allow(clippy::needless_range_loop)]
#[cube]
pub(super) fn horner<F: Float>(x: F, #[comptime] c: &'static [f64]) -> F {
    let mut y = F::from_int(0);
    #[unroll]
    for i in 0..comptime!(c.len()) {
        y = y * x + F::cast_from(comptime!(c[i]));
    }
    y
}

#[allow(clippy::needless_range_loop)]
#[cube]
fn chebyshev<F: Float>(x: F, #[comptime] c: &'static [f64]) -> F {
    let mut a = F::from_int(0);
    let mut b = a;
    let mut prev = a;
    #[unroll]
    for i in 0..comptime!(c.len()) {
        prev = b;
        b = a;
        a = x * b - prev + F::cast_from(comptime!(c[i]));
    }
    (a - prev) * F::new(0.5_f32)
}

#[cube]
fn jy<F: Float>(input: F, #[comptime] first: bool, #[comptime] y: bool) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let x = input.abs();
    let t = x * x;
    let j = if comptime!(first) {
        x * (t - F::cast_from(14.681970642123893_f64))
            * (t - F::cast_from(49.2184563216946_f64))
            * horner::<F>(t, J1_RP)
            / horner::<F>(t, J1_RQ)
    } else {
        (t - F::cast_from(5.783185962946784_f64))
            * (t - F::cast_from(30.471262343662087_f64))
            * horner::<F>(t, J0_RP)
            / horner::<F>(t, J0_RQ)
    };
    let small = if comptime!(y) {
        let k = F::cast_from(core::f64::consts::FRAC_2_PI);
        if comptime!(first) {
            x * horner::<F>(t, Y1_YP) / horner::<F>(t, Y1_YQ) + k * (j * x.ln() - one / x)
        } else {
            horner::<F>(t, Y0_YP) / horner::<F>(t, Y0_YQ) + k * x.ln() * j
        }
    } else {
        j
    };
    let z = F::from_int(25) / t;
    let p = if comptime!(first) {
        horner::<F>(z, J1_PP) / horner::<F>(z, J1_PQ)
    } else {
        horner::<F>(z, J0_PP) / horner::<F>(z, J0_PQ)
    };
    let ratio = if comptime!(first) {
        horner::<F>(z, J1_QP) / horner::<F>(z, J1_QQ)
    } else {
        horner::<F>(z, J0_QP) / horner::<F>(z, J0_QQ)
    };
    let q = F::from_int(5) * ratio / x;
    let k = if comptime!(first) { F::from_int(3) } else { one };
    let angle = x - k * F::cast_from(core::f64::consts::FRAC_PI_4);
    let large = if comptime!(y) {
        p * angle.sin() + q * angle.cos()
    } else {
        p * angle.cos() - q * angle.sin()
    };
    let v = select(
        x <= F::from_int(5),
        small,
        large * (F::cast_from(core::f64::consts::FRAC_2_PI) / x).sqrt(),
    );
    if comptime!(y) {
        select(input < zero, F::new(f32::NAN), select(x == zero, F::new(f32::NEG_INFINITY), v))
    } else if comptime!(first) {
        select(input < zero, -v, v)
    } else {
        v
    }
}

#[cube]
fn k_value<F: Float>(x: F, #[comptime] first: bool, #[comptime] scaled: bool) -> F {
    let zero = F::from_int(0);
    let two = F::from_int(2);
    let t = x * x - two;
    let z = F::from_int(8) / x - two;
    let l = (x / two).ln() * crate::native::gamma::bessel_i::<F>(x, first, false);
    let small = if comptime!(first) {
        chebyshev::<F>(t, K1_A) / x + l
    } else {
        chebyshev::<F>(t, K0_A) - l
    };
    let b = if comptime!(first) { chebyshev::<F>(z, K1_B) } else { chebyshev::<F>(z, K0_B) };
    let large = b / x.sqrt();
    let v = if comptime!(scaled) {
        select(x <= two, small * x.exp(), large)
    } else {
        select(x <= two, small, large * (-x).exp())
    };
    select(x < zero, F::new(f32::NAN), select(x == zero, F::new(f32::INFINITY), v))
}

#[cube]
fn airy<F: Float>(x: F) -> F {
    let one = F::from_int(1);
    let half = F::new(0.5_f32);
    let t = F::from_int(2) * x.abs() * x.abs().sqrt() / F::from_int(3);
    let z = one / t;
    let w = z * z;
    let scale = one / (F::cast_from(core::f64::consts::PI) * x.abs().sqrt()).sqrt();
    let a = t + F::cast_from(core::f64::consts::FRAC_PI_4);
    let low = scale
        * (a.sin() * (one + w * horner::<F>(w, AI_AFN) / horner::<F>(w, AI_AFD))
            - a.cos() * z * horner::<F>(w, AI_AGN) / horner::<F>(w, AI_AGD));
    let high = scale * half * horner::<F>(z, AI_AN) / horner::<F>(z, AI_AD) * (-t).exp();
    let mut u = F::cast_from(0.3550280538878172_f64);
    let mut v = F::cast_from(-0.2588194037928068_f64) * x;
    let mut sum = u + v;
    for k in 1..20 {
        let n = F::cast_from(k) * F::from_int(3);
        u *= x * x * x / (n * (n - one));
        v *= x * x * x / (n * (n + one));
        sum += u + v;
    }
    let boundary = F::new(2.09_f32);
    select(
        x.abs() == F::new(f32::INFINITY),
        F::new(f32::NAN),
        select(x < -boundary, low, select(x < boundary, sum, high)),
    )
}
#[cube]
fn spherical<F: Float>(x: F) -> F {
    select(x == F::from_int(0), F::from_int(1), x.sin() / x)
}

pub(crate) fn run(it: &TensorIterator, op: Op) -> Result<()> {
    if it.device(0).is_cuda() && it.dtype(0).is_reduced_floating_type() {
        return Err(torch_error!(NotImplemented, "{op:?} for {} on {}", it.dtype(0), it.device(0)));
    }
    elementwise(it, Elem::real(it.dtype(0), "bessel")?, op, &[])
}

operations! {
    Op {
        AiryAi => airy_ai(x),
        BesselJ0 => bessel_j0(x),
        BesselJ1 => bessel_j1(x),
        BesselY0 => bessel_y0(x),
        BesselY1 => bessel_y1(x),
        ModifiedBesselI0 => modified_bessel_i0(x),
        ModifiedBesselI1 => modified_bessel_i1(x),
        ModifiedBesselK0 => modified_bessel_k0(x),
        ModifiedBesselK1 => modified_bessel_k1(x),
        ScaledModifiedBesselK0 => scaled_modified_bessel_k0(x),
        ScaledModifiedBesselK1 => scaled_modified_bessel_k1(x),
        SphericalBesselJ0 => spherical_bessel_j0(x),
    }
}
#[cube]
fn airy_ai<F: Float>(x: F) -> F {
    airy::<F>(x)
}
#[cube]
fn bessel_j0<F: Float>(x: F) -> F {
    jy::<F>(x, false, false)
}
#[cube]
fn bessel_j1<F: Float>(x: F) -> F {
    jy::<F>(x, true, false)
}
#[cube]
fn bessel_y0<F: Float>(x: F) -> F {
    jy::<F>(x, false, true)
}
#[cube]
fn bessel_y1<F: Float>(x: F) -> F {
    jy::<F>(x, true, true)
}
#[cube]
fn modified_bessel_i0<F: Float>(x: F) -> F {
    crate::native::gamma::bessel_i::<F>(x, false, false)
}
#[cube]
fn modified_bessel_i1<F: Float>(x: F) -> F {
    crate::native::gamma::bessel_i::<F>(x, true, false)
}
#[cube]
fn modified_bessel_k0<F: Float>(x: F) -> F {
    k_value::<F>(x, false, false)
}
#[cube]
fn modified_bessel_k1<F: Float>(x: F) -> F {
    k_value::<F>(x, true, false)
}
#[cube]
fn scaled_modified_bessel_k0<F: Float>(x: F) -> F {
    k_value::<F>(x, false, true)
}
#[cube]
fn scaled_modified_bessel_k1<F: Float>(x: F) -> F {
    k_value::<F>(x, true, true)
}
#[cube]
fn spherical_bessel_j0<F: Float>(x: F) -> F {
    spherical::<F>(x)
}
