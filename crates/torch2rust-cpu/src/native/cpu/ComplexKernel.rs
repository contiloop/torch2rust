// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/ComplexKernel.cpp (missing: vectorized polar)

use super::loops::{binary_kernel, grain, unary_kernel};
use torch2rust_aten::{TensorIterator, at_dispatch, at_dispatch_complex_types};
use torch2rust_c10::{Complex, Result, ScalarType, convert, f16};

pub type Z = Complex<f64>;
pub const ONE: Z = Z::new(1., 0.);

pub fn exp(x: Z) -> Z {
    if x.re == f64::NEG_INFINITY && !x.im.is_finite() {
        return Z::default();
    }
    if x.re == f64::INFINITY && !x.im.is_finite() {
        return Z::new(f64::INFINITY, f64::NAN);
    }
    let r = x.re.exp();
    if x.im == 0. {
        return Z::new(r, x.im);
    }
    let (s, c) = x.im.sin_cos();
    Z::new(r * c, r * s)
}

pub fn sqrt(x: Z) -> Z {
    if x.im.is_infinite() {
        return Z::new(f64::INFINITY, x.im);
    }
    if x.re.is_nan() {
        return Z::new(f64::NAN, f64::NAN);
    }
    if x.im == 0. {
        return if x.re < 0. {
            Z::new(0., (-x.re).sqrt().copysign(x.im))
        } else {
            Z::new(x.re.abs().sqrt(), x.im)
        };
    }
    let r = x.re.hypot(x.im);
    let t = (0.5 * r + 0.5 * x.re.abs()).sqrt();
    if x.re >= 0. {
        Z::new(t, x.im / (2. * t))
    } else {
        Z::new(x.im.abs() / (2. * t), t.copysign(x.im))
    }
}

pub fn pow(x: Z, y: Z) -> Z {
    if y == Z::default() {
        return ONE;
    }
    if y == ONE {
        return x;
    }
    if y == Z::new(2., 0.) {
        return x * x;
    }
    if x == Z::default() && y.re > 0. {
        return Z::default();
    }
    exp(y * x.ln())
}

pub fn unary(iter: &TensorIterator, name: &str, f: impl Fn(Z) -> Z + Sync) -> Result<()> {
    at_dispatch_complex_types!(iter.dtype(1),name,T =>
        unary_kernel(iter, grain::FUNCTION, |x:T| convert::<T,_>(f(convert(x)))))
}

pub fn binary(iter: &TensorIterator, name: &str, f: impl Fn(Z, Z) -> Z + Sync) -> Result<()> {
    at_dispatch_complex_types!(iter.common_dtype(),name,T =>
        binary_kernel(iter, grain::FUNCTION, |x:T,y:T| convert::<T,_>(f(convert(x),convert(y)))))
}

pub fn function(iter: &TensorIterator, op: &str) -> Result<()> {
    unary(iter, op, |x| {
        let (a, b) = (x.re, x.im);
        match op {
            "Exp" => exp(x),
            "Log" => x.ln(),
            "Log1p" => Z::new(
                if a.abs() < 0.5 && b.abs() < 0.5 {
                    ((2. + a) * a + b * b).ln_1p() * 0.5
                } else {
                    (1. + a).hypot(b).ln()
                },
                b.atan2(1. + a),
            ),
            // On the axes the vanishing factor stays zero even for an infinite
            // hyperbolic function. Multiplying the two would manufacture a NaN.
            "Sin" if b == 0. => Z::new(a.sin(), b),
            "Sin" if a == 0. => Z::new(a, b.sinh()),
            "Sin" if b.is_infinite() && !a.is_finite() => Z::new(f64::NAN, b),
            "Sin" => Z::new(a.sin() * b.cosh(), a.cos() * b.sinh()),
            "Cos" if b == 0. => Z::new(a.cos(), -b),
            "Cos" if a == 0. => Z::new(b.cosh(), -a),
            "Cos" if b.is_infinite() && !a.is_finite() => Z::new(f64::INFINITY, f64::NAN),
            "Cos" => Z::new(a.cos() * b.cosh(), -a.sin() * b.sinh()),
            "Tanh" if b == 0. || a.is_infinite() => Z::new(a.tanh(), 0.0f64.copysign(b)),
            "Tanh" => {
                let t = (-2. * a.abs()).exp();
                let denom = 1. + t * t + 2. * t * (2. * b).cos();
                Z::new((1. - t * t).copysign(a) / denom, 2. * t * (2. * b).sin() / denom)
            }
            "Sigmoid" => ONE / (ONE + exp(-x)),
            "Sqrt" => sqrt(x),
            "Rsqrt" => ONE / sqrt(x),
            "Reciprocal" => ONE / x,
            _ => unreachable!(),
        }
    })
}

pub fn magnitude(iter: &TensorIterator, angle: bool) -> Result<()> {
    if !angle
        && super::vec::complex::rows(&*iter.lock()?, iter.dtype(1), super::vec::complex::Op::Abs)
    {
        return Ok(());
    }
    let calc = |z: Z| if angle { z.im.atan2(z.re) } else { z.re.hypot(z.im) };
    macro_rules! run {
        ($real:ty) => {
            unary_kernel(iter, grain::FUNCTION, |z: Complex<$real>| {
                convert::<$real, _>(calc(convert(z)))
            })
        };
    }
    match iter.dtype(1) {
        ScalarType::ComplexHalf if !angle => run!(f16),
        ScalarType::ComplexFloat => run!(f32),
        ScalarType::ComplexDouble => run!(f64),
        _ => {
            Err(torch2rust_aten::dispatch_macros::dtype_not_implemented("angle_cpu", iter.dtype(1)))
        }
    }
}

pub fn sgn(iter: &TensorIterator) -> Result<()> {
    at_dispatch!(iter.dtype(1),"sgn_cpu",[ComplexHalf: Complex<f16>,ComplexFloat: Complex<f32>,ComplexDouble: Complex<f64>],T => {
        unary_kernel(iter,grain::FUNCTION,|v:T| {
            let z:Z=convert(v);
            let r=z.re.hypot(z.im);
            if r==0. {T::default()} else {convert::<T,_>(z / Z::new(r,0.))}
        })
    })
}

pub fn angle(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(1).is_complex_type() {
        return magnitude(iter, true);
    }
    torch2rust_aten::at_dispatch_real_types!(iter.dtype(1),"angle_cpu",T => {
        unary_kernel(iter,grain::SIMPLE,|x:T| {
            let v:f64=convert(x);
            convert::<T,_>(if v.is_nan(){v} else if v<0. {std::f64::consts::PI} else {0.})
        })
    })
}

pub fn complex(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch!(iter.dtype(1),"complex_cpu",[Half:f16,Float:f32,Double:f64],T =>
        binary_kernel(iter,grain::SIMPLE,Complex::<T>::new))
}

pub fn polar(iter: &mut TensorIterator) -> Result<()> {
    torch2rust_aten::at_dispatch_floating_types!(iter.dtype(1),"polar_cpu",T =>
    binary_kernel(iter,grain::FUNCTION,|r:T,theta:T| {
        let (s,c)=theta.sin_cos();
        Complex::new(r*c,r*s)
    }))
}
