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
            "Exp2" => exp(x * Z::new(std::f64::consts::LN_2, 0.)),
            "Expm1" => {
                Z::new(a.exp_m1() * b.cos() - 2. * (b / 2.).sin().powi(2), a.exp() * b.sin())
            }
            // macOS uses complex multiplication for the change of base, so
            // log2(0+0j) has a NaN imaginary part. Linux scales each part.
            "Log2" if cfg!(target_os = "macos") => x.ln() * Z::new(std::f64::consts::LOG2_E, 0.),
            "Log2" => {
                let y=x.ln();
                Z::new(y.re*std::f64::consts::LOG2_E,y.im*std::f64::consts::LOG2_E)
            }
            "Log10" => {
                let y=x.ln();
                Z::new(y.re*std::f64::consts::LOG10_E,y.im*std::f64::consts::LOG10_E)
            }
            "Sinh" => Z::new(a.sinh() * b.cos(), a.cosh() * b.sin()),
            "Cosh" => Z::new(a.cosh() * b.cos(), a.sinh() * b.sin()),
            "Sinc" if x == Z::default() => ONE,
            "Sinc" => {
                let (u, v) = (a * std::f64::consts::PI, b * std::f64::consts::PI);
                Z::new(u.sin() * v.cosh(), u.cos() * v.sinh()) / Z::new(u, v)
            }
            "Tan" => {
                let t = (-2. * b.abs()).exp();
                let d = 1. + t * t + 2. * t * (2. * a).cos();
                Z::new(2. * t * (2. * a).sin() / d, (1. - t * t).copysign(b) / d)
            }
            "Atan" | "Atanh" => {
                let (u, v) = if op == "Atan" { (-b, a) } else { (a, b) };
                let r = ((u + 1.).hypot(v).ln() - (u - 1.).hypot(v).ln()) * 0.5;
                let i = (2. * v).atan2(1. - u * u - v * v) * 0.5;
                if op == "Atan" { Z::new(i, -r) } else { Z::new(r, i) }
            }
            "Asin" | "Acos" | "Acosh" | "Asinh" => {
                // The distances to the branch points determine the two coordinates.
                let (u, v) = if op == "Asinh" { (-b, a) } else { (a, b) };
                let radius = 0.5 * (u + 1.).hypot(v) + 0.5 * (u - 1.).hypot(v);
                let ratio = (u / radius).clamp(-1., 1.);
                let h = radius.max(1.).acosh();
                match op {
                    "Asin" => Z::new(ratio.asin(), h.copysign(v)),
                    "Acos" => Z::new(ratio.acos(), -h.copysign(v)),
                    "Acosh" => Z::new(h, ratio.acos().copysign(v)),
                    _ => Z::new(h.copysign(v), -ratio.asin()),
                }
            }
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
            // On Linux std::tanh uses glibc ctanh. A purely imaginary
            // nonfinite argument keeps its signed zero real part.
            "Tanh" if cfg!(target_env = "gnu") && a == 0. && !b.is_finite() => Z::new(a, f64::NAN),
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

/// PyTorch's x86 vectors divide components by the real magnitude. The scalar
/// remainder uses complex division, which also multiplies the other component
/// by zero. For (0, inf) this changes the real result from zero to NaN.
pub fn sgn(iter: &TensorIterator) -> Result<()> {
    use crate::engine::{CpuCapability, get_cpu_capability};
    let dtype = iter.dtype(1);
    let bytes = match get_cpu_capability() {
        CpuCapability::Avx512 => 64,
        CpuCapability::Avx2 => 32,
        _ => 0,
    };
    let block = 2 * bytes / dtype.element_size();
    let locked = iter.lock()?;
    let vectorized =
        block > 0 && dtype != ScalarType::ComplexHalf && locked.has_contiguous_first_dim();
    at_dispatch!(dtype, "sgn_cpu", [ComplexHalf: Complex<f16>, ComplexFloat: Complex<f32>, ComplexDouble: Complex<f64>], T => {
        super::loops::for_each(&locked, grain::FUNCTION, &|ptrs, strides, len, rows| {
            let end = if vectorized { len as usize / block * block } else { 0 };
            for row in 0..rows {
                for i in 0..len {
                    let at = |k:usize| ptrs[k].wrapping_offset((i*strides[k]+row*strides[k+2]) as isize).cast::<T>();
                    // SAFETY: the locked unary iterator bounds both operands and the result has the input type.
                    let z:Z = convert(unsafe {at(1).read()});
                    let r = z.re.hypot(z.im);
                    let result = if r == 0. {
                        Z::default()
                    } else if (i as usize) < end {
                        Z::new(z.re / r, z.im / r)
                    } else {
                        z / Z::new(r, 0.)
                    };
                    // SAFETY: the element belongs to this iteration and all inputs have been read.
                    unsafe {at(0).write(convert(result))};
                }
            }
        });
        Ok(())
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
