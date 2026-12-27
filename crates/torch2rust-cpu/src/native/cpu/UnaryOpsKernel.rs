// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/UnaryOpsKernel.cpp (missing: operators outside selection.rs, the paths through MKL)
//   replaced aten/src/ATen/cpu/vml.h

//! Functions of one operand.
//!
//! The original computes `exp`, `log`, `sin` and the like with `vml.h`, which calls MKL where there is
//! one and vectors otherwise. Here they are elementwise kernels like all others.

use super::binary_ops_kernel::{Integer, truth};
use super::loops::{cpu_kernel_vec, grain, unary_kernel};
use super::vec::Real;
use crate::vec_op;
use torch2rust_aten::{
    TensorIterator, at_dispatch_integral_types, at_dispatch_opmath, at_dispatch_ordinary_types,
};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{Result, Scalar, ScalarType};

macro_rules! real_functions {
    ($($name:ident => $f:ident;)*) => {$(
        fn $name<T: Real>(x:T)->T {T::from_f64(x.to_f64().$f())}
    )*};
}
real_functions! {
    acos_value => acos;
    asin_value => asin;
    atan_value => atan;
    acosh_value => acosh;
    asinh_value => asinh;
    atanh_value => atanh;
    sinh_value => sinh;
    cosh_value => cosh;
    tan_value => tan;
    exp2_value => exp2;
    expm1_value => exp_m1;
    log2_value => log2;
    log10_value => log10;
}

fn sinc_value<T: Real>(x: T) -> T {
    if size_of::<T>() == 4 {
        let y = (x.to_f64() as f32) * std::f32::consts::PI;
        return T::from_f64(if y == 0.0 { 1.0 } else { f64::from(y.sin() / y) });
    }
    let y = x.to_f64() * std::f64::consts::PI;
    T::from_f64(if y == 0.0 { 1.0 } else { y.sin() / y })
}

vec_op! {
    Abs: |[x]| x.abs();
    Neg: |[x]| -x;
    Reciprocal: |[x]| x.reciprocal();
    Sqrt: |[x]| x.sqrt();
    Rsqrt: |[x]| x.sqrt().reciprocal();
    Ceil: |[x]| x.ceil();
    Trunc: |[x]| x.trunc();
    Frac: |[x]| x - x.trunc();
    Floor: |[x]| x.floor();
    Round: |[x]| x.round();
    /// 0 for NaN, too.
    Sign: |[x]| {
        let (zero, one) = (V::zero(), V::one());
        V::select(zero.lt(x), one, zero) - V::select(x.lt(zero), one, zero)
    };
    RoundTo { scale }: |self, [x]| (x * V::splat(self.scale)).round() / V::splat(self.scale);
    RoundToTens { scale }: |self, [x]| (x / V::splat(self.scale)).round() * V::splat(self.scale);
    Sigmoid: long |[x]| ((-x).exp() + V::one()).reciprocal();
    Exp: long |[x]| x.exp();
    Log: long |[x]| x.log();
    Log1p: long |[x]| x.log1p();
    Acos: long |[x]| x.map(acos_value);
    Asin: long |[x]| x.map(asin_value);
    Atan: long |[x]| x.map(atan_value);
    Acosh: long |[x]| x.map(acosh_value);
    Asinh: long |[x]| x.map(asinh_value);
    Atanh: long |[x]| x.map(atanh_value);
    Sinh: long |[x]| x.map(sinh_value);
    Cosh: long |[x]| x.map(cosh_value);
    Tan: long |[x]| x.map(tan_value);
    Exp2: long |[x]| x.map(exp2_value);
    Expm1: long |[x]| x.map(expm1_value);
    Log2: long |[x]| x.map(log2_value);
    Log10: long |[x]| x.map(log10_value);
    Sinc: long |[x]| x.map(sinc_value);
    Sin: long |[x]| x.sin();
    Cos: long |[x]| x.cos();
    Tanh: long |[x]| x.tanh();
}

macro_rules! floating_kernels {
    ($($kernel:ident, $name:literal, $grain:ident, $Op:ident;)*) => { $(
        pub fn $kernel(iter: &mut TensorIterator) -> Result<()> {
            if iter.dtype(1).is_complex_type() && !matches!(stringify!($Op), "Ceil" | "Floor" | "Trunc" | "Frac" | "Round") {
                return super::complex_kernel::function(iter,stringify!($Op));
            }
            at_dispatch_opmath!(iter.dtype(0), $name, T => {
                cpu_kernel_vec::<T, 1>(iter, grain::$grain, $Op)
            })
        }
    )* };
}

floating_kernels! {
    sigmoid_kernel, "sigmoid_cpu", FUNCTION, Sigmoid;
    exp_kernel, "vml_cpu", FUNCTION, Exp;
    log_kernel, "vml_cpu", FUNCTION, Log;
    log1p_kernel, "vml_cpu", FUNCTION, Log1p;
    acos_kernel, "acos_cpu", FUNCTION, Acos;
    asin_kernel, "asin_cpu", FUNCTION, Asin;
    atan_kernel, "atan_cpu", FUNCTION, Atan;
    acosh_kernel, "acosh_cpu", FUNCTION, Acosh;
    asinh_kernel, "asinh_cpu", FUNCTION, Asinh;
    atanh_kernel, "atanh_cpu", FUNCTION, Atanh;
    sinh_kernel, "sinh_cpu", FUNCTION, Sinh;
    cosh_kernel, "cosh_cpu", FUNCTION, Cosh;
    tan_kernel, "tan_cpu", FUNCTION, Tan;
    exp2_kernel, "exp2_cpu", FUNCTION, Exp2;
    expm1_kernel, "expm1_cpu", FUNCTION, Expm1;
    log2_kernel, "log2_cpu", FUNCTION, Log2;
    log10_kernel, "log10_cpu", FUNCTION, Log10;
    sinc_kernel, "sinc_cpu", FUNCTION, Sinc;
    sin_kernel, "vml_cpu", FUNCTION, Sin;
    cos_kernel, "vml_cpu", FUNCTION, Cos;
    tanh_kernel, "vml_cpu", FUNCTION, Tanh;
    sqrt_kernel, "vml_cpu", DIVISION, Sqrt;
    rsqrt_opmath_kernel, "rsqrt_cpu", DIVISION, Rsqrt;
    reciprocal_kernel, "reciprocal_cpu", DIVISION, Reciprocal;
    ceil_kernel, "vml_cpu", SIMPLE, Ceil;
    trunc_kernel, "vml_cpu", SIMPLE, Trunc;
    frac_kernel, "frac_cpu", SIMPLE, Frac;
    floor_kernel, "vml_cpu", SIMPLE, Floor;
    round_kernel, "vml_cpu", SIMPLE, Round;
}

pub fn abs_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(1).is_complex_type() {
        return super::complex_kernel::magnitude(iter, false);
    }
    let dtype = iter.dtype(0);
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "abs_cpu", T => {
            cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, Abs)
        });
    }
    at_dispatch_integral_types!(dtype, "abs_cpu", T => {
        let abs = |x: T| if Integer::is_negative(x) { x.wrapping_neg() } else { x };
        unary_kernel(iter, grain::SIMPLE, abs)
    })
}

pub fn neg_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(1).is_complex_type() {
        use torch2rust_c10::{Complex, f16};
        return torch2rust_aten::at_dispatch!(iter.dtype(1),"neg_cpu",[ComplexHalf: Complex<f16>,ComplexFloat: Complex<f32>,ComplexDouble: Complex<f64>],T =>
        unary_kernel(iter,grain::SIMPLE,|z:T| Complex::new(-z.re,-z.im)));
    }
    let dtype = iter.dtype(0);
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "neg_cpu", T => {
            cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, Neg)
        });
    }
    at_dispatch_integral_types!(dtype, "neg_cpu", T => {
        unary_kernel(iter, grain::SIMPLE, |x: T| x.wrapping_neg())
    })
}

/// `sign`, and `sgn`, which differs from it only for complex numbers.
pub fn sign_kernel(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.dtype(0);
    if dtype == ScalarType::Bool {
        return unary_kernel(iter, grain::SIMPLE, |x: bool| x);
    }
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "sign_cpu", T => {
            cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, Sign)
        });
    }
    at_dispatch_integral_types!(dtype, "sign_cpu", T => {
        unary_kernel(iter, grain::SIMPLE, |x: T| {
            T::from(x > 0).wrapping_sub(T::from(Integer::is_negative(x)))
        })
    })
}

pub fn round_decimals_kernel(iter: &mut TensorIterator, decimals: i64) -> Result<()> {
    at_dispatch_opmath!(iter.dtype(0), "round_cpu", T => {
        let scale = 10f64.powi(decimals.unsigned_abs().min(400) as i32);
        let scale = <T as Real>::from_f64(scale);
        if decimals < 0 {
            return cpu_kernel_vec::<T, 1>(iter, grain::DIVISION, RoundToTens { scale });
        }
        cpu_kernel_vec::<T, 1>(iter, grain::DIVISION, RoundTo { scale })
    })
}

/// The output can have another type than the input.
pub fn logical_not_kernel(iter: &mut TensorIterator) -> Result<()> {
    let out = iter.dtype(0);
    if iter.dtype(1).is_complex_type() {
        return torch2rust_aten::at_dispatch_complex_types!(iter.dtype(1),"logical_not_cpu",T => {
            torch2rust_aten::at_dispatch_ordinary_and_complex!(out,"logical_not_cpu",Out =>
                unary_kernel(iter, grain::SIMPLE, |x:T| Out::from_scalar(Scalar::Bool(!truth(x)))))
        });
    }
    at_dispatch_ordinary_types!(iter.dtype(1), "logical_not_cpu", T => {
        if out == ScalarType::Bool {
            return unary_kernel(iter, grain::SIMPLE, |x: T| !truth(x));
        }
        at_dispatch_ordinary_types!(out, "logical_not_cpu", Out => {
            unary_kernel(iter, grain::SIMPLE, |x: T| Out::from_scalar(Scalar::Bool(!truth(x))))
        })
    })
}

pub fn bitwise_not_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_integral_types!(iter.dtype(0),"bitwise_not_cpu",[Bool:bool],T=>{
        unary_kernel(iter,grain::SIMPLE,|a:T|!a)
    })
}

pub fn classify_kernel(iter: &mut TensorIterator, inf: Option<f64>) -> Result<()> {
    let dtype = iter.dtype(1);
    if let Some(target) = inf {
        return torch2rust_aten::at_dispatch_stored_types!(dtype,"isinf_cpu",T=>{
            unary_kernel(iter,grain::SIMPLE,|x:T| Scalar::from(x).to_double()==target)
        });
    }
    at_dispatch_ordinary_types!(dtype,"signbit_cpu",T=>{
        unary_kernel(iter,grain::SIMPLE,|x:T|Scalar::from(x).to_double().is_sign_negative())
    })
}

// The half kernel rounds the root to storage precision before taking the reciprocal.
// The distinction is visible in the forward derivative of asinh at -1.25.
pub fn rsqrt_kernel(iter: &mut TensorIterator) -> Result<()> {
    // For x86, a vectorized pair of 16 half lanes instead uses float32.
    let scalar = cfg!(target_arch = "aarch64")
        || iter.shape().first().copied().unwrap_or(1) < 32
        || iter.strides(1).first().is_some_and(|&stride| stride != 2);
    if iter.dtype(1) == ScalarType::Half && scalar {
        use torch2rust_c10::f16;
        return unary_kernel(iter, grain::DIVISION, |x: f16| {
            f16::ONE / f16::from_f32(x.to_f32().sqrt())
        });
    }
    rsqrt_opmath_kernel(iter)
}

// Laplace's continued fraction gives erfc(x)*exp(x*x) directly, without
// subtracting two nearly equal numbers or overflowing the exponential.
fn erfcx_value(x: f64) -> f64 {
    if x < 1.5 {
        return (1. - super::vec::elementary::erf(x)) * (x * x).exp();
    }
    let mut r = 0.;
    for n in (1..=100).rev() {
        r = (0.5 * f64::from(n)) / (x + r);
    }
    0.5 * std::f64::consts::FRAC_2_SQRT_PI / (x + r)
}
fn erfc_value(x: f64) -> f64 {
    if x < 1.5 { 1. - super::vec::elementary::erf(x) } else { erfcx_value(x) * (-x * x).exp() }
}
fn log_ndtr_value(x: f64) -> f64 {
    let t = x * std::f64::consts::FRAC_1_SQRT_2;
    if t < 0. { (0.5 * erfcx_value(-t)).ln() - t * t } else { (-0.5 * erfc_value(t)).ln_1p() }
}

// Invert the log of the smaller tail. Newton steps use the ratio of the
// Gaussian density and the tail, so even subnormal probabilities work.
fn inverse_tail(log_p: f64) -> f64 {
    if log_p == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    let mut x = (-2. * log_p).sqrt();
    for _ in 0..8 {
        let scaled = erfcx_value(x * std::f64::consts::FRAC_1_SQRT_2);
        let residual = (0.5 * scaled).ln() - 0.5 * x * x - log_p;
        x += residual * scaled * (std::f64::consts::PI / 2.).sqrt();
    }
    x
}
fn ndtri_value(p: f64) -> f64 {
    if p == 0.5 {
        return 0.;
    }
    if p < 0.5 { -inverse_tail(p.ln()) } else { inverse_tail((-p).ln_1p()) }
}
fn erfinv_value(x: f64) -> f64 {
    if x.abs() < 1e-8 {
        return x * std::f64::consts::PI.sqrt() * 0.5;
    }
    (inverse_tail((-x.abs()).ln_1p() - std::f64::consts::LN_2) * std::f64::consts::FRAC_1_SQRT_2)
        .copysign(x)
}
fn entr_value(x: f64) -> f64 {
    if x == 0. {
        0.
    } else if x < 0. {
        f64::NEG_INFINITY
    } else {
        -x * x.ln()
    }
}
fn evaluate<T: Real>(x: T, f: fn(f64) -> f64) -> T {
    T::from_f64(f(x.to_f64()))
}

vec_op! {
    Erf: long |[x]| x.erf();
    Erfc: long |[x]| x.map(|a|evaluate(a,erfc_value));
    Erfinv: long |[x]| x.map(|a|evaluate(a,erfinv_value));
    Erfcx: long |[x]| x.map(|a|evaluate(a,erfcx_value));
    Entr: long |[x]| x.map(|a|evaluate(a,entr_value));
    Ndtri: long |[x]| x.map(|a|evaluate(a,ndtri_value));
    LogNdtr: long |[x]| x.map(|a|evaluate(a,log_ndtr_value));
}

macro_rules! special_kernels {
    ($($kernel:ident,$op:ident,$dispatch:ident;)*)=>{$(
        pub fn $kernel(it:&mut TensorIterator)->Result<()>{
            torch2rust_aten::$dispatch!(it.dtype(0),stringify!($kernel),T=>{
                cpu_kernel_vec::<T,1>(it,grain::FUNCTION,$op)
            })
        }
    )*};
}
special_kernels! {
    erf_kernel,Erf,at_dispatch_opmath;
    erfc_kernel,Erfc,at_dispatch_opmath;
    erfinv_kernel,Erfinv,at_dispatch_opmath;
    special_erfcx_kernel,Erfcx,at_dispatch_floating_types;
    special_entr_kernel,Entr,at_dispatch_opmath;
    special_ndtri_kernel,Ndtri,at_dispatch_floating_types;
    special_log_ndtr_kernel,LogNdtr,at_dispatch_floating_types;
}

pub fn nan_to_num_kernel(it: &mut TensorIterator, replacements: [f64; 3]) -> Result<()> {
    at_dispatch_ordinary_types!(it.dtype(1),"nan_to_num_cpu",T=>{
        unary_kernel(it,grain::SIMPLE,|value:T|{
            let x=Scalar::from(value).to_double();
            let i=if x.is_nan(){0}else if x==f64::INFINITY{1}else if x==f64::NEG_INFINITY{2}else{return value;};
            T::from_scalar(Scalar::Double(replacements[i]))
        })
    })
}
fn logit_value(x: f64, eps: Option<f64>) -> f64 {
    let eps = eps.unwrap_or(-1.);
    let z = if eps < 0. {
        x
    } else if x < eps {
        eps
    } else if x > 1. - eps {
        1. - eps
    } else {
        x
    };
    (z / (1. - z)).ln()
}
pub fn logit_kernel(it: &mut TensorIterator, eps: Option<f64>) -> Result<()> {
    // Both the CPU scalar loop and the contiguous MKL path store the odds
    // in Half before taking the logarithm. BCE uses this value for dL/dtarget.
    if it.common_dtype() == ScalarType::Half {
        use torch2rust_c10::f16;
        let lo = f16::from_f64(eps.unwrap_or(-1.));
        let hi = f16::ONE - lo;
        return unary_kernel(it, grain::FUNCTION, move |x: f16| {
            let z = if lo < f16::ZERO {
                x
            } else if x < lo {
                lo
            } else if x > hi {
                hi
            } else {
                x
            };
            let odds = z / (f16::ONE - z);
            f16::from_f32(odds.to_f32().ln())
        });
    }
    at_dispatch_opmath!(it.dtype(0),"logit_cpu",T=>{
        cpu_kernel_vec::<T,1>(it,grain::FUNCTION,Logit{eps: T::from_f64(eps.unwrap_or(-1.))})
    })
}
vec_op! {
    Logit { eps }: long |self,[x]| x.map(|a| V::Element::from_f64(logit_value(a.to_f64(),Some(self.eps.to_f64()))));
}
