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
    sin_kernel, "vml_cpu", FUNCTION, Sin;
    cos_kernel, "vml_cpu", FUNCTION, Cos;
    tanh_kernel, "vml_cpu", FUNCTION, Tanh;
    sqrt_kernel, "vml_cpu", DIVISION, Sqrt;
    rsqrt_kernel, "rsqrt_cpu", DIVISION, Rsqrt;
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
