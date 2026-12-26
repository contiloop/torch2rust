// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/cpu/PowKernel.cpp

//! Powers.

use super::binary_ops_kernel::Integer;
use super::loops::{binary_kernel, cpu_kernel_vec, grain, unary_kernel};
use super::unary_ops_kernel::{reciprocal_kernel, rsqrt_kernel, sqrt_kernel};
use super::vec::Real;
use crate::vec_op;
use torch2rust_aten::{TensorIterator, at_dispatch_integral_types, at_dispatch_opmath};
use torch2rust_c10::{Result, Scalar, ScalarType, bf16, f16};

vec_op! {
    Pow: long |[base, exponent]| base.pow(exponent);
    PowScalar { exponent }: long |self, [base]| base.pow(V::splat(self.exponent));
    Square: |[base]| base * base;
    Cube: |[base]| base * base * base;
    InverseSquare: |[base]| (base * base).reciprocal();
}

/// A power of an integer, which wraps around. With a negative exponent, the fraction is cut off.
fn powi<T: Integer>(base: T, exponent: T) -> T {
    let minus_one = T::ONE.wrapping_neg();
    if exponent.is_negative() {
        let is_odd = exponent.to_i64() % 2 != 0;
        return if base == T::ONE || (base == minus_one && !is_odd) {
            T::ONE
        } else if base == minus_one {
            minus_one
        } else {
            T::ZERO
        };
    }
    let (mut result, mut base, mut left) = (T::ONE, base, exponent.to_i64());
    while left != 0 {
        if left & 1 == 1 {
            result = result.wrapping_mul(base);
        }
        left >>= 1;
        base = base.wrapping_mul(base);
    }
    result
}

pub fn pow_tensor_tensor_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.common_dtype().is_complex_type() {
        return super::complex_kernel::binary(iter, "pow", super::complex_kernel::pow);
    }
    let dtype = iter.common_dtype();
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "pow", T => {
            cpu_kernel_vec::<T, 2>(iter, grain::POWER, Pow)
        });
    }
    at_dispatch_integral_types!(dtype, "pow", T => {
        binary_kernel(iter, grain::DIVISION, powi::<T>)
    })
}

pub fn pow_tensor_scalar_kernel(iter: &mut TensorIterator, exponent: Scalar) -> Result<()> {
    if iter.common_dtype().is_complex_type() {
        let y = exponent.to()?;
        return super::complex_kernel::unary(iter, "pow", |x| super::complex_kernel::pow(x, y));
    }
    let dtype = iter.common_dtype();
    if !dtype.is_floating_type() {
        return at_dispatch_integral_types!(dtype, "pow", T => {
            let exponent: T = exponent.to()?;
            unary_kernel(iter, grain::DIVISION, move |base: T| powi(base, exponent))
        });
    }
    at_dispatch_opmath!(dtype, "pow", T => {
        // PyTorch casts the scalar to the storage type before widening for
        // arithmetic. Rounding can even change the parity of an integer power.
        let exponent = match dtype {
            ScalarType::BFloat16 => exponent.to::<bf16>()?.to_f64(),
            ScalarType::Half => exponent.to::<f16>()?.to_f64(),
            _ => exponent.to::<f64>()?,
        };
        if exponent == 0.5 {
            sqrt_kernel(iter)
        } else if exponent == -0.5 {
            rsqrt_kernel(iter)
        } else if exponent == -1.0 {
            reciprocal_kernel(iter)
        } else if exponent == 2.0 {
            cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, Square)
        } else if exponent == 3.0 {
            cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, Cube)
        } else if exponent == -2.0 {
            cpu_kernel_vec::<T, 1>(iter, grain::DIVISION, InverseSquare)
        } else {
            let exponent = <T as Real>::from_f64(exponent);
            cpu_kernel_vec::<T, 1>(iter, grain::POWER, PowScalar { exponent })
        }
    })
}
