// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/PointwiseOpsKernel.cpp (missing: smooth_l1_backward_cpu_kernel, huber_backward_cpu_kernel, complex numbers, half precision)

//! Elementwise kernels with three operands.

use super::loops::{cpu_kernel_vec, grain, ternary_kernel};
use super::vec::Real;
use crate::vec_op;
use torch2rust_aten::{TensorIterator, at_dispatch_floating_types, at_dispatch_integral_types};
use torch2rust_c10::{Result, Scalar};

vec_op! {
    Addcmul { value }: |self, [x, a, b]| (V::splat(self.value) * a).mul_add(b, x);
    Addcdiv { value }: |self, [x, a, b]| x + V::splat(self.value) * a / b;
    MseBackward { norm }: |self, [x, target, grad]| V::splat(self.norm) * (x - target) * grad;
}

/// `x + value * a * b`
pub fn addcmul_cpu_kernel(iter: &mut TensorIterator, value: Scalar) -> Result<()> {
    let dtype = iter.common_dtype();
    if dtype.is_floating_type() {
        return at_dispatch_floating_types!(dtype, "addcmul_cpu_out", T => {
            let value: T = value.to()?;
            cpu_kernel_vec::<T, 3>(iter, grain::SIMPLE, Addcmul { value })
        });
    }
    at_dispatch_integral_types!(dtype, "addcmul_cpu_out", T => {
        let value: T = value.to()?;
        ternary_kernel(iter, grain::SIMPLE, move |x: T, a: T, b: T| {
            x.wrapping_add(value.wrapping_mul(a).wrapping_mul(b))
        })
    })
}

/// `x + value * a / b`. The operator does not accept integers.
pub fn addcdiv_cpu_kernel(iter: &mut TensorIterator, value: Scalar) -> Result<()> {
    at_dispatch_floating_types!(iter.common_dtype(), "addcdiv_cpu_out", T => {
        let value: T = value.to()?;
        cpu_kernel_vec::<T, 3>(iter, grain::DIVISION, Addcdiv { value })
    })
}

pub fn mse_backward_cpu_kernel(iter: &mut TensorIterator, norm: f64) -> Result<()> {
    at_dispatch_floating_types!(iter.dtype(0), "mse_backward_cpu_out", T => {
        let norm = <T as Real>::from_f64(norm);
        cpu_kernel_vec::<T, 3>(iter, grain::SIMPLE, MseBackward { norm })
    })
}
