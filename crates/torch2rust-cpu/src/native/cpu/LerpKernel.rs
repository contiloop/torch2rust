// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/LerpKernel.cpp (missing: complex numbers, half precision)

//! Linear interpolation.

use super::loops::{cpu_kernel_vec, grain};
use super::vec::Real;
use crate::vec_op;
use torch2rust_aten::{TensorIterator, at_dispatch_floating_types};
use torch2rust_c10::{Result, Scalar};

vec_op! {
    /// `start + weight * (end - start)`, or the same from the other end for a weight from 1/2 on, so
    /// that a weight of 1 gives exactly the end. A single weight is on one side for all elements.
    LerpFromStart { weight }: |self, [start, end]| {
        V::splat(self.weight).mul_add(end - start, start)
    };
    LerpFromEnd { rest }: |self, [start, end]| {
        V::splat(self.rest).neg_mul_add(end - start, end)
    };
    Lerp: |[start, end, weight]| {
        let is_small = weight.abs().lt(V::constant(0.5));
        let difference = end - start;
        let factor = V::select(is_small, weight, weight - V::one());
        factor.mul_add(difference, V::select(is_small, start, end))
    };
}

pub fn lerp_scalar_kernel(iter: &mut TensorIterator, weight: Scalar) -> Result<()> {
    at_dispatch_floating_types!(iter.common_dtype(), "lerp_kernel_scalar", T => {
        let weight: T = weight.to()?;
        if weight.abs() < 0.5 {
            return cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, LerpFromStart { weight });
        }
        cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, LerpFromEnd { rest: T::ONE - weight })
    })
}

pub fn lerp_tensor_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_floating_types!(iter.common_dtype(), "lerp_kernel_tensor", T => {
        cpu_kernel_vec::<T, 3>(iter, grain::SIMPLE, Lerp)
    })
}
