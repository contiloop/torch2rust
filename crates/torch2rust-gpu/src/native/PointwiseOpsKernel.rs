// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/PointwiseOps.mm
//   replaced aten/src/ATen/native/mps/operations/ConstantOps.mm
//   replaced aten/src/ATen/native/mps/kernels/ConstantKernel.metal
//   replaced aten/src/ATen/native/cuda/DeviceAddCmulCdiv.cuh
//   replaced aten/src/ATen/native/cuda/FillKernel.cu
//   replaced aten/src/ATen/native/cuda/Lerp.cu
//   partial aten/src/ATen/native/cuda/PointwiseOpsKernel.cu (missing: huber_loss_backward, smooth_l1_loss_backward)

//! Functions of up to three elements and some numbers, and filling with a number.

use super::copy::{Identity, passing_type};
use super::elem::{Elem, checked};
use super::loops::{Operation, T, V, elementwise, operations};
use super::tensor_compare_kernels::choose;
use cubecl::ir::Scope;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::TensorIterator;
use torch2rust_c10::{Result, Scalar};

operations! {
    Ternary {
        Addcmul => addcmul(x, a, b, value),
    }
}

operations! {
    RealTernary {
        Addcdiv => addcdiv(x, a, b, value),
        Lerp => lerp(a, b, weight),
    }
}

#[cube]
fn addcmul<E: Numeric>(x: E, a: E, b: E, value: E) -> E {
    x + value * a * b
}

#[cube]
fn addcdiv<F: Float>(x: F, a: F, b: F, value: F) -> F {
    x + value * a / b
}

/// Starts from the nearer end, so that a weight of 1 gives `b` exactly.
#[cube]
fn lerp<F: Float>(a: F, b: F, weight: F) -> F {
    let is_near = weight.abs() < F::new(0.5_f32);
    select(is_near, a + weight * (b - a), b - (b - a) * (F::new(1.0_f32) - weight))
}

/// Replaces elements where the mask is set. The output comes first and then the mask and the number.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MaskedFill;

impl Operation for MaskedFill {
    fn reads_outputs(&self) -> bool {
        true
    }

    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        smallvec![choose::expand::<T>(scope, x[1], x[2], x[0])]
    }
}

pub(crate) fn addcmul_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    let compute = Elem::computed(iter.common_dtype(), "addcmul")?;
    let value = checked(value, iter.common_dtype())?;
    elementwise(iter, compute, Ternary::Addcmul, &[value])
}

pub(crate) fn addcdiv_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    let compute = Elem::floating(iter.common_dtype(), "addcdiv")?;
    elementwise(iter, compute, RealTernary::Addcdiv, &[value])
}

pub(crate) fn lerp_kernel(iter: &TensorIterator, weight: Option<Scalar>) -> Result<()> {
    let compute = Elem::floating(iter.common_dtype(), "lerp")?;
    elementwise(iter, compute, RealTernary::Lerp, weight.as_slice())
}

pub(crate) fn fill_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    let elem = Elem::stored(iter.dtype(0), "fill_")?;
    elementwise(iter, passing_type(elem), Identity, &[value])
}

pub(crate) fn masked_fill_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    // The original refuses a number that the type does not have, even if no element changes.
    checked(value, iter.dtype(0))?;
    let elem = Elem::stored(iter.dtype(0), "masked_fill_")?;
    elementwise(iter, passing_type(elem), MaskedFill, &[value])
}
