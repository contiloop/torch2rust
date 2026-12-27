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
    if iter.dtype(0).is_complex_type() {
        return super::complex::pointwise(iter, super::complex::Op::Addcmul, Some(value));
    }
    let compute = Elem::computed(iter.common_dtype(), "addcmul")?;
    let value = checked(value, iter.common_dtype())?;
    elementwise(iter, compute, Ternary::Addcmul, &[value])
}

pub(crate) fn addcdiv_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    if iter.dtype(0).is_complex_type() {
        return super::complex::pointwise(iter, super::complex::Op::Addcdiv, Some(value));
    }
    let compute = Elem::real(iter.common_dtype(), "addcdiv")?;
    let value = if iter.common_device().is_mps() && compute != compute.opmath() {
        checked(value, iter.common_dtype())?
    } else {
        value
    };
    elementwise(iter, compute, RealTernary::Addcdiv, &[value])
}

// The Metal scalar lerp kernel rounds both the difference and the product.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ReducedLerp(Elem);

impl Operation for ReducedLerp {
    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        smallvec![reduced_lerp::expand::<T>(scope, x[0], x[1], x[2], self.0)]
    }
}

#[cube]
fn reduced_lerp<F: Float>(a: F, b: F, w: F, #[comptime] elem: Elem) -> F {
    if comptime!(elem == Elem::F16) {
        let d = torch2rust_c10::f16::cast_from(b - a);
        a + F::cast_from(torch2rust_c10::f16::cast_from(w * F::cast_from(d)))
    } else {
        let d = torch2rust_c10::bf16::cast_from(b - a);
        a + F::cast_from(torch2rust_c10::bf16::cast_from(w * F::cast_from(d)))
    }
}

pub(crate) fn lerp_kernel(iter: &TensorIterator, weight: Option<Scalar>) -> Result<()> {
    if iter.dtype(0).is_complex_type() {
        return super::complex::pointwise(iter, super::complex::Op::Lerp, weight);
    }
    let compute = Elem::real(iter.common_dtype(), "lerp")?;
    if iter.common_device().is_mps()
        && compute != compute.opmath()
        && let Some(w) = weight
    {
        return elementwise(
            iter,
            compute,
            ReducedLerp(compute),
            &[checked(w, iter.common_dtype())?],
        );
    }
    elementwise(iter, compute, RealTernary::Lerp, weight.as_slice())
}

pub(crate) fn fill_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    use super::complex::{Op, pointwise};
    if iter.dtype(0).is_complex_type() {
        return pointwise(iter, Op::Fill, Some(value));
    }
    // An integer cannot be infinite or NaN.
    checked(value, iter.dtype(0))?;
    let elem = Elem::stored(iter.dtype(0), "fill_")?;
    elementwise(iter, passing_type(elem), Identity, &[value])
}

pub(crate) fn masked_fill_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    if iter.dtype(0).is_complex_type() {
        return super::complex::pointwise(iter, super::complex::Op::MaskedFill, Some(value));
    }
    // The original refuses a number that the type does not have, even if no element changes.
    checked(value, iter.dtype(0))?;
    let elem = Elem::stored(iter.dtype(0), "masked_fill_")?;
    elementwise(iter, passing_type(elem), MaskedFill, &[value])
}
