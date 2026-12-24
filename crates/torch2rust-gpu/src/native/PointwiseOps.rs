// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/PointwiseOps.mm
//   replaced aten/src/ATen/native/mps/operations/ConstantOps.mm
//   replaced aten/src/ATen/native/mps/kernels/ConstantKernel.metal
//   replaced aten/src/ATen/native/mps/operations/TensorCompare.mm
//   replaced aten/src/ATen/native/mps/kernels/TensorCompare.h
//   replaced aten/src/ATen/native/mps/kernels/TensorCompare.metal
//   replaced aten/src/ATen/native/cuda/DeviceAddCmulCdiv.cuh
//   replaced aten/src/ATen/native/cuda/FillKernel.cu
//   replaced aten/src/ATen/native/cuda/Lerp.cu
//   replaced aten/src/ATen/native/cuda/PointwiseOpsKernel.cu

//! Functions of up to three elements and some numbers, and filling with a number.

use super::copy::{Identity, passing_type};
use super::elem::{Elem, checked};
use super::loops::{Operation, T, V, elementwise, operations};
use cubecl::ir::Scope;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::{TensorIterator, at_dispatch_stored_types};
use torch2rust_c10::type_cast::Cast as _;
use torch2rust_c10::{Result, Scalar};

operations! {
    Ternary {
        Addcmul => addcmul(x, a, b, value),
        Clamp => clamp_both(x, low, high),
        ClampMin => clamp_min(x, low),
        ClampMax => clamp_max(x, high),
        Where => choose(condition, a, b),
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

/// NaN stays NaN, and `high` wins if it is lower than `low`.
#[cube]
fn clamp_both<E: Numeric>(x: E, low: E, high: E) -> E {
    clamp_max::<E>(clamp_min::<E>(x, low), high)
}

#[cube]
fn clamp_min<E: Numeric>(x: E, low: E) -> E {
    select(x < low, low, x)
}

#[cube]
fn clamp_max<E: Numeric>(x: E, high: E) -> E {
    select(high < x, high, x)
}

#[cube]
fn choose<E: Numeric>(condition: E, a: E, b: E) -> E {
    select(condition != E::from_int(0), a, b)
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

/// `clamp` with limits that are numbers, or else further inputs of the iterator.
pub(crate) fn clamp_kernel(
    iter: &TensorIterator,
    limits: &[Scalar],
    has_min: bool,
    has_max: bool,
) -> Result<()> {
    let compute = Elem::computed(iter.common_dtype(), "clamp")?;
    let op = match (has_min, has_max) {
        (true, true) => Ternary::Clamp,
        (true, false) => Ternary::ClampMin,
        _ => Ternary::ClampMax,
    };
    elementwise(iter, compute, op, limits)
}

pub(crate) fn where_kernel(iter: &TensorIterator) -> Result<()> {
    elementwise(iter, passing_type(Elem::stored(iter.dtype(0))?), Ternary::Where, &[])
}

pub(crate) fn fill_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    elementwise(iter, passing_type(Elem::stored(iter.dtype(0))?), Identity, &[value])
}

pub(crate) fn masked_fill_kernel(iter: &TensorIterator, value: Scalar) -> Result<()> {
    // The original refuses a number that the type does not have, even if no element changes.
    checked(value, iter.dtype(0))?;
    elementwise(iter, passing_type(Elem::stored(iter.dtype(0))?), MaskedFill, &[value])
}

/// What the original does with a limit before it compares: numbers wrap around into the type.
pub(crate) fn in_type(value: Scalar, iter: &TensorIterator) -> Result<Scalar> {
    at_dispatch_stored_types!(iter.dtype(0), "clamp", E => Ok(E::cast(value).into()))
}
