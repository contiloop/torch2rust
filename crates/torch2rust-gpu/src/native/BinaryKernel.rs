// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/BinaryOps.mm
//   replaced aten/src/ATen/native/mps/operations/BinaryKernel.h
//   partial aten/src/ATen/native/mps/operations/BinaryKernel.mm (missing: atan2, complex, copysign, fmax, fmin, fmod, gcd, hypot, igamma, logaddexp, nextafter, polar, polynomials, remainder, xlogy, zeta)
//   partial aten/src/ATen/native/mps/kernels/BinaryKernel.metal (missing: atan2, copysign, fmax, fmin, fmod, gcd, hypot, igamma, logaddexp, nextafter, polar, polynomials, remainder, xlogy, zeta)
//   replaced aten/src/ATen/native/cuda/BinaryDivFloorKernel.cu
//   replaced aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu
//   replaced aten/src/ATen/native/cuda/BinaryDivTruncKernel.cu
//   replaced aten/src/ATen/native/cuda/BinaryInternal.h
//   partial aten/src/ATen/native/cuda/BinaryLogicalOpsKernels.cu (missing: logical_xor)
//   partial aten/src/ATen/native/cuda/BinaryMiscBackwardOpsKernels.cu (missing: logit_backward)
//   partial aten/src/ATen/native/cuda/BinaryMiscOpsKernels.cu (missing: huber_loss, ldexp, smooth_l1_loss, xlog1py, xlogy)
//   replaced aten/src/ATen/native/cuda/BinaryMulKernel.cu
//   replaced aten/src/ATen/native/cuda/CompareEQKernel.cu
//   replaced aten/src/ATen/native/cuda/CompareKernels.cu
//   partial aten/src/ATen/native/cuda/MaxMinElementwiseKernel.cu (missing: fmax, fmin)
//   replaced aten/src/ATen/native/cuda/Pow.cuh
//   replaced aten/src/ATen/native/cuda/PowKernel.cu

//! Functions of two elements: arithmetic, comparisons, powers and some derivatives.

use super::elem::{Elem, checked, is_nan};
use super::loops::{Operation, elementwise, operations};
use cubecl::prelude::*;
use torch2rust_aten::native::binary_ops::{RoundingMode, alpha_check};
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_aten::{Tensor, TensorIterator, ops};
use torch2rust_c10::type_cast::Cast as _;
use torch2rust_c10::{Result, Scalar};

operations! {
    /// Functions for every type. Comparisons return 0 or 1.
    Binary {
        Add => add(a, b),
        // `a + alpha * b`
        AddScaled => add_scaled(a, b, alpha),
        Sub => sub(a, b),
        Mul => mul(a, b),
        Eq => eq(a, b),
        Ne => ne(a, b),
        Lt => lt(a, b),
        Le => le(a, b),
        Gt => gt(a, b),
        Ge => ge(a, b),
        LogicalAnd => logical_and(a, b),
        LogicalOr => logical_or(a, b),
        Maximum => maximum(a, b),
        Minimum => minimum(a, b),
    }
}

operations! {
    RealBinary {
        Div => div(a, b),
        DivFloor => div_floor(a, b),
        DivTrunc => div_trunc(a, b),
        Pow => pow(a, b),
        SquaredDifference => squared_difference(a, b),
        // The derivatives of functions, from the gradient of their output and the output itself.
        SigmoidBackward => sigmoid_backward(grad, y),
        TanhBackward => tanh_backward(grad, y),
    }
}

operations! {
    IntBinary {
        DivFloor => int_div_floor(a, b),
        DivTrunc => int_div_trunc(a, b),
        DivTruncCuda => int_div_trunc_cuda(a, b),
        DivFloorCuda => int_div_floor_cuda(a, b),
        Pow => int_pow(a, b),
    }
}

operations! {
    /// Powers with a fixed exponent that need no logarithm.
    FixedPower {
        Square => square(x),
        Cube => cube_power(x),
        InverseSquare => inverse_square(x),
    }
}

#[cube]
fn add<E: Numeric>(a: E, b: E) -> E {
    a + b
}

#[cube]
fn add_scaled<E: Numeric>(a: E, b: E, alpha: E) -> E {
    a + b * alpha
}

#[cube]
fn sub<E: Numeric>(a: E, b: E) -> E {
    a - b
}

#[cube]
fn mul<E: Numeric>(a: E, b: E) -> E {
    a * b
}

#[cube]
fn eq<E: Numeric>(a: E, b: E) -> E {
    E::cast_from(a == b)
}

#[cube]
fn ne<E: Numeric>(a: E, b: E) -> E {
    E::cast_from(a != b)
}

#[cube]
fn lt<E: Numeric>(a: E, b: E) -> E {
    E::cast_from(a < b)
}

#[cube]
fn le<E: Numeric>(a: E, b: E) -> E {
    E::cast_from(a <= b)
}

#[cube]
fn gt<E: Numeric>(a: E, b: E) -> E {
    E::cast_from(a > b)
}

#[cube]
fn ge<E: Numeric>(a: E, b: E) -> E {
    E::cast_from(a >= b)
}

#[cube]
fn logical_and<E: Numeric>(a: E, b: E) -> E {
    let zero = E::from_int(0);
    E::cast_from(a != zero && b != zero)
}

#[cube]
fn logical_or<E: Numeric>(a: E, b: E) -> E {
    let zero = E::from_int(0);
    E::cast_from(a != zero || b != zero)
}

/// NaN if one of the two is.
#[cube]
pub(super) fn maximum<E: Numeric>(a: E, b: E) -> E {
    select(a > b || is_nan::<E>(a), a, b)
}

#[cube]
fn minimum<E: Numeric>(a: E, b: E) -> E {
    select(a < b || is_nan::<E>(a), a, b)
}

#[cube]
fn div<F: Float>(a: F, b: F) -> F {
    a / b
}

#[cube]
fn div_trunc<F: Float>(a: F, b: F) -> F {
    (a / b).trunc()
}

/// `div_floor_floating`: finds the quotient from the remainder, which is exact, so that a quotient
/// just below an integer is not rounded up to it. For GPUs of NVIDIA, CubeCL computes the remainder from the
/// rounded quotient, and it can have the other sign. The result is the same up to quotients of 4 million, and
/// then differs by 2.4e-7 of its size at most.
#[cube]
fn div_floor<F: Float>(a: F, b: F) -> F {
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let remainder = a % b;
    let is_below = (b < zero && remainder > zero) || (b > zero && remainder < zero);
    let quotient = (a - remainder) / b - select(is_below, one, zero);
    let floor = quotient.floor();
    let floor = floor + select(quotient - floor > F::new(0.5_f32), one, zero);
    let plain = a / b;
    // Keeps the sign of a zero. `plain * 0` would do so too, but CubeCL replaces it by 0.
    let floor = select(quotient == zero, select(plain > zero, zero, plain), floor);
    select(b == zero, plain, floor)
}

/// A division by zero has no result on a GPU. Here it gives 0.
#[cube]
fn int_div_trunc<I: Int>(a: I, b: I) -> I {
    let zero = I::from_int(0);
    let is_zero = b == zero;
    let quotient = a / select(is_zero, I::from_int(1), b);
    select(is_zero, zero, quotient)
}

#[cube]
fn int_div_floor<I: Int>(a: I, b: I) -> I {
    let zero = I::from_int(0);
    let quotient = int_div_trunc::<I>(a, b);
    let is_exact = quotient * b == a || b == zero;
    let is_below = !is_exact && ((a < zero && b > zero) || (a > zero && b < zero));
    quotient - I::cast_from(is_below)
}

/// PyTorch does not catch a division by zero, and an NVIDIA GPU gives a number of ones then.
#[cube]
fn int_div_trunc_cuda<I: Int>(a: I, b: I) -> I {
    let zero = I::from_int(0);
    let is_zero = b == zero;
    let divisor = select(is_zero, I::from_int(1), b);
    select(is_zero, zero - divisor, a / divisor)
}

/// By zero, signed numbers give 0 and unsigned ones a number of ones.
#[cube]
fn int_div_floor_cuda<I: Int>(a: I, b: I) -> I {
    let zero = I::from_int(0);
    let by_zero = int_div_trunc_cuda::<I>(a, b);
    let by_zero = select(by_zero < zero, zero, by_zero);
    select(b == zero, by_zero, int_div_floor::<I>(a, b))
}

/// The function of Metal needs help with negative bases.
#[cube]
fn pow<F: Float>(base: F, exponent: F) -> F {
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let half = exponent * F::new(0.5_f32);
    let is_integer = exponent.floor() == exponent;
    let is_even = half.floor() == half;
    let size = base.abs().powf(exponent);
    // An infinite exponent is even.
    let is_negative = base < zero && is_integer && !is_even;
    let result = select(is_negative, -size, size);
    let has_no_result =
        base < zero && !is_integer && base.abs() != F::cast_from(f32::INFINITY.runtime());
    let result = select(has_no_result, F::cast_from(f32::NAN.runtime()), result);
    let result = select(
        is_nan::<F>(base) || is_nan::<F>(exponent),
        F::cast_from(f32::NAN.runtime()),
        result,
    );
    select(exponent == zero || base == one, one, result)
}

/// `powi`: a negative exponent gives 0, except for a base of 1 or -1.
#[cube]
fn int_pow<I: Int>(base: I, exponent: I) -> I {
    let zero = I::from_int(0);
    let one = I::from_int(1);
    let mut result = one;
    if exponent < zero {
        let is_odd = (exponent & one) == one;
        let minus_one = zero - one;
        let of_minus_one = select(is_odd, minus_one, one);
        result = select(base == one, one, select(base == minus_one, of_minus_one, zero));
    } else {
        let mut factor = base;
        let mut rest = exponent;
        while rest > zero {
            if (rest & one) == one {
                result *= factor;
            }
            factor *= factor;
            rest >>= one;
        }
    }
    result
}

#[cube]
fn square<E: Numeric>(x: E) -> E {
    x * x
}

#[cube]
fn cube_power<E: Numeric>(x: E) -> E {
    x * x * x
}

#[cube]
fn inverse_square<F: Float>(x: F) -> F {
    (x * x).recip()
}

#[cube]
fn squared_difference<F: Float>(a: F, b: F) -> F {
    let difference = a - b;
    difference * difference
}

#[cube]
fn sigmoid_backward<F: Float>(grad: F, y: F) -> F {
    grad * (F::new(1.0_f32) - y) * y
}

#[cube]
fn tanh_backward<F: Float>(grad: F, y: F) -> F {
    grad * (F::new(1.0_f32) - y * y)
}

pub(crate) fn binary_kernel(iter: &TensorIterator, op: Binary) -> Result<()> {
    use super::complex::{Op, pointwise};
    if iter.common_dtype().is_complex_type() {
        let op = match op {
            Binary::LogicalAnd => Op::LogicalAnd,
            Binary::LogicalOr => Op::LogicalOr,
            Binary::Add => Op::Add,
            Binary::Sub => Op::Sub,
            Binary::Mul => Op::Mul,
            Binary::Eq => Op::Eq,
            Binary::Ne => Op::Ne,
            _ => {
                return Err(torch2rust_c10::torch_error!(
                    NotImplemented,
                    "{op:?} for complex on {}",
                    iter.device(0)
                ));
            }
        };
        return pointwise(iter, op, None);
    }
    let name = format!("{op:?}");
    let compute = match op {
        Binary::Eq | Binary::Ne | Binary::Lt | Binary::Le | Binary::Gt | Binary::Ge => {
            Elem::comparison(
                iter.common_device(),
                iter.common_dtype(),
                &name,
                matches!(op, Binary::Eq | Binary::Ne),
            )?
        }
        _ => Elem::computed(iter.common_dtype(), &name)?,
    };
    elementwise(iter, compute, op, &[])
}

// The MPS scalar-alpha kernel rounds the product before the addition.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Scaled(Elem);

impl Operation for Scaled {
    fn expand(
        &self,
        scope: &cubecl::ir::Scope,
        x: &[super::loops::V],
    ) -> smallvec::SmallVec<[super::loops::V; 2]> {
        use super::loops::{T, round_to_storage};
        let product = mul::expand::<T>(scope, x[1], x[2]);
        let rounded = round_to_storage::expand(scope, product, self.0);
        smallvec::smallvec![add::expand::<T>(scope, x[0], rounded)]
    }
}

/// `a + alpha * b`. For `sub`, `alpha` is negated.
pub(crate) fn add_kernel(iter: &TensorIterator, alpha: Scalar) -> Result<()> {
    // The shape function has looked at the type of the output, which can be another one here. CUDA
    // converts `alpha` to the type of the sum then.
    if !iter.common_device().is_cuda() {
        alpha_check(iter.common_dtype(), alpha)?;
    }
    if iter.common_dtype().is_complex_type() && !alpha.equal(1.0) && !alpha.equal(-1.0) {
        return super::complex::pointwise(iter, super::complex::Op::Scaled, Some(alpha));
    }
    if alpha.equal(1.0) {
        binary_kernel(iter, Binary::Add)
    } else if alpha.equal(-1.0) {
        binary_kernel(iter, Binary::Sub)
    } else {
        let compute = Elem::computed(iter.common_dtype(), "add")?;
        let alpha = checked(alpha, iter.common_dtype())?;
        if iter.common_device().is_mps() && compute != compute.opmath() {
            return elementwise(iter, compute, Scaled(compute), &[alpha]);
        }
        elementwise(iter, compute, Binary::AddScaled, &[alpha])
    }
}

pub(crate) fn real_binary_kernel(iter: &TensorIterator, op: RealBinary) -> Result<()> {
    use super::complex::{Op, pointwise};
    if iter.common_dtype().is_complex_type() {
        let operation = match op {
            RealBinary::Div => Op::Div,
            RealBinary::TanhBackward => Op::TanhBackward,
            RealBinary::SigmoidBackward => Op::SigmoidBackward,
            _ => {
                return Err(torch2rust_c10::torch_error!(
                    NotImplemented,
                    "{op:?} for complex on {}",
                    iter.device(0)
                ));
            }
        };
        return pointwise(iter, operation, None);
    }
    let compute = Elem::real(iter.common_dtype(), &format!("{op:?}"))?;
    elementwise(iter, compute, op, &[])
}

pub(crate) fn div_mode_kernel(iter: &TensorIterator, mode: RoundingMode) -> Result<()> {
    let compute = Elem::computed(iter.common_dtype(), "div")?;
    if iter.common_device().is_cuda() && !compute.is_float() && mode != RoundingMode::True {
        let is_floor = mode == RoundingMode::Floor;
        let op = if is_floor { IntBinary::DivFloorCuda } else { IntBinary::DivTruncCuda };
        return elementwise(iter, compute, op, &[]);
    }
    match (mode, compute.is_float()) {
        (RoundingMode::True, _) => real_binary_kernel(iter, RealBinary::Div),
        (RoundingMode::Floor, true) => elementwise(iter, compute, RealBinary::DivFloor, &[]),
        (RoundingMode::Trunc, true) => elementwise(iter, compute, RealBinary::DivTrunc, &[]),
        (RoundingMode::Floor, false) => elementwise(iter, compute, IntBinary::DivFloor, &[]),
        (RoundingMode::Trunc, false) => elementwise(iter, compute, IntBinary::DivTrunc, &[]),
    }
}

pub(crate) fn pow_kernel(iter: &TensorIterator) -> Result<()> {
    torch2rust_c10::torch_check_not_implemented!(
        !(iter.common_device().is_cuda() && iter.common_dtype() == torch2rust_c10::ScalarType::Bool),
        "pow_cuda not implemented for Bool"
    );
    if iter.common_dtype().is_complex_type() {
        return super::complex::pointwise(iter, super::complex::Op::Pow, None);
    }
    let compute = Elem::computed(iter.common_dtype(), "pow")?;
    if compute.is_float() {
        elementwise(iter, compute, RealBinary::Pow, &[])
    } else {
        elementwise(iter, compute, IntBinary::Pow, &[])
    }
}

pub(crate) fn pow_scalar_kernel(iter: &TensorIterator, exponent: Scalar) -> Result<()> {
    use super::unary_ops::Real;
    if iter.common_dtype().is_complex_type() {
        use super::complex::{Op, pointwise};
        if exponent.equal(2.0) {
            return pointwise(iter, Op::Square, None);
        }
        return pointwise(iter, Op::Pow, Some(exponent));
    }
    let compute = Elem::computed(iter.common_dtype(), "pow")?;
    if !compute.is_float() {
        let exponent = checked(exponent, iter.common_dtype())?;
        return elementwise(iter, compute, IntBinary::Pow, &[exponent]);
    }
    let fixed = |op| elementwise(iter, compute, op, &[]);
    match f64::from_scalar(exponent) {
        2.0 => fixed(FixedPower::Square),
        3.0 => fixed(FixedPower::Cube),
        -2.0 => fixed(FixedPower::InverseSquare),
        0.5 => elementwise(iter, compute, Real::Sqrt, &[]),
        -0.5 => elementwise(iter, compute, Real::Rsqrt, &[]),
        -1.0 => elementwise(iter, compute, Real::Reciprocal, &[]),
        _ => elementwise(iter, compute, RealBinary::Pow, &[exponent]),
    }
}

/// `pow.Scalar_out`. The base stays a number on the CPU, because the GPU may lack its type.
pub(crate) fn pow_scalar_out(base: Scalar, exponent: &Tensor, out: &Tensor) -> Result<()> {
    if base.equal(1.0) {
        ops::fill__scalar::call(out, Scalar::Long(1))?;
    } else {
        ops::pow_tensor_tensor_out::call(&wrapped_scalar_tensor(base)?, exponent, out)?;
    }
    Ok(())
}
