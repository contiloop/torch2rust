// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/BinaryOps.mm
//   replaced aten/src/ATen/native/mps/operations/BinaryKernel.h
//   partial aten/src/ATen/native/mps/operations/BinaryKernel.mm (missing: complex, copysign, igamma, logaddexp, nextafter, polar, xlogy, zeta)
//   partial aten/src/ATen/native/mps/kernels/BinaryKernel.metal (missing: copysign, igamma, logaddexp, nextafter, polar, xlogy, zeta)
//   replaced aten/src/ATen/native/cuda/BinaryDivFloorKernel.cu
//   replaced aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu
//   replaced aten/src/ATen/native/cuda/BinaryDivTruncKernel.cu
//   replaced aten/src/ATen/native/cuda/BinaryInternal.h
//   replaced aten/src/ATen/native/cuda/BinaryLogicalOpsKernels.cu
//   replaced aten/src/ATen/native/cuda/BinaryBitwiseOpsKernels.cu
//   replaced aten/src/ATen/native/cuda/BinaryShiftOpsKernels.cu
//   replaced aten/src/ATen/native/mps/operations/BitwiseOps.mm
//   partial aten/src/ATen/native/cuda/BinaryMiscBackwardOpsKernels.cu (missing: logit_backward)
//   partial aten/src/ATen/native/cuda/BinaryMiscOpsKernels.cu (missing: huber_loss, ldexp, smooth_l1_loss, xlog1py, xlogy)
//   replaced aten/src/ATen/native/cuda/BinaryRemainderKernel.cu
//   replaced aten/src/ATen/native/cuda/BinaryMulKernel.cu
//   replaced aten/src/ATen/native/cuda/CompareEQKernel.cu
//   replaced aten/src/ATen/native/cuda/CompareKernels.cu
//   replaced aten/src/ATen/native/cuda/MaxMinElementwiseKernel.cu
//   replaced aten/src/ATen/native/cuda/GcdLcmKernel.cu
//   replaced aten/src/ATen/native/cuda/StepKernel.cu
//   replaced aten/src/ATen/native/cuda/BinaryGeometricKernels.cu
//   replaced aten/src/ATen/native/cuda/Pow.cuh
//   replaced aten/src/ATen/native/cuda/PowKernel.cu

//   replaced aten/src/ATen/native/cuda/chebyshev_polynomial_t.cu
//   replaced aten/src/ATen/native/cuda/chebyshev_polynomial_u.cu
//   replaced aten/src/ATen/native/cuda/chebyshev_polynomial_v.cu
//   replaced aten/src/ATen/native/cuda/chebyshev_polynomial_w.cu
//   replaced aten/src/ATen/native/cuda/hermite_polynomial_h.cu
//   replaced aten/src/ATen/native/cuda/hermite_polynomial_he.cu
//   replaced aten/src/ATen/native/cuda/laguerre_polynomial_l.cu
//   replaced aten/src/ATen/native/cuda/legendre_polynomial_p.cu
//   replaced aten/src/ATen/native/cuda/shifted_chebyshev_polynomial_t.cu
//   replaced aten/src/ATen/native/cuda/shifted_chebyshev_polynomial_u.cu
//   replaced aten/src/ATen/native/cuda/shifted_chebyshev_polynomial_v.cu
//   replaced aten/src/ATen/native/cuda/shifted_chebyshev_polynomial_w.cu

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
        LogicalXor => logical_xor(a,b),
        LogicalOr => logical_or(a, b),
        Fmax => fmax(a,b),
        Fmin => fmin(a,b),
        Heaviside => heaviside(a,b),
        Maximum => maximum(a, b),
        Minimum => minimum(a, b),
    }
}

operations! {
    RealBinary {
        CopySign => copysign(a,b),
        CopySign64 => copysign64(a,b),
        NextAfter => nextafter(a,b),
        NextAfter64 => nextafter64(a,b),
        NextHalf => next_half(a,b),
        NextBfloat => next_bfloat(a,b),
        LogAddExp => logaddexp(a,b),
        LogAddExp2 => logaddexp2(a,b),
        Xlogy => xlogy(a,b),
        Xlog1py => xlog1py(a,b),
        LogitBackward => logit_backward(a,b,eps),
        Atan2 => atan2(a,b),
        Hypot => hypot(a,b),
        Div => div(a, b),
        Fmod => fmod(a,b),
        Remainder => remainder(a,b),
        MetalFloor => metal_floor(a,b),
        MetalRemainder => metal_remainder(a,b),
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
        Gcd => gcd(a,b),
        Lcm => lcm(a,b),
        BoolRemainder => bool_remainder(a,b),
        Fmod => int_fmod(a,b),
        Remainder => int_remainder(a,b),
        MetalFloor => metal_int_floor(a,b),
        MetalLongFloor => metal_long_floor(a,b),
        MetalTrunc => metal_int_trunc(a,b),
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
        CubeHalfCuda => cube_half_cuda(x),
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

// c10/metal/utils.h uses the rounded quotient even for infinite divisors.
#[cube]
fn metal_floor<F: Float>(a: F, b: F) -> F {
    (a / b).floor()
}

#[cube]
fn metal_remainder<F: Float>(a: F, b: F) -> F {
    a - b * metal_floor::<F>(a, b)
}

// Metal's 8/16/32-bit division by zero gives minus the sign of the
// dividend. Its 64-bit helper gives zero before the floor correction.
#[cube]
fn metal_int_trunc<I: Int>(a: I, b: I) -> I {
    let z = I::from_int(0);
    select(b == z, I::cast_from(a < z) - I::cast_from(a > z), int_div_trunc::<I>(a, b))
}

#[cube]
fn metal_int_floor<I: Int>(a: I, b: I) -> I {
    let z = I::from_int(0);
    select(b == z, z - I::cast_from(a > z), int_div_floor::<I>(a, b))
}

#[cube]
fn metal_long_floor<I: Int>(a: I, b: I) -> I {
    let z = I::from_int(0);
    select(b == z, z - I::cast_from(a < z), int_div_floor::<I>(a, b))
}

#[cube]
fn fmod<F: Float>(a: F, b: F) -> F {
    a % b
}

#[cube]
fn remainder<F: Float>(a: F, b: F) -> F {
    let r = a % b;
    let z = F::new(0.0_f32);
    select((r < z && b > z) || (r > z && b < z), r + b, r)
}

#[cube]
fn bool_remainder<I: Int>(_a: I, _b: I) -> I {
    I::from_int(0)
}

#[cube]
fn int_fmod<I: Int>(a: I, b: I) -> I {
    a - int_div_trunc::<I>(a, b) * b
}

#[cube]
fn int_remainder<I: Int>(a: I, b: I) -> I {
    let r = int_fmod::<I>(a, b);
    let z = I::from_int(0);
    select((r < z && b > z) || (r > z && b < z), r + b, r)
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

// PowKernel.cu multiplies in Half. The rounded square also enters rsqrt's backward pass.
#[cube]
fn cube_half_cuda<F: Float>(x: F) -> F {
    F::cast_from(torch2rust_c10::f16::cast_from(x * x)) * x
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
            Binary::LogicalXor => Op::LogicalXor,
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
        Binary::Fmin | Binary::Fmax if iter.device(0).is_mps() => division_type(iter, &name)?,

        Binary::LogicalXor
        | Binary::Eq
        | Binary::Ne
        | Binary::Lt
        | Binary::Le
        | Binary::Gt
        | Binary::Ge => Elem::comparison(
            iter.common_device(),
            iter.common_dtype(),
            &name,
            matches!(op, Binary::Eq | Binary::Ne),
        )?,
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
    if iter.device(0).is_mps() && op == RealBinary::Hypot && !iter.common_dtype().is_floating_type()
    {
        return Err(torch2rust_c10::torch_error!(
            Runtime,
            "hypot is not supported for {} on mps",
            iter.common_dtype()
        ));
    }
    let compute = Elem::real(iter.common_dtype(), &format!("{op:?}"))?;
    elementwise(iter, compute, op, &[])
}

fn division_type(iter: &TensorIterator, name: &str) -> Result<Elem> {
    let dtype = iter.common_dtype();
    if iter.device(0).is_mps() && (dtype.is_complex_type() || dtype.is_barebones_unsigned_type()) {
        return Err(torch2rust_c10::torch_error!(
            Runtime,
            "{name} is not supported for {dtype} on mps"
        ));
    }
    if iter.device(0).is_cuda() && dtype == torch2rust_c10::ScalarType::Bool {
        return Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "{name} is not supported for bool on cuda"
        ));
    }
    Elem::computed(dtype, name)
}

pub(crate) fn remainder_kernel(iter: &TensorIterator, floor: bool) -> Result<()> {
    let compute = division_type(iter, if floor { "remainder" } else { "fmod" })?;
    if compute == Elem::Bool {
        return elementwise(iter, compute, IntBinary::BoolRemainder, &[]);
    }
    if compute.is_float() {
        elementwise(
            iter,
            compute,
            if !floor {
                RealBinary::Fmod
            } else if iter.device(0).is_mps() {
                RealBinary::MetalRemainder
            } else {
                RealBinary::Remainder
            },
            &[],
        )
    } else {
        elementwise(iter, compute, if floor { IntBinary::Remainder } else { IntBinary::Fmod }, &[])
    }
}

pub(crate) fn div_mode_kernel(iter: &TensorIterator, mode: RoundingMode) -> Result<()> {
    if mode == RoundingMode::True {
        return real_binary_kernel(iter, RealBinary::Div);
    }
    let compute = division_type(iter, "div")?;
    if iter.device(0).is_mps() {
        match (mode, compute) {
            (RoundingMode::Floor, c) if c.is_float() => {
                return elementwise(iter, compute, RealBinary::MetalFloor, &[]);
            }
            (RoundingMode::Floor, Elem::I64) => {
                return elementwise(iter, compute, IntBinary::MetalLongFloor, &[]);
            }
            (RoundingMode::Floor, _) => {
                return elementwise(iter, compute, IntBinary::MetalFloor, &[]);
            }
            (RoundingMode::Trunc, c) if !c.is_float() && c != Elem::I64 => {
                return elementwise(iter, compute, IntBinary::MetalTrunc, &[]);
            }
            _ => {}
        }
    }
    match (mode, compute.is_float()) {
        (RoundingMode::True, _) => real_binary_kernel(iter, RealBinary::Div),
        (RoundingMode::Floor, true) => elementwise(iter, compute, RealBinary::DivFloor, &[]),
        (RoundingMode::Trunc, true) => elementwise(iter, compute, RealBinary::DivTrunc, &[]),
        (RoundingMode::Floor, false) => elementwise(iter, compute, IntBinary::DivFloorCuda, &[]),
        (RoundingMode::Trunc, false) => {
            let op = if iter.device(0).is_cuda() {
                IntBinary::DivTruncCuda
            } else {
                IntBinary::DivTrunc
            };
            elementwise(iter, compute, op, &[])
        }
    }
}

pub(crate) fn pow_kernel(iter: &TensorIterator) -> Result<()> {
    torch2rust_c10::torch_check_not_implemented!(
        !(iter.common_device().is_cuda()
            && iter.common_dtype() == torch2rust_c10::ScalarType::Bool),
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
        3.0 if compute == Elem::F16 && iter.device(0).is_cuda() => fixed(FixedPower::CubeHalfCuda),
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

#[cube]
fn logical_xor<E: Numeric>(a: E, b: E) -> E {
    let zero = E::from_int(0);
    E::cast_from((a != zero && b == zero) || (a == zero && b != zero))
}

operations! {
    Bits {
        BoolLeft => bool_left(a,b),
        And => bit_and(a,b),
        Or => bit_or(a,b),
        Xor => bit_xor(a,b),
        Not => bit_not(a),
        InvertBool => invert_bool(a),
        LeftShift => left_shift(a,b,width,mask),
        RightShift => right_shift(a,b,width,mask),
    }
}

#[cube]
fn bit_and<I: Int>(a: I, b: I) -> I {
    a & b
}
#[cube]
fn bit_or<I: Int>(a: I, b: I) -> I {
    a | b
}
#[cube]
fn bit_xor<I: Int>(a: I, b: I) -> I {
    a ^ b
}
#[cube]
fn bit_not<I: Int>(a: I) -> I {
    a ^ I::from_int(-1)
}
#[cube]
fn invert_bool<I: Int>(a: I) -> I {
    I::cast_from(a == I::from_int(0))
}

#[cube]
fn left_shift<I: Int>(a: I, b: I, width: I, mask: I) -> I {
    let shift = b & mask;
    let z = I::from_int(0);
    let valid = shift >= z && shift < width;
    select(valid, a << select(valid, shift, z), z)
}

#[cube]
fn right_shift<I: Int>(a: I, b: I, width: I, mask: I) -> I {
    let shift = b & mask;
    let z = I::from_int(0);
    let valid = shift >= z && shift < width;
    select(valid, a >> select(valid, shift, z), select(a < z, I::from_int(-1), z))
}

pub(crate) fn bits(iter: &TensorIterator, op: Bits) -> Result<()> {
    let dtype = iter.common_dtype();
    let mps = iter.device(0).is_mps();
    let shift = matches!(op, Bits::LeftShift | Bits::RightShift);
    if mps
        && (!dtype.is_integral_type(true)
            || (op == Bits::Not && dtype.is_barebones_unsigned_type()))
    {
        return Err(torch2rust_c10::torch_error!(
            Runtime,
            "{op:?} does not support {dtype} on mps"
        ));
    }
    let elem =
        if mps { Elem::stored(dtype, "bitwise")? } else { Elem::computed(dtype, "bitwise")? };
    if elem.is_float() || (!mps && elem == Elem::Bool && shift) {
        return Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "{op:?} does not support {dtype} on {}",
            iter.device(0)
        ));
    }
    if elem == Elem::Bool && op == Bits::LeftShift {
        return elementwise(iter, elem, Bits::BoolLeft, &[]);
    }
    if shift {
        let width = (elem.nbytes() * 8) as i64;
        // Metal promotes smaller integers to 32 bits before masking the shift.
        let mask = if mps { width.max(32) - 1 } else { -1 };
        return elementwise(iter, elem, op, &[width.into(), mask.into()]);
    }
    let op = if elem == Elem::Bool && op == Bits::Not { Bits::InvertBool } else { op };
    elementwise(iter, elem, op, &[])
}

#[cube]
fn bool_left<I: Int>(a: I, _b: I) -> I {
    a
}

#[cube]
fn fmax<E: Numeric>(a: E, b: E) -> E {
    select(a > b || is_nan::<E>(b), a, b)
}
#[cube]
fn fmin<E: Numeric>(a: E, b: E) -> E {
    select(a < b || is_nan::<E>(b), a, b)
}
#[cube]
fn heaviside<E: Numeric>(a: E, b: E) -> E {
    let zero = E::from_int(0);
    select(a == zero, b, E::cast_from(a > zero))
}

#[cube]
fn atan2<F: Float>(a: F, b: F) -> F {
    a.atan2(b)
}

#[cube]
fn hypot<F: Float>(a: F, b: F) -> F {
    let x = a.abs();
    let y = b.abs();
    let high = select(x > y, x, y);
    let low = select(x > y, y, x);
    let ratio = low / high;
    let distance = high * (F::new(1.0_f32) + ratio * ratio).sqrt();
    let infinity = F::new(f32::INFINITY);
    select(
        x == infinity || y == infinity,
        infinity,
        select(x == F::new(0.0_f32) && y == F::new(0.0_f32), high, distance),
    )
}

operations! {
    Polynomial {
        ChebyshevT => special_chebyshev_polynomial_t(x,n,limit),
        ChebyshevU => special_chebyshev_polynomial_u(x,n,limit),
        ChebyshevV => special_chebyshev_polynomial_v(x,n,limit),
        ChebyshevW => special_chebyshev_polynomial_w(x,n,limit),
        HermiteH => special_hermite_polynomial_h(x,n,limit),
        HermiteHe => special_hermite_polynomial_he(x,n,limit),
        LaguerreL => special_laguerre_polynomial_l(x,n,limit),
        LegendreP => special_legendre_polynomial_p(x,n,limit),
        ShiftedChebyshevT => special_shifted_chebyshev_polynomial_t(x,n,limit),
        ShiftedChebyshevU => special_shifted_chebyshev_polynomial_u(x,n,limit),
        ShiftedChebyshevV => special_shifted_chebyshev_polynomial_v(x,n,limit),
        ShiftedChebyshevW => special_shifted_chebyshev_polynomial_w(x,n,limit),
    }
}

#[cube]
fn special_chebyshev_polynomial_t<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::ChebyshevT)
}
#[cube]
fn special_chebyshev_polynomial_u<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::ChebyshevU)
}
#[cube]
fn special_chebyshev_polynomial_v<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::ChebyshevV)
}
#[cube]
fn special_chebyshev_polynomial_w<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::ChebyshevW)
}
#[cube]
fn special_hermite_polynomial_h<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::HermiteH)
}
#[cube]
fn special_hermite_polynomial_he<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::HermiteHe)
}
#[cube]
fn special_laguerre_polynomial_l<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::LaguerreL)
}
#[cube]
fn special_legendre_polynomial_p<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::LegendreP)
}
#[cube]
fn special_shifted_chebyshev_polynomial_t<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::ShiftedChebyshevT)
}
#[cube]
fn special_shifted_chebyshev_polynomial_u<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::ShiftedChebyshevU)
}
#[cube]
fn special_shifted_chebyshev_polynomial_v<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::ShiftedChebyshevV)
}
#[cube]
fn special_shifted_chebyshev_polynomial_w<F: Float>(x: F, n: F, limit: F) -> F {
    polynomial::<F>(x, n, limit, Polynomial::ShiftedChebyshevW)
}
#[cube]
fn gcd<I: Int>(a: I, b: I) -> I {
    let z = I::from_int(0);
    let mut x = a;
    let mut y = b;
    while y != z {
        let r = int_fmod::<I>(x, y);
        x = y;
        y = r;
    }
    select(x < z, z - x, x)
}

#[cube]
fn lcm<I: Int>(a: I, b: I) -> I {
    let z = I::from_int(0);
    let value = int_div_trunc::<I>(a, gcd::<I>(a, b)) * b;
    select(value < z, z - value, value)
}

pub(crate) fn gcd_kernel(it: &TensorIterator, lcm: bool) -> Result<()> {
    let op = if lcm { IntBinary::Lcm } else { IntBinary::Gcd };
    if lcm && it.common_dtype().is_barebones_unsigned_type() {
        return Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "lcm for {} on {}",
            it.common_dtype(),
            it.device(0)
        ));
    }
    if !it.common_dtype().is_integral_type(false) {
        return Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "{op:?} for {} on {}",
            it.common_dtype(),
            it.device(0)
        ));
    }
    elementwise(it, division_type(it, "gcd")?, op, &[])
}

#[cube]
fn polynomial<F: Float>(x: F, order: F, limit: F, #[comptime] op: Polynomial) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let two = F::from_int(2);
    let x = if comptime!(matches!(
        op,
        Polynomial::ShiftedChebyshevT
            | Polynomial::ShiftedChebyshevU
            | Polynomial::ShiftedChebyshevV
            | Polynomial::ShiftedChebyshevW
    )) {
        two * x - one
    } else {
        x
    };
    let n = order.trunc();
    let hermite = comptime!(op == Polynomial::HermiteH || op == Polynomial::HermiteHe);
    let invalid = order.abs() >= F::new(f32::INFINITY) || is_nan::<F>(order) || n < zero;
    let overflow = if comptime!(hermite) { n > limit } else { is_nan::<F>(n) };
    let end = i64::cast_from(select(invalid || overflow, zero, n));
    let mut prev = one;
    let mut val = if comptime!(matches!(
        op,
        Polynomial::HermiteH | Polynomial::ChebyshevU | Polynomial::ShiftedChebyshevU
    )) {
        two * x
    } else if comptime!(op == Polynomial::ChebyshevV || op == Polynomial::ShiftedChebyshevV) {
        two * x - one
    } else if comptime!(op == Polynomial::ChebyshevW || op == Polynomial::ShiftedChebyshevW) {
        two * x + one
    } else if comptime!(op == Polynomial::LaguerreL) {
        one - x
    } else {
        x
    };
    let mut i = 1i64;
    while i < end {
        let k = F::cast_from(i);
        let next = if comptime!(op == Polynomial::HermiteH) {
            two * (x * val - k * prev)
        } else if comptime!(op == Polynomial::HermiteHe) {
            x * val - k * prev
        } else if comptime!(op == Polynomial::LaguerreL) {
            ((two * k + one - x) * val - k * prev) / (k + one)
        } else if comptime!(op == Polynomial::LegendreP) {
            ((two * k + one) * x * val - k * prev) / (k + one)
        } else {
            two * x * val - prev
        };
        prev = val;
        val = next;
        i += 1i64;
    }
    select(invalid, zero, select(overflow, F::new(f32::NAN), select(n == zero, one, val)))
}

pub(crate) fn polynomial_kernel(it: &TensorIterator, op: Polynomial) -> Result<()> {
    let mps = it.device(0).is_mps();
    let dtype = it.common_dtype();
    if (!mps || matches!(op, Polynomial::LaguerreL | Polynomial::LegendreP))
        && dtype.is_reduced_floating_type()
    {
        return Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "{op:?} for {dtype} on {}",
            it.device(0)
        ));
    }
    let elem = Elem::real(dtype, "polynomial")?;
    elementwise(it, elem, op, &[Scalar::Long(if elem == Elem::F64 { 512 } else { 128 })])
}

#[cube]
fn nextafter<F: Float>(a: F, b: F) -> F {
    let zero = F::from_int(0);
    let bits = u32::reinterpret(f32::cast_from(a));
    let one = u32::from_int(1);
    let up = (a < b && a > zero) || (a > b && a < zero);
    let changed = select(up, bits + one, bits - one);
    let tiny = F::cast_from(f32::reinterpret(one));
    let value =
        select(a == zero, select(b < zero, -tiny, tiny), F::cast_from(f32::reinterpret(changed)));
    select(is_nan::<F>(a) || is_nan::<F>(b), a + b, select(a == b, b, value))
}

#[cube]
fn nextafter64<F: Float>(a: F, b: F) -> F {
    let zero = F::from_int(0);
    let bits = u64::reinterpret(f64::cast_from(a));
    let one = u64::from_int(1);
    let up = (a < b && a > zero) || (a > b && a < zero);
    let changed = select(up, bits + one, bits - one);
    let tiny = F::cast_from(f64::reinterpret(one));
    let value =
        select(a == zero, select(b < zero, -tiny, tiny), F::cast_from(f64::reinterpret(changed)));
    select(is_nan::<F>(a) || is_nan::<F>(b), a + b, select(a == b, b, value))
}

#[cube]
fn next_half<F: Float>(a: F, b: F) -> F {
    let zero = F::from_int(0);
    let bits = u16::reinterpret(torch2rust_c10::f16::cast_from(a));
    let one = u16::from_int(1);
    let up = (a < b && a > zero) || (a > b && a < zero);
    let changed = select(up, bits + one, bits - one);
    let tiny = F::cast_from(torch2rust_c10::f16::reinterpret(one));
    let value = select(
        a == zero,
        select(b < zero, -tiny, tiny),
        F::cast_from(torch2rust_c10::f16::reinterpret(changed)),
    );
    select(is_nan::<F>(a) || is_nan::<F>(b), a + b, select(a == b, b, value))
}

#[cube]
fn next_bfloat<F: Float>(a: F, b: F) -> F {
    let zero = F::from_int(0);
    let bits = u16::reinterpret(torch2rust_c10::bf16::cast_from(a));
    let one = u16::from_int(1);
    let up = (a < b && a > zero) || (a > b && a < zero);
    let changed = select(up, bits + one, bits - one);
    let tiny = F::cast_from(torch2rust_c10::bf16::reinterpret(one));
    let value = select(
        a == zero,
        select(b < zero, -tiny, tiny),
        F::cast_from(torch2rust_c10::bf16::reinterpret(changed)),
    );
    select(is_nan::<F>(a) || is_nan::<F>(b), a + b, select(a == b, b, value))
}

#[cube]
fn copysign<F: Float>(a: F, b: F) -> F {
    select(i32::reinterpret(b) < 0, -a.abs(), a.abs())
}
#[cube]
fn copysign64<F: Float>(a: F, b: F) -> F {
    select(i64::reinterpret(b) < 0i64, -a.abs(), a.abs())
}

#[cube]
fn logaddexp<F: Float>(a: F, b: F) -> F {
    let high = select(a > b, a, b);
    let equal_inf = a == b && a.abs() == F::new(f32::INFINITY);
    select(equal_inf, a, high + (-(a - b).abs()).exp().log1p())
}

#[cube]
fn logaddexp2<F: Float>(a: F, b: F) -> F {
    let high = select(a > b, a, b);
    let ln2 = F::cast_from(core::f64::consts::LN_2);
    let equal_inf = a == b && a.abs() == F::new(f32::INFINITY);
    select(equal_inf, a, high + (-(a - b).abs() * ln2).exp().log1p() / ln2)
}

#[cube]
fn xlogy<F: Float>(a: F, b: F) -> F {
    let z = F::from_int(0);
    select(a == z && !is_nan::<F>(b), a, a * b.ln())
}
#[cube]
fn xlog1py<F: Float>(a: F, b: F) -> F {
    let z = F::from_int(0);
    select(a == z && !is_nan::<F>(b), a, a * b.log1p())
}
#[cube]
fn logit_backward<F: Float>(grad: F, x: F, eps: F) -> F {
    let z = F::from_int(0);
    let one = F::from_int(1);
    let lo = eps.max(z);
    let outside = select(eps < z, F::new(f32::NAN), z);
    select(x < lo || x > one - lo, outside, grad / (x * (one - x)))
}

pub(crate) fn logit_backward_kernel(it: &TensorIterator, eps: Option<f64>) -> Result<()> {
    let elem = Elem::real(it.common_dtype(), "logit_backward")?;
    elementwise(it, elem, RealBinary::LogitBackward, &[eps.unwrap_or(-1.).into()])
}
pub(crate) fn math_kernel(it: &TensorIterator, op: RealBinary) -> Result<()> {
    let dtype = it.common_dtype();
    if op == RealBinary::LogAddExp && dtype.is_complex_type() {
        return super::complex::pointwise(it, super::complex::Op::LogAddExp, None);
    }
    if it.common_device().is_mps() && !dtype.is_floating_type() {
        if op == RealBinary::NextAfter {
            return Err(torch2rust_c10::torch_error!(
                Type,
                "nextafter_mps not implemented for non-floating types"
            ));
        }
        return Err(torch2rust_c10::torch_error!(
            Runtime,
            "{op:?} does not support {dtype} on mps"
        ));
    }
    let elem = Elem::real(dtype, "binary")?;
    let operation = match (op, elem) {
        (RealBinary::CopySign, Elem::F64) => RealBinary::CopySign64,
        (RealBinary::NextAfter, Elem::F64) => RealBinary::NextAfter64,
        (RealBinary::NextAfter, Elem::F16) => RealBinary::NextHalf,
        (RealBinary::NextAfter, Elem::BF16) if it.device(0).is_mps() => RealBinary::NextAfter,
        (RealBinary::NextAfter, Elem::BF16) => RealBinary::NextBfloat,
        _ => op,
    };
    elementwise(it, elem, operation, &[])
}
