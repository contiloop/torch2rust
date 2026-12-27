// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/Activation.mm
//   replaced aten/src/ATen/native/mps/operations/ActivationKernel.mm
//   partial aten/src/ATen/native/mps/operations/LossOps.mm (missing: binary_cross_entropy, huber_loss, smooth_l1_loss)
//   replaced aten/src/ATen/native/mps/kernels/Activation.h
//   replaced aten/src/ATen/native/mps/kernels/ActivationKernel.metal
//   replaced aten/src/ATen/native/cuda/Activation.cpp
//   replaced aten/src/ATen/native/cuda/Activation.h
//   replaced aten/src/ATen/native/cuda/ActivationEluKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationGluKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationHardshrinkKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationHardsigmoidKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationHardswishKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationHardtanhKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationMishKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationPreluKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationSoftplusKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationSoftshrinkKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationGeluKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationLeakyReluKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationLogSigmoidKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationSiluKernel.cu
//   replaced aten/src/ATen/native/cuda/ActivationThresholdKernel.cu

//! Activation functions, the squared loss, and their derivatives.

use super::elem::{Elem, is_nan};
use super::loops::{Operation, T, V, elementwise, operations};
use super::unary_ops::sigmoid;
use cubecl::ir::Scope;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, SQRT_2};
use torch2rust_aten::TensorIterator;
use torch2rust_aten::native::activation::GeluType;
use torch2rust_c10::{Result, Scalar};

operations! {
    Activation {
        Glu => glu(x, gate),
        HardSigmoid => hard_sigmoid(x),
        HardSigmoidBackward => hard_sigmoid_backward(grad, x),
        Softplus => softplus(x, beta, threshold),
        SoftplusBackward => softplus_backward(grad, x, beta, threshold),
        Softshrink => softshrink(x, limit),
        Mish => mish(x),
        Elu => elu(x, alpha, scale, input_scale),
        EluBackward => elu_backward(grad, x, alpha, scale, input_scale),
        EluBackwardResult => elu_backward_result(grad, y, alpha, scale, input_scale),
        Hardshrink => hardshrink(x, limit),
        HardshrinkBackward => hardshrink_backward(grad, x, limit),
        Gelu => gelu(x),
        GeluDouble => gelu_double(x, scale),
        GeluBackwardDouble => gelu_backward_double(grad, x, scale),
        GeluTanhDouble => gelu_tanh_double(x, beta, kappa),
        GeluTanhBackwardDouble => gelu_tanh_backward_double(grad, x, beta, kappa),
        GeluTanh => gelu_tanh(x),
        GeluBackward => gelu_backward(grad, x),
        GeluTanhBackward => gelu_tanh_backward(grad, x),
        LeakyRelu => leaky_relu(x, slope),
        LeakyReluBackward => leaky_relu_backward(x, grad, slope),
        LogSigmoid => log_sigmoid_cuda(x),
        LogSigmoidBackwardCuda => log_sigmoid_backward_cuda(x, grad),
        LogSigmoidBackward => log_sigmoid_backward(x, rest, grad),
        MseLossBackward => mse_loss_backward(x, target, grad, norm),
        Silu => silu(x),
        SiluBackward => silu_backward(grad, x),
    }
}

operations! {
    Threshold {
        Forward => threshold(x, level, value),
        Backward => threshold_backward(x, grad, threshold),
    }
}

// CubeCL's erf polynomial has an absolute error around 1e-7 even for doubles.
// Integrating the normal density gives Φ(x) = 1/2 + φ(x) x (1 + x²/3 + x⁴/15 + ...).
// For |x| <= 8, the term ratio after 96 terms is at most 64/195.
// Outside this interval the omitted tail is below 7e-16.
#[cube]
fn normal_cdf_double<F: Float>(x: F, density: F) -> F {
    let one = F::from_int(1);
    let half = F::new(0.5_f32);
    let mut result = select(x > F::from_int(0), one, F::from_int(0));
    if x.abs() <= F::from_int(8) {
        let mut sum = one;
        for i in 0..96u32 {
            sum = one + x * x * sum / F::cast_from(193u32 - 2u32 * i);
        }
        result = half + density * x * sum;
    }
    select(is_nan::<F>(x), x, result)
}

#[cube]
fn gelu_double<F: Float>(x: F, scale: F) -> F {
    let density = scale * (F::new(-0.5_f32) * x * x).exp();
    x * normal_cdf_double::<F>(x, density)
}

#[cube]
fn gelu_backward_double<F: Float>(grad: F, x: F, scale: F) -> F {
    let density = scale * (F::new(-0.5_f32) * x * x).exp();
    grad * (normal_cdf_double::<F>(x, density) + x * density)
}

#[cube]
fn gelu_tanh_double<F: Float>(x: F, beta: F, kappa: F) -> F {
    let y = (beta * (x + kappa * (x * x * x))).tanh();
    F::new(0.5_f32) * x * (F::from_int(1) + y)
}

#[cube]
fn gelu_tanh_backward_double<F: Float>(grad: F, x: F, beta: F, kappa: F) -> F {
    let one = F::from_int(1);
    let y = (beta * (x + kappa * (x * x * x))).tanh();
    let slope = beta * (one + F::from_int(3) * kappa * x * x);
    grad * F::new(0.5_f32) * (one + y + x * (one - y * y) * slope)
}

/// The normal distribution up to `x`.
#[cube]
fn normal_cdf<F: Float>(x: F) -> F {
    F::new(0.5_f32) * (F::new(1.0_f32) + (x * F::new(FRAC_1_SQRT_2)).erf())
}

#[cube]
fn gelu<F: Float>(x: F) -> F {
    x * normal_cdf::<F>(x)
}

#[cube]
pub(super) fn gelu_backward<F: Float>(grad: F, x: F) -> F {
    let scale = F::new(FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * 0.5);
    let density = scale * (F::new(-0.5_f32) * x * x).exp();
    grad * (normal_cdf::<F>(x) + x * density)
}

/// What the approximation takes the hyperbolic tangent of.
#[cube]
fn gelu_inner<F: Float>(x: F) -> F {
    F::new(SQRT_2 * FRAC_2_SQRT_PI * 0.5) * (x + F::new(0.044715_f32) * x * x * x)
}

#[cube]
fn gelu_tanh<F: Float>(x: F) -> F {
    F::new(0.5_f32) * x * (F::new(1.0_f32) + gelu_inner::<F>(x).tanh())
}

#[cube]
fn gelu_tanh_backward<F: Float>(grad: F, x: F) -> F {
    let one = F::new(1.0_f32);
    let tanh = gelu_inner::<F>(x).tanh();
    let slope = F::new(SQRT_2 * FRAC_2_SQRT_PI * 0.5) * (one + F::new(3.0 * 0.044715_f32) * x * x);
    let left = F::new(0.5_f32) * (one + tanh);
    grad * (left + F::new(0.5_f32) * x * (one - tanh * tanh) * slope)
}

#[cube]
fn leaky_relu<F: Float>(x: F, slope: F) -> F {
    select(x > F::new(0.0_f32), x, x * slope)
}

#[cube]
fn leaky_relu_backward<F: Float>(x: F, grad: F, slope: F) -> F {
    select(x > F::new(0.0_f32), grad, grad * slope)
}

#[cube]
fn silu<F: Float>(x: F) -> F {
    x * sigmoid::<F>(x)
}

#[cube]
fn silu_backward<F: Float>(grad: F, x: F) -> F {
    let y = sigmoid::<F>(x);
    grad * y * (F::new(1.0_f32) + x * (F::new(1.0_f32) - y))
}

/// `rest` is `exp(-|x|)`, which the forward kernel has computed.
#[cube]
fn log_sigmoid_backward<F: Float>(x: F, rest: F, grad: F) -> F {
    let one = F::new(1.0_f32);
    let part = rest / (one + rest);
    grad * select(x < F::new(0.0_f32), one - part, part)
}

#[cube]
fn mse_loss_backward<F: Float>(x: F, target: F, grad: F, norm: F) -> F {
    norm * (x - target) * grad
}

#[cube]
pub(super) fn threshold_backward<E: Numeric>(x: E, grad: E, threshold: E) -> E {
    select(x <= threshold, E::from_int(0), grad)
}

/// Returns the logarithm of `sigmoid`, and `exp(-|x|)` for the backward kernel.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LogSigmoid;

#[cube]
fn decay<F: Float>(x: F) -> F {
    (-x.abs()).exp()
}

#[cube]
fn log_sigmoid<F: Float>(x: F, rest: F) -> F {
    clamp_max(x, F::new(0.0_f32)) - rest.log1p()
}

// CUDA leaves the auxiliary buffer untouched, including in the out variant.
#[cube]
fn log_sigmoid_cuda<F: Float>(x: F) -> F {
    log_sigmoid::<F>(x, decay::<F>(x))
}

#[cube]
fn log_sigmoid_backward_cuda<F: Float>(x: F, grad: F) -> F {
    log_sigmoid_backward::<F>(x, decay::<F>(x), grad)
}

impl Operation for LogSigmoid {
    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        let rest = decay::expand::<T>(scope, x[0]);
        smallvec![log_sigmoid::expand::<T>(scope, x[0], rest), rest]
    }
}

// MPS forms the two constants in the input dtype, then evaluates in float32.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ReducedGelu(bool);

#[cube]
fn reduced_gelu<F: Float>(grad: F, x: F, root: F, scale: F, #[comptime] backward: bool) -> F {
    let cdf = F::new(0.5_f32) * (F::new(1.0_f32) + (x * root).erf());
    if backward { grad * (cdf + x * (scale * (F::new(-0.5_f32) * x * x).exp())) } else { x * cdf }
}

impl Operation for ReducedGelu {
    fn expand(&self, scope: &Scope, x: &[V]) -> SmallVec<[V; 2]> {
        let i = usize::from(self.0);
        smallvec![reduced_gelu::expand::<T>(scope, x[0], x[i], x[i + 1], x[i + 2], self.0)]
    }
}

pub(crate) fn activation_kernel(
    iter: &TensorIterator,
    op: Activation,
    constants: &[Scalar],
) -> Result<()> {
    let op = if op == Activation::LogSigmoidBackward && iter.common_device().is_cuda() {
        Activation::LogSigmoidBackwardCuda
    } else {
        op
    };
    if op == Activation::Silu && iter.common_dtype().is_complex_type() {
        return super::complex::pointwise(iter, super::complex::Op::Silu, None);
    }
    let compute = Elem::real(iter.common_dtype(), &format!("{op:?}"))?;
    if compute == Elem::F64 {
        use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, SQRT_2};
        let scale = FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * 0.5;
        let tanh = [(SQRT_2 * FRAC_2_SQRT_PI * 0.5).into(), 0.044715.into()];
        let (wide, values): (_, &[Scalar]) = match op {
            Activation::Gelu => (Activation::GeluDouble, &[scale.into()]),
            Activation::GeluBackward => (Activation::GeluBackwardDouble, &[scale.into()]),
            Activation::GeluTanh => (Activation::GeluTanhDouble, &tanh),
            Activation::GeluTanhBackward => (Activation::GeluTanhBackwardDouble, &tanh),
            _ => return elementwise(iter, compute, op, constants),
        };
        return elementwise(iter, compute, wide, values);
    }
    if iter.common_device().is_mps()
        && compute != compute.opmath()
        && matches!(op, Activation::Gelu | Activation::GeluBackward)
    {
        let rounded = |x: f32| super::elem::checked(x.into(), iter.common_dtype());
        let values = [rounded(FRAC_1_SQRT_2)?, rounded(FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * 0.5)?];
        return elementwise(iter, compute, ReducedGelu(op == Activation::GeluBackward), &values);
    }
    elementwise(iter, compute, op, constants)
}

pub(crate) fn gelu_kernel(iter: &TensorIterator, approximate: &str) -> Result<()> {
    let op = match GeluType::parse(approximate)? {
        GeluType::None => Activation::Gelu,
        GeluType::Tanh => Activation::GeluTanh,
    };
    activation_kernel(iter, op, &[])
}

pub(crate) fn gelu_backward_kernel(iter: &TensorIterator, approximate: &str) -> Result<()> {
    let op = match GeluType::parse(approximate)? {
        GeluType::None => Activation::GeluBackward,
        GeluType::Tanh => Activation::GeluTanhBackward,
    };
    activation_kernel(iter, op, &[])
}

pub(crate) fn threshold_backward_kernel(iter: &TensorIterator, threshold: Scalar) -> Result<()> {
    let compute = Elem::computed(iter.common_dtype(), "threshold")?;
    elementwise(iter, compute, Threshold::Backward, &[threshold])
}

pub(crate) fn log_sigmoid_kernel(iter: &TensorIterator) -> Result<()> {
    if iter.common_device().is_cuda() {
        return activation_kernel(iter, Activation::LogSigmoid, &[]);
    }
    elementwise(iter, Elem::real(iter.common_dtype(), "log_sigmoid")?, LogSigmoid, &[])
}

#[cube]
fn threshold<E: Numeric>(x: E, level: E, value: E) -> E {
    select(x <= level, value, x)
}

#[cube]
fn hardshrink<F: Float>(x: F, limit: F) -> F {
    select(x.abs() <= limit, F::from_int(0), x)
}

#[cube]
fn hardshrink_backward<F: Float>(grad: F, x: F, limit: F) -> F {
    select(x.abs() <= limit, F::from_int(0), grad)
}

#[cube]
fn elu<F: Float>(x: F, alpha: F, scale: F, input_scale: F) -> F {
    select(x > F::from_int(0), x, alpha * (x * input_scale).exp_m1()) * scale
}

#[cube]
fn elu_backward<F: Float>(grad: F, x: F, alpha: F, scale: F, input_scale: F) -> F {
    let negative = alpha * input_scale * (x * input_scale).exp();
    grad * scale * select(x > F::from_int(0), F::from_int(1), negative)
}

#[cube]
fn elu_backward_result<F: Float>(grad: F, y: F, alpha: F, scale: F, input_scale: F) -> F {
    grad * select(y > F::from_int(0), scale, (y + alpha * scale) * input_scale)
}

pub(crate) fn threshold_kernel(iter: &TensorIterator, level: Scalar, value: Scalar) -> Result<()> {
    let compute = Elem::computed(iter.common_dtype(), "threshold")?;
    elementwise(iter, compute, Threshold::Forward, &[level, value])
}

#[cube]
fn glu<F: Float>(a: F, b: F) -> F {
    a * sigmoid::<F>(b)
}

#[cube]
fn hard_sigmoid<F: Float>(x: F) -> F {
    let six = F::from_int(6);
    let shifted = x + F::from_int(3);
    select(
        shifted <= F::from_int(0),
        F::from_int(0),
        select(shifted >= six, F::from_int(1), shifted / six),
    )
}

#[cube]
fn hard_sigmoid_backward<F: Float>(grad: F, x: F) -> F {
    select(x.abs() < F::from_int(3), grad / F::from_int(6), F::from_int(0))
}

#[cube]
fn softplus<F: Float>(x: F, beta: F, threshold: F) -> F {
    let z = x * beta;
    select(z > threshold, x, z.exp().log1p() / beta)
}

#[cube]
fn softplus_backward<F: Float>(grad: F, x: F, beta: F, threshold: F) -> F {
    let z = x * beta;
    let e = z.exp();
    select(z > threshold, grad, grad * e / (e + F::from_int(1)))
}

#[cube]
fn softshrink<F: Float>(x: F, limit: F) -> F {
    select(x.abs() <= limit, F::from_int(0), select(x > limit, x - limit, x + limit))
}

#[cube]
fn mish<F: Float>(x: F) -> F {
    x * x.exp().log1p().tanh()
}
