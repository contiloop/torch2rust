// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/Activation.cpp (missing: operators outside selection.rs)
//   ported  aten/src/ATen/native/cpu/Gelu.h

//! Activation functions and their gradients.

use super::loops::{binary_kernel, cpu_kernel_vec, grain, vectorized_for_each};
use crate::vec_op;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, SQRT_2};
use torch2rust_aten::native::activation::GeluType;
use torch2rust_aten::{TensorIterator, at_dispatch_integral_types, at_dispatch_opmath};
use torch2rust_c10::{Result, Scalar};

const GELU_BETA: f64 = SQRT_2 * FRAC_2_SQRT_PI * 0.5;
const GELU_KAPPA: f64 = 0.044715;

vec_op! {
    Gelu: long |[x]| {
        let twice_cdf = (x * V::constant(FRAC_1_SQRT_2)).erf() + V::one();
        x * V::constant(0.5) * twice_cdf
    };
    GeluTanh: long |[x]| {
        let inner = V::constant(GELU_BETA) * (V::constant(GELU_KAPPA) * (x * x * x) + x);
        V::constant(0.5) * x * (V::one() + inner.tanh())
    };
    GeluBackward: long |[grad, x]| {
        let cdf = V::constant(0.5) * ((x * V::constant(FRAC_1_SQRT_2)).erf() + V::one());
        let density = (x * x * V::constant(-0.5)).exp();
        let density = V::constant(FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * 0.5) * density;
        grad * x.mul_add(density, cdf)
    };
    GeluTanhBackward: long |[grad, x]| {
        let (beta, kappa, half) =
            (V::constant(GELU_BETA), V::constant(GELU_KAPPA), V::constant(0.5));
        let square = x * x;
        let tanh = (beta * (kappa * (square * x) + x)).tanh();
        let left = half * (V::one() + tanh);
        let inner = beta * (V::constant(3.0) * kappa * square + V::one());
        let right = half * x * tanh.neg_mul_add(tanh, V::one()) * inner;
        grad * (left + right)
    };
    Silu: long |[x]| x / ((-x).exp() + V::one());
    SiluBackward: long |[grad, x]| {
        let sigmoid = ((-x).exp() + V::one()).reciprocal();
        grad * sigmoid * x.mul_add(V::one() - sigmoid, V::one())
    };
    LeakyRelu { slope }: |self, [x]| {
        x * V::select(V::zero().lt(x), V::one(), V::splat(self.slope))
    };
    LeakyReluBackward { slope }: |self, [x, grad]| {
        grad * V::select(V::zero().lt(x), V::one(), V::splat(self.slope))
    };
    ThresholdBackward { threshold }: |self, [x, grad]| {
        V::select(x.le(V::splat(self.threshold)), V::zero(), grad)
    };
    /// What `LogSigmoid` keeps for its gradient.
    LogSigmoidBuffer: long |[x]| (-x.abs()).exp();
    LogSigmoidDirect: long |[x]| x.minimum(V::zero()) - (-x.abs()).exp().log1p();
    LogSigmoid: long |[x, buffer]| x.minimum(V::zero()) - buffer.log1p();
    LogSigmoidBackward: |[x, buffer, grad]| {
        let share = buffer / (V::one() + buffer);
        V::select(x.lt(V::zero()), V::one() - share, share) * grad
    };
}

pub fn gelu_kernel_impl(iter: &mut TensorIterator, approximate: GeluType) -> Result<()> {
    at_dispatch_opmath!(iter.dtype(0), "GeluKernelImpl", T => match approximate {
        GeluType::None => cpu_kernel_vec::<T, 1>(iter, grain::FUNCTION, Gelu),
        GeluType::Tanh => cpu_kernel_vec::<T, 1>(iter, grain::FUNCTION, GeluTanh),
    })
}

pub fn gelu_backward_kernel_impl(iter: &mut TensorIterator, approximate: GeluType) -> Result<()> {
    at_dispatch_opmath!(iter.dtype(0), "GeluBackwardKernelImpl", T => match approximate {
        GeluType::None => cpu_kernel_vec::<T, 2>(iter, grain::FUNCTION, GeluBackward),
        GeluType::Tanh => cpu_kernel_vec::<T, 2>(iter, grain::FUNCTION, GeluTanhBackward),
    })
}

pub fn silu_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(1).is_complex_type() {
        use super::complex_kernel::{ONE, exp, unary};
        return unary(iter, "silu_cpu", |x| x / (ONE + exp(-x)));
    }
    at_dispatch_opmath!(iter.dtype(0), "silu_cpu", T => {
        cpu_kernel_vec::<T, 1>(iter, grain::FUNCTION, Silu)
    })
}

pub fn silu_backward_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(1).is_complex_type() {
        use super::complex_kernel::{ONE, binary, exp};
        return binary(iter, "silu_backward_cpu", |g, x| {
            let s = ONE / (ONE + exp(-x));
            g * s * (ONE + x * (ONE - s))
        });
    }
    at_dispatch_opmath!(iter.dtype(0), "silu_backward_cpu", T => {
        cpu_kernel_vec::<T, 2>(iter, grain::FUNCTION, SiluBackward)
    })
}

pub fn leaky_relu_kernel(iter: &mut TensorIterator, slope: Scalar) -> Result<()> {
    at_dispatch_opmath!(iter.dtype(0), "leaky_relu_cpu", T => {
        let slope: T = slope.to()?;
        cpu_kernel_vec::<T, 1>(iter, grain::SIMPLE, LeakyRelu { slope })
    })
}

pub fn leaky_relu_backward_kernel(iter: &mut TensorIterator, slope: Scalar) -> Result<()> {
    at_dispatch_opmath!(iter.dtype(0), "leaky_relu_backward_cpu", T => {
        let slope: T = slope.to()?;
        cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, LeakyReluBackward { slope })
    })
}

/// 0 where the first input is not above the threshold, and the second input elsewhere: the gradient
/// of `relu`.
pub fn threshold_backward_kernel(iter: &mut TensorIterator, threshold: Scalar) -> Result<()> {
    let dtype = iter.dtype(0);
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype, "threshold_cpu", T => {
            let threshold: T = threshold.to()?;
            cpu_kernel_vec::<T, 2>(iter, grain::SIMPLE, ThresholdBackward { threshold })
        });
    }
    at_dispatch_integral_types!(dtype, "threshold_cpu", T => {
        let threshold: T = threshold.to()?;
        binary_kernel(iter, grain::SIMPLE, move |x: T, grad: T| {
            if x <= threshold { 0 } else { grad }
        })
    })
}

/// The outputs are the result and the buffer.
pub fn log_sigmoid_cpu_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(2).is_reduced_floating_type() {
        let locked = iter.lock()?;
        let bfloat = iter.dtype(2) == torch2rust_c10::ScalarType::BFloat16;
        let mut input = locked.clone();
        input.remove_operand(0);
        super::loops::reduced_for_each::<f32, 1>(&input, grain::FUNCTION, LogSigmoidBuffer, bfloat);
        let mut result = locked.clone();
        result.remove_operand(1);
        super::loops::reduced_for_each::<f32, 1>(
            &result,
            grain::FUNCTION,
            LogSigmoidDirect,
            bfloat,
        );
        return Ok(());
    }
    at_dispatch_opmath!(iter.dtype(2), "log_sigmoid_cpu", T => {
        let locked = iter.lock()?;
        let mut first = locked.clone();
        first.remove_operand(0);
        vectorized_for_each::<T, 1>(&first, grain::FUNCTION, LogSigmoidBuffer);
        // The second pass reads the buffer as its second input.
        let mut second = locked.clone();
        let (buffer, input) = (second.data_ptr(1), second.data_ptr(2));
        let strides = [1, 2].map(|arg| second.strides(arg).to_vec());
        second.set_operand(1, input, &strides[1]);
        second.set_operand(2, buffer, &strides[0]);
        vectorized_for_each::<T, 2>(&second, grain::FUNCTION, LogSigmoid);
        Ok(())
    })
}

pub fn log_sigmoid_backward_cpu_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_opmath!(iter.dtype(0), "log_sigmoid_backward_cpu", T => {
        cpu_kernel_vec::<T, 3>(iter, grain::DIVISION, LogSigmoidBackward)
    })
}

fn exp_minus_one<T: super::vec::Real>(x: T) -> T {
    T::from_f64(x.to_f64().exp_m1())
}

vec_op! {
    Threshold { level, value }: |self, [x]| {
        V::select(x.le(V::splat(self.level)), V::splat(self.value), x)
    };
    Hardshrink { limit }: |self, [x]| {
        V::select(x.abs().le(V::splat(self.limit)), V::zero(), x)
    };
    HardshrinkBackward { limit }: |self, [grad, x]| {
        V::select(x.abs().le(V::splat(self.limit)), V::zero(), grad)
    };
    Elu { alpha, scale, input_scale }: long |self, [x]| {
        let scaled = x * V::splat(self.input_scale);
        let negative = scaled.map(exp_minus_one) * V::splat(self.alpha);
        V::select(V::zero().lt(x), x, negative) * V::splat(self.scale)
    };
    EluBackward { alpha, scale, input_scale }: long |self, [grad, x]| {
        let scale = V::splat(self.scale);
        let factor = V::splat(self.input_scale);
        let negative = (x * factor).exp() * V::splat(self.alpha) * factor;
        grad * scale * V::select(V::zero().lt(x), V::one(), negative)
    };
    EluBackwardResult { alpha, scale, input_scale }: |self, [grad, y]| {
        let scale = V::splat(self.scale);
        let negative = (y + V::splat(self.alpha) * scale) * V::splat(self.input_scale);
        grad * V::select(V::zero().lt(y), scale, negative)
    };
}

pub fn threshold_kernel(iter: &mut TensorIterator, level: Scalar, value: Scalar) -> Result<()> {
    let dtype = iter.dtype(0);
    if dtype.is_floating_type() {
        return at_dispatch_opmath!(dtype,"threshold_cpu",T=>{
            let op=Threshold{level:level.to::<T>()?,value:value.to::<T>()?};
            cpu_kernel_vec::<T,1>(iter,grain::SIMPLE,op)
        });
    }
    at_dispatch_integral_types!(dtype,"threshold_cpu",T=>{
        let (level,value)=(level.to::<T>()?,value.to::<T>()?);
        super::loops::unary_kernel(iter,grain::SIMPLE,move |x:T| if x<=level {value} else {x})
    })
}

pub fn hardshrink_kernel(iter: &mut TensorIterator, limit: Scalar, backward: bool) -> Result<()> {
    at_dispatch_opmath!(iter.dtype(0),"hardshrink_cpu",T=>{
        let limit=limit.to::<T>()?;
        if backward {
            cpu_kernel_vec::<T,2>(iter,grain::SIMPLE,HardshrinkBackward{limit})
        }else{
            cpu_kernel_vec::<T,1>(iter,grain::SIMPLE,Hardshrink{limit})
        }
    })
}

pub fn elu_kernel(
    iter: &mut TensorIterator,
    alpha: Scalar,
    scale: Scalar,
    input_scale: Scalar,
    backward: Option<bool>,
) -> Result<()> {
    at_dispatch_opmath!(iter.dtype(0),"elu_cpu",T=>{
        let (alpha,scale,input_scale)=(alpha.to::<T>()?,scale.to::<T>()?,input_scale.to::<T>()?);
        match backward {
            None=>cpu_kernel_vec::<T,1>(iter,grain::FUNCTION,Elu{alpha,scale,input_scale}),
            Some(false)=>cpu_kernel_vec::<T,2>(iter,grain::FUNCTION,EluBackward{alpha,scale,input_scale}),
            Some(true)=>cpu_kernel_vec::<T,2>(iter,grain::SIMPLE,EluBackwardResult{alpha,scale,input_scale}),
        }
    })
}

vec_op! {
    Glu: long |[a,b]| a / (V::one() + (-b).exp());
    HardSigmoid: |[x]| {
        let shifted=x+V::constant(3.);
        shifted.maximum(V::zero()).minimum(V::constant(6.))/V::constant(6.)
    };
    HardSigmoidBackward: |[grad,x]| {
        // Activation.cpp computes one_sixth in float, even for double inputs.
        let slope = V::constant(f64::from(1.0f32 / 6.0));
        V::select(x.abs().lt(V::constant(3.)), grad * slope, V::zero())
    };
    Softplus { beta, threshold }: long |self,[x]| {
        let beta=V::splat(self.beta);
        let z=x*beta;
        V::select(V::splat(self.threshold).lt(z),x,z.exp().log1p()/beta)
    };
    SoftplusBackward { beta, threshold }: long |self,[grad,x]| {
        let z=x*V::splat(self.beta);
        let exp=z.exp();
        V::select(V::splat(self.threshold).lt(z),grad,grad*exp/(exp+V::one()))
    };
    Softshrink { limit }: |self,[x]| {
        let l=V::splat(self.limit);
        V::select(x.abs().le(l),V::zero(),V::select(l.lt(x),x-l,x+l))
    };
    Mish: long |[x]| x*x.exp().log1p().tanh();
}

pub fn glu_kernel(it: &mut TensorIterator) -> Result<()> {
    at_dispatch_opmath!(it.dtype(0),"glu_cpu",T=>cpu_kernel_vec::<T,2>(it,grain::FUNCTION,Glu))
}
pub fn mish_kernel(it: &mut TensorIterator) -> Result<()> {
    at_dispatch_opmath!(it.dtype(0),"mish_cpu",T=>cpu_kernel_vec::<T,1>(it,grain::FUNCTION,Mish))
}
pub fn hardsigmoid_kernel(it: &mut TensorIterator, backward: bool) -> Result<()> {
    at_dispatch_opmath!(it.dtype(0),"hardsigmoid_cpu",T=>{
        if backward {cpu_kernel_vec::<T,2>(it,grain::SIMPLE,HardSigmoidBackward)}
        else {cpu_kernel_vec::<T,1>(it,grain::SIMPLE,HardSigmoid)}
    })
}
pub fn softplus_kernel(
    it: &mut TensorIterator,
    beta: Scalar,
    threshold: Scalar,
    backward: bool,
) -> Result<()> {
    at_dispatch_opmath!(it.dtype(0),"softplus_cpu",T=>{
        let (beta,threshold)=(beta.to::<T>()?,threshold.to::<T>()?);
        if backward {cpu_kernel_vec::<T,2>(it,grain::FUNCTION,SoftplusBackward{beta,threshold})}
        else {cpu_kernel_vec::<T,1>(it,grain::FUNCTION,Softplus{beta,threshold})}
    })
}
pub fn softshrink_kernel(it: &mut TensorIterator, l: Scalar) -> Result<()> {
    at_dispatch_opmath!(it.dtype(0),"softshrink_cpu",T=>{
        cpu_kernel_vec::<T,1>(it,grain::SIMPLE,Softshrink{limit:l.to::<T>()?})
    })
}
