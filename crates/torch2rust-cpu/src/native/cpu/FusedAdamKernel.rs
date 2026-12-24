// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/FusedAdamKernel.cpp (missing: half precision)

//! The update of Adam and AdamW.

use super::fused::{Update, update_parameter};
use super::loops::grain;
use super::vec::{Real, Vectorized};
use torch2rust_aten::native::fused_adam::{AdamMode, AdamStep, BiasCorrection};
use torch2rust_aten::{KernelOperands, at_dispatch_floating_types};
use torch2rust_c10::Result;

/// What weight decay does.
#[derive(Clone, Copy)]
enum Decay<T> {
    None,
    /// Adds the parameter to the gradient with this weight.
    Gradient(T),
    /// Multiplies the parameter by this factor.
    Parameter(T),
}

/// [`AdamStep`] for one parameter and in its type.
#[derive(Clone, Copy)]
struct Adam<T> {
    decay: Decay<T>,
    maximize: bool,
    /// `1 - beta1`, or `beta1` if that is smaller. See `lerp`.
    lerp_weight: T,
    lerps_from_average: bool,
    beta2: T,
    /// `1 - beta2`
    square_weight: T,
    bias_correction2_sqrt: T,
    eps: T,
    /// `-lr / (1 - beta1^step)`
    step_size: T,
}

impl<T: Real> Adam<T> {
    fn new(step: &AdamStep, correction: &BiasCorrection) -> Adam<T> {
        let decay = match step.mode {
            _ if step.weight_decay == 0.0 => Decay::None,
            AdamMode::Original => Decay::Gradient(T::from_f64(step.weight_decay)),
            AdamMode::AdamW => Decay::Parameter(T::from_f64(1.0 - step.lr * step.weight_decay)),
        };
        let grad_weight = T::from_f64(1.0 - step.beta1);
        let lerps_from_average = grad_weight < T::from_f64(0.5);
        Adam {
            decay,
            maximize: step.maximize,
            lerp_weight: if lerps_from_average { grad_weight } else { T::ONE - grad_weight },
            lerps_from_average,
            beta2: T::from_f64(step.beta2),
            square_weight: T::from_f64(1.0 - step.beta2),
            bias_correction2_sqrt: T::from_f64(correction.bias_correction2_sqrt),
            eps: T::from_f64(step.eps),
            step_size: T::from_f64(-correction.step_size),
        }
    }

    /// The new parameter and averages. `limit` says from the new average of the squares what the step is
    /// divided by the root of.
    #[inline(always)]
    fn update<V: Vectorized<Element = T>>(
        self,
        [param, grad, exp_avg, exp_avg_sq]: [V; 4],
        limit: impl Fn(V) -> V,
    ) -> [V; 3] {
        let grad = if self.maximize { -grad } else { grad };
        let (param, grad) = match self.decay {
            Decay::None => (param, grad),
            Decay::Gradient(weight) => (param, param.mul_add(V::splat(weight), grad)),
            Decay::Parameter(factor) => (param * V::splat(factor), grad),
        };
        let weight = V::splat(self.lerp_weight);
        let exp_avg = if self.lerps_from_average {
            weight.mul_add(grad - exp_avg, exp_avg)
        } else {
            weight.neg_mul_add(grad - exp_avg, grad)
        };
        let square = V::splat(self.square_weight) * grad;
        let exp_avg_sq = square.mul_add(grad, exp_avg_sq * V::splat(self.beta2));
        let root = limit(exp_avg_sq).sqrt() / V::splat(self.bias_correction2_sqrt);
        let step = V::splat(self.step_size) * exp_avg / (root + V::splat(self.eps));
        [param + step, exp_avg, exp_avg_sq]
    }
}

impl<T: Real> Update<T, 4> for Adam<T> {
    #[inline(always)]
    fn call<V: Vectorized<Element = T>>(self, x: [V; 4]) -> [V; 4] {
        let [param, exp_avg, exp_avg_sq] = self.update(x, |exp_avg_sq| exp_avg_sq);
        [param, x[1], exp_avg, exp_avg_sq]
    }
}

/// With the maximum of all averages of the squares.
impl<T: Real> Update<T, 5> for Adam<T> {
    #[inline(always)]
    fn call<V: Vectorized<Element = T>>(self, x: [V; 5]) -> [V; 5] {
        let [param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq] = x;
        let limit = |exp_avg_sq| max_exp_avg_sq.maximum(exp_avg_sq);
        let [param, exp_avg, exp_avg_sq] = self.update([param, grad, exp_avg, exp_avg_sq], limit);
        [param, grad, exp_avg, exp_avg_sq, limit(exp_avg_sq)]
    }
}

pub fn fused_adam_kernel(
    operands: &[KernelOperands],
    corrections: &[BiasCorrection],
    step: &AdamStep,
) -> Result<()> {
    for (operands, correction) in operands.iter().zip(corrections) {
        at_dispatch_floating_types!(operands.meta(0).dtype(), "fused_adam_kernel", T => {
            let update = Adam::<T>::new(step, correction);
            if step.amsgrad {
                update_parameter::<T, 5>(operands, step.grad_scale, grain::DIVISION, update)
            } else {
                update_parameter::<T, 4>(operands, step.grad_scale, grain::DIVISION, update)
            }
        })?;
    }
    Ok(())
}
