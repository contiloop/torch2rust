// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/FusedSGDKernel.cpp (missing: half precision)

//! The update of gradient descent.

use super::fused::{Update, update_parameter};
use super::loops::grain;
use super::vec::{Real, Vectorized};
use torch2rust_aten::native::fused_sgd::SgdStep;
use torch2rust_aten::{KernelOperands, at_dispatch_floating_types};
use torch2rust_c10::Result;

/// [`SgdStep`] in the type of the parameters.
#[derive(Clone, Copy)]
struct Sgd<T> {
    weight_decay: Option<T>,
    momentum: T,
    /// `1 - dampening`
    grad_weight: T,
    /// `-lr`
    step_size: T,
    nesterov: bool,
    maximize: bool,
    is_first_step: bool,
}

impl<T: Real> Sgd<T> {
    fn new(step: &SgdStep) -> Sgd<T> {
        Sgd {
            weight_decay: (step.weight_decay != 0.0).then(|| T::from_f64(step.weight_decay)),
            momentum: T::from_f64(step.momentum),
            grad_weight: T::from_f64(1.0 - step.dampening),
            step_size: T::from_f64(-step.lr),
            nesterov: step.nesterov,
            maximize: step.maximize,
            is_first_step: step.is_first_step,
        }
    }

    #[inline(always)]
    fn gradient<V: Vectorized<Element = T>>(self, param: V, grad: V) -> V {
        let grad = if self.maximize { -grad } else { grad };
        self.weight_decay.map_or(grad, |decay| param.mul_add(V::splat(decay), grad))
    }
}

/// Without momentum.
impl<T: Real> Update<T, 2> for Sgd<T> {
    #[inline(always)]
    fn call<V: Vectorized<Element = T>>(self, [param, grad]: [V; 2]) -> [V; 2] {
        let direction = self.gradient(param, grad);
        [direction.mul_add(V::splat(self.step_size), param), grad]
    }
}

/// With a buffer for the momentum.
impl<T: Real> Update<T, 3> for Sgd<T> {
    #[inline(always)]
    fn call<V: Vectorized<Element = T>>(self, [param, grad, buffer]: [V; 3]) -> [V; 3] {
        let direction = self.gradient(param, grad);
        let momentum = V::splat(self.momentum);
        let buffer = if self.is_first_step {
            direction
        } else {
            direction.mul_add(V::splat(self.grad_weight), buffer * momentum)
        };
        let direction = if self.nesterov { buffer.mul_add(momentum, direction) } else { buffer };
        [direction.mul_add(V::splat(self.step_size), param), grad, buffer]
    }
}

pub fn fused_sgd_kernel(operands: &[KernelOperands], step: &SgdStep) -> Result<()> {
    for operands in operands {
        at_dispatch_floating_types!(operands.meta(0).dtype(), "fused_sgd_kernel", T => {
            let update = Sgd::<T>::new(step);
            if step.momentum == 0.0 {
                update_parameter::<T, 2>(operands, step.grad_scale, grain::SIMPLE, update)
            } else {
                update_parameter::<T, 3>(operands, step.grad_scale, grain::SIMPLE, update)
            }
        })?;
    }
    Ok(())
}
