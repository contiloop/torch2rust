// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/cpu/FusedAdagradKernel.cpp

//! The update of Adagrad.

use super::fused::{Update, update_parameter};
use super::loops::grain;
use super::vec::{Real, Vectorized};
use torch2rust_aten::native::fused_adagrad::AdagradStep;
use torch2rust_aten::{KernelOperands, at_dispatch_opmath};
use torch2rust_c10::Result;

#[derive(Clone, Copy)]
struct Adagrad<T> {
    /// After its decay.
    lr: T,
    weight_decay: T,
    has_weight_decay: bool,
    eps: T,
    maximize: bool,
}

impl<T: Real> Adagrad<T> {
    fn new(step: &AdagradStep, lr: f64) -> Adagrad<T> {
        Adagrad {
            lr: T::from_f64(lr),
            weight_decay: T::from_f64(step.weight_decay),
            has_weight_decay: step.weight_decay != 0.0,
            eps: T::from_f64(step.eps),
            maximize: step.maximize,
        }
    }
}

impl<T: Real> Update<T, 3> for Adagrad<T> {
    #[inline(always)]
    fn call<V: Vectorized<Element = T>>(self, [param, grad, state_sum]: [V; 3]) -> [V; 3] {
        let g = if self.maximize { -grad } else { grad };
        let g = if self.has_weight_decay { param.mul_add(V::splat(self.weight_decay), g) } else { g };
        let new_sum = g.mul_add(g, state_sum);
        let std = new_sum.sqrt() + V::splat(self.eps);
        let new_param = param - V::splat(self.lr) * g / std;
        [new_param, grad, new_sum]
    }
}

pub fn fused_adagrad_kernel(
    operands: &[KernelOperands],
    lrs: &[f64],
    step: &AdagradStep,
) -> Result<()> {
    for (operands, &lr) in operands.iter().zip(lrs) {
        at_dispatch_opmath!(operands.meta(0).dtype(), "fused_adagrad_kernel", T => {
            let update = Adagrad::<T>::new(step, lr);
            update_parameter::<T, 3>(operands, step.grad_scale, grain::DIVISION, update)
        })?;
    }
    Ok(())
}
