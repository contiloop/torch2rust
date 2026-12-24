// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/FusedAdam.cpp
//   ported  aten/src/ATen/native/FusedAdam.h

//! The updates of `torch.optim.Adam` and `AdamW` in one pass over each parameter.

use super::foreach_utils::{FusedKernels, is_skipped, number_of, with_fused_operands};
use crate::Tensor;
use torch2rust_c10::{Access, Result, torch_check};

/// What weight decay changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdamMode {
    /// The gradient.
    Original,
    /// The parameter itself.
    AdamW,
}

/// The numbers that are the same for all parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamStep {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub weight_decay: f64,
    pub eps: f64,
    pub amsgrad: bool,
    /// Follows the gradient uphill.
    pub maximize: bool,
    pub mode: AdamMode,
    /// What the gradients must be divided by first, which also changes them.
    pub grad_scale: Option<f64>,
}

/// What depends on the number of steps that a parameter has taken.
///
/// It is computed in `f64` for every device, as the optimizers of the original do by default. Its fused
/// kernels for GPUs use `f32`, in which `1 - beta2^step` has only four digits for the first steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiasCorrection {
    /// `lr / (1 - beta1^step)`
    pub step_size: f64,
    /// `sqrt(1 - beta2^step)`
    pub bias_correction2_sqrt: f64,
}

#[allow(clippy::too_many_arguments, reason = "the operators have them")]
fn fused_step<K: FusedKernels>(
    params: &[Tensor],
    grads: &[Tensor],
    exp_avgs: &[Tensor],
    exp_avg_sqs: &[Tensor],
    max_exp_avg_sqs: &[Tensor],
    state_steps: &[Tensor],
    step: AdamStep,
    grad_scale: Option<&Tensor>,
    found_inf: Option<&Tensor>,
) -> Result<()> {
    if is_skipped(found_inf)? {
        return Ok(());
    }
    let count = params.len();
    torch_check!(grads.len() == count);
    torch_check!(exp_avgs.len() == count);
    torch_check!(exp_avg_sqs.len() == count);
    torch_check!(max_exp_avg_sqs.len() == if step.amsgrad { count } else { 0 });
    torch_check!(state_steps.len() == count);
    let grad_scale = grad_scale.map(number_of).transpose()?;
    let step = AdamStep { grad_scale, ..step };
    let mut corrections = Vec::with_capacity(count);
    for count in state_steps {
        let count = number_of(count)?;
        corrections.push(BiasCorrection {
            step_size: step.lr / (1.0 - step.beta1.powf(count)),
            bias_correction2_sqrt: (1.0 - step.beta2.powf(count)).sqrt(),
        });
    }
    let grad_access = if grad_scale.is_some() { Access::Write } else { Access::Read };
    let lists = [
        (params, Access::Write),
        (grads, grad_access),
        (exp_avgs, Access::Write),
        (exp_avg_sqs, Access::Write),
        (max_exp_avg_sqs, Access::Write),
    ];
    let lists = if step.amsgrad { &lists[..] } else { &lists[..4] };
    with_fused_operands(lists, |operands| K::adam(operands, &corrections, &step))
}

/// Defines the operator for each mode, with the learning rate as a number and as a tensor.
macro_rules! fused_operators {
    ($($name:ident, $with_tensor:ident, $mode:expr;)*) => { $(
        #[allow(clippy::too_many_arguments, reason = "the operator has them")]
        pub fn $name<K: FusedKernels>(
            params: &[Tensor],
            grads: &[Tensor],
            exp_avgs: &[Tensor],
            exp_avg_sqs: &[Tensor],
            max_exp_avg_sqs: &[Tensor],
            state_steps: &[Tensor],
            lr: f64,
            beta1: f64,
            beta2: f64,
            weight_decay: f64,
            eps: f64,
            amsgrad: bool,
            maximize: bool,
            grad_scale: Option<&Tensor>,
            found_inf: Option<&Tensor>,
        ) -> Result<()> {
            let mode = $mode;
            let step = AdamStep {
                lr, beta1, beta2, weight_decay, eps, amsgrad, maximize, mode, grad_scale: None,
            };
            fused_step::<K>(
                params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, step,
                grad_scale, found_inf,
            )
        }

        #[allow(clippy::too_many_arguments, reason = "the operator has them")]
        pub fn $with_tensor<K: FusedKernels>(
            params: &[Tensor],
            grads: &[Tensor],
            exp_avgs: &[Tensor],
            exp_avg_sqs: &[Tensor],
            max_exp_avg_sqs: &[Tensor],
            state_steps: &[Tensor],
            lr: &Tensor,
            beta1: f64,
            beta2: f64,
            weight_decay: f64,
            eps: f64,
            amsgrad: bool,
            maximize: bool,
            grad_scale: Option<&Tensor>,
            found_inf: Option<&Tensor>,
        ) -> Result<()> {
            $name::<K>(
                params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, number_of(lr)?,
                beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf,
            )
        }
    )* };
}

fused_operators! {
    _fused_adam_, _fused_adam__tensor_lr, AdamMode::Original;
    _fused_adamw_, _fused_adamw__tensor_lr, AdamMode::AdamW;
}
