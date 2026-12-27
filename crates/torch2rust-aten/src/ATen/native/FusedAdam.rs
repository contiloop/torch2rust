// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/FusedAdam.cpp
//   ported  aten/src/ATen/native/FusedAdam.h

//! The updates of `torch.optim.Adam` and `AdamW` in one pass over each parameter.

use super::foreach_utils::{
    Counts, FusedKernels, counts_on_device, is_skipped, number_of, with_fused_operands,
};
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
    /// Without a meaning if the kernel has it as an operand.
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
/// It is computed in `f64` for every device, as the optimizers of the original do by default. A kernel
/// that has the count only in the memory of a GPU uses `expm1`, because `1 - beta2^step` has only four
/// digits in `f32` for the first steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiasCorrection {
    /// `lr / (1 - beta1^step)`
    pub step_size: f64,
    /// `sqrt(1 - beta2^step)`
    pub bias_correction2_sqrt: f64,
}

/// A learning rate, as the two overloads of the operators have it.
enum Lr<'a> {
    Number(f64),
    Tensor(&'a Tensor),
}

#[allow(clippy::too_many_arguments, reason = "the operators have them")]
fn fused_step<K: FusedKernels>(
    params: &[Tensor],
    grads: &[Tensor],
    exp_avgs: &[Tensor],
    exp_avg_sqs: &[Tensor],
    max_exp_avg_sqs: &[Tensor],
    state_steps: &[Tensor],
    lr: Lr,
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
    let mut step = AdamStep { grad_scale, ..step };
    let lr_tensor = match lr {
        Lr::Number(_) => None,
        Lr::Tensor(lr) => Some(lr),
    };
    let on_device = counts_on_device(params, state_steps, lr_tensor)?;
    let has_lr = on_device.as_ref().is_some_and(|numbers| numbers.len() == 2);
    step.lr = match lr {
        Lr::Tensor(_) if has_lr => 0.0,
        Lr::Tensor(lr) => number_of(lr)?,
        Lr::Number(lr) => lr,
    };
    let mut corrections = Vec::new();
    if on_device.is_none() {
        for count in state_steps {
            let count = number_of(count)?;
            corrections.push(BiasCorrection {
                step_size: step.lr / (1.0 - step.beta1.powf(count)),
                bias_correction2_sqrt: (1.0 - step.beta2.powf(count)).sqrt(),
            });
        }
    }
    let counts = match on_device {
        Some(_) => Counts::OnDevice { has_lr },
        None => Counts::Numbers(&corrections),
    };
    let grad_access = if grad_scale.is_some() { Access::Write } else { Access::Read };
    let lists = [
        (params, Access::Write),
        (grads, grad_access),
        (exp_avgs, Access::Write),
        (exp_avg_sqs, Access::Write),
        (max_exp_avg_sqs, Access::Write),
    ];
    let lists = if step.amsgrad { &lists[..] } else { &lists[..4] };
    let numbers = on_device.unwrap_or_default();
    with_fused_operands(lists, &numbers, |operands| K::adam(operands, counts, &step))
}

/// Defines the operator for each mode, with the learning rate as a number and as a tensor.
macro_rules! fused_operators {
    ($($name:ident: $lr_type:ty = $lr:ident, $mode:expr;)*) => { $(
        #[allow(clippy::too_many_arguments, reason = "the operator has them")]
        pub fn $name<K: FusedKernels>(
            params: &[Tensor],
            grads: &[Tensor],
            exp_avgs: &[Tensor],
            exp_avg_sqs: &[Tensor],
            max_exp_avg_sqs: &[Tensor],
            state_steps: &[Tensor],
            lr: $lr_type,
            beta1: f64,
            beta2: f64,
            weight_decay: f64,
            eps: f64,
            amsgrad: bool,
            maximize: bool,
            grad_scale: Option<&Tensor>,
            found_inf: Option<&Tensor>,
        ) -> Result<()> {
            let step = AdamStep {
                lr: 0.0, beta1, beta2, weight_decay, eps, amsgrad, maximize, mode: $mode,
                grad_scale: None,
            };
            fused_step::<K>(
                params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, Lr::$lr(lr),
                step, grad_scale, found_inf,
            )
        }
    )* };
}

fused_operators! {
    _fused_adam_: f64 = Number, AdamMode::Original;
    _fused_adam__tensor_lr: &Tensor = Tensor, AdamMode::Original;
    _fused_adamw_: f64 = Number, AdamMode::AdamW;
    _fused_adamw__tensor_lr: &Tensor = Tensor, AdamMode::AdamW;
}
