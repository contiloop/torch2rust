// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/FusedAdagrad.cpp
//   ported  aten/src/ATen/native/FusedAdagrad.h

//! The update of `torch.optim.Adagrad` in one pass over each parameter.

use super::foreach_utils::{
    Counts, FusedKernels, counts_on_device, is_skipped, number_of, with_fused_operands,
};
use crate::Tensor;
use torch2rust_c10::{Access, Result, torch_check};

/// The numbers that are the same for all parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdagradStep {
    /// Without a meaning if the kernel has it as an operand.
    pub lr: f64,
    pub lr_decay: f64,
    pub weight_decay: f64,
    pub eps: f64,
    /// Follows the gradient uphill.
    pub maximize: bool,
    /// What the gradients must be divided by first, which also changes them.
    pub grad_scale: Option<f64>,
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
fn fused_step<K: FusedKernels>(
    params: &[Tensor],
    grads: &[Tensor],
    state_sums: &[Tensor],
    state_steps: &[Tensor],
    lr: Option<&Tensor>,
    step: AdagradStep,
    grad_scale: Option<&Tensor>,
    found_inf: Option<&Tensor>,
) -> Result<()> {
    if is_skipped(found_inf)? {
        return Ok(());
    }
    let count = params.len();
    torch_check!(grads.len() == count);
    torch_check!(state_sums.len() == count);
    torch_check!(state_steps.len() == count);
    let grad_scale = grad_scale.map(number_of).transpose()?;
    let mut step = AdagradStep { grad_scale, ..step };
    let on_device = counts_on_device(params, state_steps, lr)?;
    let has_lr = on_device.as_ref().is_some_and(|numbers| numbers.len() == 2);
    if let Some(lr) = lr.filter(|_| !has_lr) {
        step.lr = number_of(lr)?;
    }
    let mut lrs = Vec::new();
    if on_device.is_none() {
        for count in state_steps {
            lrs.push(step.lr / (1.0 + (number_of(count)? - 1.0) * step.lr_decay));
        }
    }
    let counts = match on_device {
        Some(_) => Counts::OnDevice { has_lr },
        None => Counts::Numbers(&lrs),
    };
    let grad_access = if grad_scale.is_some() { Access::Write } else { Access::Read };
    let lists = [(params, Access::Write), (grads, grad_access), (state_sums, Access::Write)];
    let numbers = on_device.unwrap_or_default();
    with_fused_operands(&lists, &numbers, |operands| K::adagrad(operands, counts, &step))
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
pub fn _fused_adagrad_<K: FusedKernels>(
    params: &[Tensor],
    grads: &[Tensor],
    state_sums: &[Tensor],
    state_steps: &[Tensor],
    lr: f64,
    lr_decay: f64,
    weight_decay: f64,
    eps: f64,
    maximize: bool,
    grad_scale: Option<&Tensor>,
    found_inf: Option<&Tensor>,
) -> Result<()> {
    let step = AdagradStep { lr, lr_decay, weight_decay, eps, maximize, grad_scale: None };
    fused_step::<K>(
        params, grads, state_sums, state_steps, None, step, grad_scale, found_inf,
    )
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
pub fn _fused_adagrad__tensor_lr<K: FusedKernels>(
    params: &[Tensor],
    grads: &[Tensor],
    state_sums: &[Tensor],
    state_steps: &[Tensor],
    lr: &Tensor,
    lr_decay: f64,
    weight_decay: f64,
    eps: f64,
    maximize: bool,
    grad_scale: Option<&Tensor>,
    found_inf: Option<&Tensor>,
) -> Result<()> {
    let step = AdagradStep { lr: 0.0, lr_decay, weight_decay, eps, maximize, grad_scale: None };
    fused_step::<K>(
        params, grads, state_sums, state_steps, Some(lr), step, grad_scale, found_inf,
    )
}
