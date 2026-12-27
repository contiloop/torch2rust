// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/FusedSGD.cpp
//   ported  aten/src/ATen/native/FusedSGD.h

//! The update of `torch.optim.SGD` in one pass over each parameter.

use super::foreach_utils::{FusedKernels, is_skipped, number_of, with_fused_operands};
use crate::Tensor;
use torch2rust_c10::{Access, Result, torch_check};

/// The numbers that are the same for all parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdStep {
    pub weight_decay: f64,
    /// 0 if there are no buffers.
    pub momentum: f64,
    pub lr: f64,
    pub dampening: f64,
    pub nesterov: bool,
    /// Follows the gradient uphill.
    pub maximize: bool,
    /// The buffers have no values yet.
    pub is_first_step: bool,
    /// What the gradients must be divided by first, which also changes them.
    pub grad_scale: Option<f64>,
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
pub fn _fused_sgd_<K: FusedKernels>(
    params: &[Tensor],
    grads: &[Tensor],
    momentum_buffer_list: &[Tensor],
    weight_decay: f64,
    momentum: f64,
    lr: f64,
    dampening: f64,
    nesterov: bool,
    maximize: bool,
    is_first_step: bool,
    grad_scale: Option<&Tensor>,
    found_inf: Option<&Tensor>,
) -> Result<()> {
    if is_skipped(found_inf)? {
        return Ok(());
    }
    let count = params.len();
    torch_check!(grads.len() == count);
    let buffers = if momentum == 0.0 { 0 } else { count };
    torch_check!(momentum_buffer_list.len() == buffers);
    let grad_scale = grad_scale.map(number_of).transpose()?;
    let step = SgdStep {
        weight_decay,
        momentum,
        lr,
        dampening,
        nesterov,
        maximize,
        is_first_step,
        grad_scale,
    };
    let grad_access = if grad_scale.is_some() { Access::Write } else { Access::Read };
    let lists =
        [(params, Access::Write), (grads, grad_access), (momentum_buffer_list, Access::Write)];
    let lists = if momentum == 0.0 { &lists[..2] } else { &lists[..] };
    with_fused_operands(lists, &[], |operands| K::sgd(operands, &step))
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
pub fn _fused_sgd__tensor_lr<K: FusedKernels>(
    params: &[Tensor],
    grads: &[Tensor],
    momentum_buffer_list: &[Tensor],
    weight_decay: f64,
    momentum: f64,
    lr: &Tensor,
    dampening: f64,
    nesterov: bool,
    maximize: bool,
    is_first_step: bool,
    grad_scale: Option<&Tensor>,
    found_inf: Option<&Tensor>,
) -> Result<()> {
    torch_check!(
        lr.is_cpu() || params.iter().all(|p| p.device() == lr.device()),
        "lr must be on the CPU or on the same device as the params"
    );
    _fused_sgd_::<K>(
        params,
        grads,
        momentum_buffer_list,
        weight_decay,
        momentum,
        number_of(lr)?,
        dampening,
        nesterov,
        maximize,
        is_first_step,
        grad_scale,
        found_inf,
    )
}
