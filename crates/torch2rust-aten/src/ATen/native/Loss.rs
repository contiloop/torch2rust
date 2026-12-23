// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Loss.cpp (missing: operators outside selection.rs)

//! Losses of numbers.

use crate::core::reduction::Reduction;
use crate::scalar_ops::number_minus;
use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{MemoryFormat, Result, Scalar, torch_check};

/// Combines the losses of the elements (`apply_loss_reduction`).
pub fn apply_loss_reduction(losses: &Tensor, reduction: Reduction) -> Result<Tensor> {
    match reduction {
        Reduction::Mean => ops::mean::call(losses, None),
        Reduction::Sum => ops::sum::call(losses, None),
        Reduction::None => Ok(losses.shallow_clone()),
    }
}

pub fn mse_loss_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    target: &Tensor,
    reduction: i64,
) -> Result<TensorIterator> {
    let reduction = Reduction::try_from(reduction)?;
    let iter = TensorIteratorConfig::binary_op(outputs.maybe_get_output(0), self_, target)
        .build_structured(outputs)?;
    if reduction != Reduction::None {
        ops::resize_::call(outputs.get(0)?, &[], None)?;
    }
    Ok(iter)
}

/// `mse_loss.out` with the kernel of a backend for the squared differences.
pub fn mse_loss_out(
    iter: &mut TensorIterator,
    self_: &Tensor,
    target: &Tensor,
    reduction: i64,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<()> {
    let reduction = Reduction::try_from(reduction)?;
    if reduction == Reduction::None {
        return kernel(iter);
    }
    // The output is already one number, so the losses of the elements need a tensor of their own, and
    // nothing of what the iterator describes may be written to it.
    iter.abandon();
    let mut losses = TensorIteratorConfig::binary_op(None, self_, target).build()?;
    losses.run(kernel)?;
    let losses = losses.output(0);
    match reduction {
        Reduction::Mean => ops::mean_out::call(losses, Some(&[]), false, None, out)?,
        _ => ops::sum_intlist_out::call(losses, Some(&[]), false, None, out)?,
    };
    Ok(())
}

/// `mse_loss_backward.grad_input` with the kernel of a backend. The inputs of the iterator are the
/// input, the target and the gradient of the output, and the kernel computes
/// `norm * (input - target) * grad_output`.
pub fn mse_loss_backward_out(
    grad_output: &Tensor,
    self_: &Tensor,
    target: &Tensor,
    reduction: i64,
    grad_input: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator, f64) -> Result<()>,
) -> Result<Tensor> {
    let is_mean = Reduction::try_from(reduction)? == Reduction::Mean;
    let norm = if is_mean { 2.0 / self_.numel() as f64 } else { 2.0 };
    TensorIteratorConfig::ternary_op(Some(grad_input), self_, target, grad_output)
        .build()?
        .run(|iter| kernel(iter, norm))?;
    Ok(grad_input.shallow_clone())
}

/// `mse_loss_backward` for every backend.
pub fn mse_loss_backward(
    grad_output: &Tensor,
    self_: &Tensor,
    target: &Tensor,
    reduction: i64,
) -> Result<Tensor> {
    let format = Some(MemoryFormat::Contiguous);
    let grad_input = ops::zeros_like::call(self_, None, None, None, None, format)?;
    ops::mse_loss_backward_grad_input::call(grad_output, self_, target, reduction, &grad_input)
}

pub fn l1_loss(self_: &Tensor, target: &Tensor, reduction: i64) -> Result<Tensor> {
    let losses = ops::abs::call(&ops::sub::call(self_, target, Scalar::Long(1))?)?;
    apply_loss_reduction(&losses, Reduction::try_from(reduction)?)
}

pub fn binary_cross_entropy_with_logits(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: i64,
) -> Result<Tensor> {
    let one = Scalar::Long(1);
    let mut log_sigmoid = ops::log_sigmoid::call(self_)?;
    if let Some(pos_weight) = pos_weight {
        // pos_weight * target + (1 - target)
        let more = ops::sub_scalar::call(pos_weight, one, one)?;
        let log_weight = ops::add__scalar::call(&ops::mul::call(&more, target)?, one, one)?;
        log_sigmoid = ops::mul_::call(&log_sigmoid, &log_weight)?;
    }
    let rest = number_minus(one, target)?;
    let mut loss = ops::sub_::call(&ops::mul_::call(&rest, self_)?, &log_sigmoid, one)?;
    if let Some(weight) = weight {
        loss = ops::mul_::call(&loss, weight)?;
    }
    apply_loss_reduction(&loss, Reduction::try_from(reduction)?)
}

/// The weights of the classes, one for each.
pub(crate) fn check_class_weight(weight: Option<&Tensor>, classes: i64) -> Result<()> {
    if let Some(weight) = weight {
        torch_check!(
            weight.dim() == 1 && weight.numel() == classes,
            "weight tensor should be defined either for all {classes} classes or no classes but got \
             weight tensor of shape: {:?}",
            weight.sizes()
        );
    }
    Ok(())
}
