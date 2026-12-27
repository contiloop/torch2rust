// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/LossNLL2d.cpp

//! The loss of a classification of every place in an image. Its kernels are in `torch2rust-cpu`.

use crate::core::reduction::Reduction;
use crate::native::loss_nll::NllLossInputs;
use crate::native::resize::resize_output;
use crate::native::unary_ops::empty_out;
use crate::tensor_utils::check_cuda_device;
use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, ScalarType, torch_check};

fn check_inputs(self_: &Tensor, target: &Tensor, weight: Option<&Tensor>) -> Result<()> {
    let (sizes, target_sizes) = (self_.sizes(), target.sizes());
    torch_check!(
        target_sizes.len() == 3,
        "only batches of spatial targets supported (3D tensors) but got targets of dimension: {}",
        target_sizes.len()
    );
    torch_check!(
        sizes.len() == 4,
        "only batches of spatial inputs supported (4D tensors), but got input of dimension: {}",
        sizes.len()
    );
    torch_check!(
        matches!(target.dtype(), ScalarType::Long | ScalarType::Byte),
        "expected target dtype to be Long or Byte, but got {}",
        target.dtype()
    );
    torch_check!(
        weight.is_none_or(|weight| weight.numel() == sizes[1]),
        "weight tensor should be defined either for all or no classes"
    );
    torch_check!(
        target_sizes[..] == [sizes[0], sizes[2], sizes[3]],
        "size mismatch (got input: {sizes:?} , target: {target_sizes:?}"
    );
    Ok(())
}

/// The arguments of the kernels, with a contiguous input.
fn kernel_inputs<'a>(
    self_: &Tensor,
    target: &'a Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
) -> Result<NllLossInputs<'a>> {
    let input = ops::contiguous::call(self_, MemoryFormat::Contiguous)?;
    NllLossInputs::new(input, target, weight, reduction, ignore_index)
}

/// `nll_loss2d_forward.output` with the kernel of a backend, which also gets the output and the
/// total weight. As in `nll_loss_forward`, that is the sum of the weights of the targets that count,
/// or 0 if the losses are not reduced.
#[allow(clippy::too_many_arguments)]
pub fn nll_loss2d_forward_out(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    output: &Tensor,
    total_weight: &Tensor,
    kernel: impl FnOnce(&NllLossInputs, &Tensor, &Tensor) -> Result<()>,
) -> Result<(Tensor, Tensor)> {
    check_cuda_device(self_, &[Some(target), weight, Some(output), Some(total_weight)])?;
    check_inputs(self_, target, weight)?;
    let inputs = kernel_inputs(self_, target, weight, reduction, ignore_index)?;
    inputs.check_dtypes(&[output, total_weight])?;
    resize_output(total_weight, &[])?;
    let is_per_place = inputs.reduction == Reduction::None;
    let shape = target.sizes();
    resize_output(output, if is_per_place { &shape } else { &[] })?;
    if !inputs.empty_mps_forward(output, total_weight)? {
        kernel(&inputs, output, total_weight)?;
    }
    Ok((output.shallow_clone(), total_weight.shallow_clone()))
}

/// `nll_loss2d_forward` for every backend.
pub fn nll_loss2d_forward(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
) -> Result<(Tensor, Tensor)> {
    let (output, total) = (empty_out(self_.options())?, empty_out(self_.options())?);
    let forward = ops::nll_loss2d_forward_output::call;
    forward(self_, target, weight, reduction, ignore_index, &output, &total)
}

/// `nll_loss2d_backward.grad_input` with the kernel of a backend. It gets the contiguous gradient of
/// the output, the total weight, and the gradient of the input, which is contiguous and zero.
#[allow(clippy::too_many_arguments)]
pub fn nll_loss2d_backward_out(
    grad_output: &Tensor,
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    total_weight: &Tensor,
    grad_input: &Tensor,
    kernel: impl FnOnce(&NllLossInputs, &Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    check_cuda_device(
        self_,
        &[Some(target), weight, Some(grad_output), Some(total_weight), Some(grad_input)],
    )?;
    check_inputs(self_, target, weight)?;
    let inputs = kernel_inputs(self_, target, weight, reduction, ignore_index)?;
    inputs.check_dtypes(&[grad_output, total_weight, grad_input])?;
    torch_check!(
        total_weight.numel() == 1,
        "expected total_weight to be a single element tensor, got: {:?} ({} elements)",
        total_weight.sizes(),
        total_weight.numel()
    );
    if inputs.reduction == Reduction::None {
        torch_check!(
            grad_output.is_same_size(target),
            "size mismatch (got grad_output: {:?} target: {:?}",
            grad_output.sizes(),
            target.sizes()
        );
    } else {
        torch_check!(
            grad_output.dim() <= 1 && grad_output.numel() == 1,
            "Expected a single element grad_output tensor, but got: {:?}",
            grad_output.sizes()
        );
    }
    resize_output(grad_input, &self_.sizes())?;
    ops::zero_::call(grad_input)?;
    torch_check!(
        grad_input.is_contiguous(MemoryFormat::Contiguous),
        "grad_input must be contiguous"
    );
    let grad_output = ops::contiguous::call(grad_output, MemoryFormat::Contiguous)?;
    kernel(&inputs, &grad_output, total_weight, grad_input)?;
    Ok(grad_input.shallow_clone())
}

/// `nll_loss2d_backward` for every backend.
pub fn nll_loss2d_backward(
    grad_output: &Tensor,
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    total_weight: &Tensor,
) -> Result<Tensor> {
    let grad_input = ops::zeros_like::call(self_, None, None, None, None, None)?;
    let backward = ops::nll_loss2d_backward_grad_input::call;
    backward(grad_output, self_, target, weight, reduction, ignore_index, total_weight, &grad_input)
}

pub fn nll_loss2d(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
) -> Result<Tensor> {
    Ok(ops::nll_loss2d_forward::call(self_, target, weight, reduction, ignore_index)?.0)
}

pub fn nll_loss2d_out(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    out: &Tensor,
) -> Result<Tensor> {
    let total = empty_out(self_.options())?;
    let forward = ops::nll_loss2d_forward_output::call;
    Ok(forward(self_, target, weight, reduction, ignore_index, out, &total)?.0)
}
