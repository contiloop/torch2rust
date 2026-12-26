// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/ForeachUtils.h (missing: check_foreach_api_restrictions, can_use_fast_route, convert_tensor_to_scalar_list, _group_tensors_by_first_tensors_device_and_dtype)

//! What operators have in common that take several lists of tensors.

use crate::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, MemoryFormat, Result, TensorMeta, torch_check};

/// The kernels of the operators that update the parameters of an optimizer in one pass.
///
/// Each entry of `operands` has the tensors of one parameter. They have the same size and type, and
/// their elements lie in memory in the same order without gaps, so that a kernel can treat them as
/// lines. Entries can be empty.
pub trait FusedKernels {
    /// The operands are the parameter, its gradient, and with momentum the buffer.
    fn sgd(operands: &[KernelOperands], step: &super::fused_sgd::SgdStep) -> Result<()>;

    /// The operands are the parameter, its gradient, the averages of the gradient and of its square,
    /// and with `amsgrad` the maximum of the latter.
    fn adam(
        operands: &[KernelOperands],
        corrections: &[super::fused_adam::BiasCorrection],
        step: &super::fused_adam::AdamStep,
    ) -> Result<()>;
}

/// For tensors without memory.
pub(crate) struct NoKernels;

impl FusedKernels for NoKernels {
    fn sgd(_: &[KernelOperands], _: &super::fused_sgd::SgdStep) -> Result<()> {
        Ok(())
    }

    fn adam(
        _: &[KernelOperands],
        _: &[super::fused_adam::BiasCorrection],
        _: &super::fused_adam::AdamStep,
    ) -> Result<()> {
        Ok(())
    }
}

/// Whether the elements of both lie in memory in the same order (`is_diff_stride`).
fn share_strides(a: &TensorMeta, b: &TensorMeta) -> bool {
    let strides = a.strides().iter().zip(b.strides());
    a.sizes().iter().zip(strides).all(|(size, (a, b))| *size == 1 || a == b)
}

/// Whether two tensors share some elements, but not each with the one at the same place.
fn are_shifted(a: &TensorMeta, b: &TensorMeta) -> bool {
    let is_alias = matches!((a.storage(), b.storage()), (Ok(a), Ok(b)) if a.is_alias_of(b));
    let distance = (a.storage_offset() - b.storage_offset()).abs();
    is_alias && distance != 0 && distance < a.numel()
}

/// Calls a kernel with the operands of each parameter. `lists` has for each kind of operand one tensor
/// per parameter.
///
/// The original leaves it to the caller that a gradient has the strides of its parameter, and mixes up
/// the elements otherwise. Here such tensors get copies.
pub fn with_fused_operands(
    lists: &[(&[Tensor], Access)],
    kernel: impl FnOnce(&[KernelOperands]) -> Result<()>,
) -> Result<()> {
    let count = lists[0].0.len();
    let mut operands = Vec::with_capacity(count);
    let mut copies = Vec::new();
    for i in 0..count {
        let tensors = lists.iter().map(|(list, access)| (&list[i], *access));
        let entry = KernelOperands::new(tensors.clone());
        let first = entry.meta(0);
        let mut is_line = first.is_non_overlapping_and_dense();
        for arg in 1..lists.len() {
            let other = entry.meta(arg);
            torch_check!(
                other.sizes() == first.sizes() && other.dtype() == first.dtype(),
                "a parameter, its gradient and its state must have the same size and type, but got \
                 {:?} of {} and {:?} of {}",
                first.sizes(),
                first.dtype(),
                other.sizes(),
                other.dtype()
            );
            torch_check!(
                other.device() == first.device(),
                "Expected all tensors to be on the same device, but found at least two devices, {} \
                 and {}!",
                first.device(),
                other.device()
            );
            is_line &= share_strides(first, other) && !(0..arg).any(|i| are_shifted(entry.meta(i), other));
        }
        if is_line {
            operands.push(entry);
            continue;
        }
        let mut lines = Vec::with_capacity(lists.len());
        for (tensor, access) in tensors {
            let line = ops::clone::call(tensor, Some(MemoryFormat::Contiguous))?;
            if access == Access::Write {
                copies.push((tensor, line.shallow_clone()));
            }
            lines.push((line, access));
        }
        operands.push(KernelOperands::new(lines.iter().map(|(line, access)| (line, *access))));
    }
    kernel(&operands)?;
    for (tensor, line) in copies {
        ops::copy_::call(tensor, &line, false)?;
    }
    Ok(())
}

/// Whether a scaled loss had gradients that are infinite or NaN, so that the step must not happen.
pub(crate) fn is_skipped(found_inf: Option<&Tensor>) -> Result<bool> {
    Ok(found_inf.map(number_of).transpose()? == Some(1.0))
}

/// The number in a tensor with one element. Unlike `item`, it costs next to nothing for `f32` on the
/// CPU, which is what optimizers count their steps with.
pub(crate) fn number_of(tensor: &Tensor) -> Result<f64> {
    if tensor.is_cpu() && tensor.numel() == 1 && tensor.dtype() == torch2rust_c10::ScalarType::Float
    {
        return tensor.try_with_data(|data: &[f32]| f64::from(data[0]));
    }
    ops::item::call(tensor)?.to()
}
