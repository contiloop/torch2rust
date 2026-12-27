// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/ForeachUtils.h (missing: can_use_fast_route, _group_tensors_by_first_tensors_device_and_dtype)

//! What operators have in common that take several lists of tensors.

use crate::{KernelOperands, Tensor, ops};
use std::{collections::HashSet, sync::Arc};
use torch2rust_c10::{Access, MemoryFormat, Result, Scalar, ScalarType, TensorMeta, torch_check};

/// The kernels of the operators that update the parameters of an optimizer in one pass.
///
/// Each entry of `operands` has the tensors of one parameter. They have the same size and type, and
/// their elements lie in memory in the same order without gaps, so that a kernel can treat them as
/// lines. Entries can be empty.
pub trait FusedKernels {
    /// The operands are the parameter, its gradient, and with momentum the buffer.
    fn sgd(operands: &[KernelOperands], step: &super::fused_sgd::SgdStep) -> Result<()>;

    /// The operands are the parameter, its gradient, the averages of the gradient and of its square,
    /// and with `amsgrad` the maximum of the latter. The operands of [`Counts::OnDevice`] follow.
    fn adam(
        operands: &[KernelOperands],
        counts: Counts<super::fused_adam::BiasCorrection>,
        step: &super::fused_adam::AdamStep,
    ) -> Result<()>;

    /// The operands are the parameter, its gradient and the sum of the squares of its gradients. Those of
    /// [`Counts::OnDevice`] follow. A number is the learning rate after its decay.
    fn adagrad(
        operands: &[KernelOperands],
        counts: Counts<f64>,
        step: &super::fused_adagrad::AdagradStep,
    ) -> Result<()>;
}

/// Where a kernel finds the number of steps that a parameter has taken.
#[derive(Debug, Clone, Copy)]
pub enum Counts<'a, T> {
    /// What follows from it, for each parameter.
    Numbers(&'a [T]),
    /// In the memory of the GPU, because reading it would wait for all commands before. The last
    /// operands are the count and, if it is a tensor there as well, the learning rate. Each has one
    /// `f32`.
    OnDevice { has_lr: bool },
}

/// The tensors with one number for each parameter that a kernel for the GPU reads itself, if there are
/// any.
pub(crate) fn counts_on_device<'a>(
    params: &[Tensor],
    state_steps: &'a [Tensor],
    lr: Option<&'a Tensor>,
) -> Result<Option<Vec<&'a [Tensor]>>> {
    let Some(first) = params.first() else { return Ok(None) };
    let device = first.device();
    torch_check!(params.iter().all(|p| p.device() == device), "params must be on the same device");
    for scalar in state_steps.iter().chain(lr) {
        torch_check!(
            scalar.is_cpu() || scalar.device() == device,
            "the step and learning rate must be on the CPU or on the same device as the params"
        );
    }
    let is_ready = |tensor: &Tensor| {
        !tensor.is_cpu() && tensor.numel() == 1 && tensor.dtype() == ScalarType::Float
    };
    if state_steps.is_empty() || !state_steps.iter().all(is_ready) {
        return Ok(None);
    }
    let lr = lr.filter(|tensor| is_ready(tensor));
    Ok(Some([state_steps].into_iter().chain(lr.map(std::slice::from_ref)).collect()))
}

/// For tensors without memory.
pub(crate) struct NoKernels;

impl FusedKernels for NoKernels {
    fn sgd(_: &[KernelOperands], _: &super::fused_sgd::SgdStep) -> Result<()> {
        Ok(())
    }

    fn adam(
        _: &[KernelOperands],
        _: Counts<super::fused_adam::BiasCorrection>,
        _: &super::fused_adam::AdamStep,
    ) -> Result<()> {
        Ok(())
    }

    fn adagrad(
        _: &[KernelOperands],
        _: Counts<f64>,
        _: &super::fused_adagrad::AdagradStep,
    ) -> Result<()> {
        Ok(())
    }
}

/// Refuses an empty list (`check_foreach_api_restrictions` for one list).
pub(crate) fn check_foreach_api_restrictions(tensors: &[Tensor]) -> Result<()> {
    torch_check!(!tensors.is_empty(), "Tensor list must have at least one tensor.");
    Ok(())
}

/// What a list next to the first one has: tensors, or a number for each tensor.
pub(crate) trait ForeachItem {
    /// The error for two lists of these lengths.
    fn check(first: usize, own: usize) -> Result<()>;
}

impl ForeachItem for Tensor {
    fn check(first: usize, own: usize) -> Result<()> {
        torch_check!(own > 0, "Tensor list must have at least one tensor.");
        torch_check!(
            first == own,
            "Tensor lists must have the same number of tensors, got {first} and {own}"
        );
        Ok(())
    }
}

impl ForeachItem for Scalar {
    fn check(first: usize, own: usize) -> Result<()> {
        torch_check!(first == own, "Tensor list must have same number of elements as scalar list.");
        Ok(())
    }
}

pub(crate) fn check_same_number<T: ForeachItem>(tensors: &[Tensor], items: &[T]) -> Result<()> {
    T::check(tensors.len(), items.len())
}

/// The elements of a tensor in place of a list of numbers.
pub(crate) fn convert_tensor_to_scalar_list(
    scalars: &Tensor,
    expected: usize,
) -> Result<Vec<Scalar>> {
    let device = scalars.device();
    torch_check!(scalars.is_cpu(), "Expected scalars to be on CPU, got {device} instead.");
    torch_check!(
        scalars.is_contiguous(MemoryFormat::Contiguous),
        "Expected scalars to be contiguous."
    );
    torch_check!(
        scalars.dim() == 1,
        "Expected packed scalar Tensor to be of dimension 1. Got {} instead.",
        scalars.dim()
    );
    torch_check!(
        scalars.numel() == expected as i64,
        "Expected length of scalars to match input of length {expected} but got {} instead.",
        scalars.numel()
    );
    ops::unbind::call(scalars, 0)?.iter().map(ops::item::call).collect()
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

/// A scalar is read by every lane. Snapshot it before the first update
/// if any parameter, gradient or state will write its storage. A shared
/// learning rate needs just one snapshot for the entire list.
fn independent_numbers(
    lists: &[(&[Tensor], Access)],
    numbers: &[&[Tensor]],
) -> Result<Vec<Vec<Tensor>>> {
    if numbers.is_empty() {
        return Ok(Vec::new());
    }
    let writes: HashSet<_> = lists
        .iter()
        .filter(|(_, access)| *access == Access::Write)
        .flat_map(|(list, _)| list.iter())
        .filter_map(|tensor| tensor.try_storage().ok())
        .map(|storage| Arc::as_ptr(storage.as_arc()))
        .collect();
    let params = lists[0].0;
    let mut result = Vec::with_capacity(numbers.len());
    for list in numbers {
        torch_check!(list.len() == params.len() || list.len() == 1, "invalid scalar list length");
        let mut values = Vec::with_capacity(list.len());
        for number in *list {
            torch_check!(
                number.numel() == 1 && number.dtype() == ScalarType::Float,
                "expected one float32 value for each step or learning rate"
            );
            let aliases_write =
                number.try_storage().is_ok_and(|s| writes.contains(&Arc::as_ptr(s.as_arc())));
            let value = if aliases_write {
                ops::clone::call(number, Some(MemoryFormat::Contiguous))?
            } else {
                number.shallow_clone()
            };
            values.push(value);
        }
        result.push(values);
    }
    Ok(result)
}

/// Calls a kernel with the operands of each parameter. `lists` has for each kind of operand one tensor
/// per parameter. `numbers` has tensors with one element for each parameter or for all of them.
///
/// The original leaves it to the caller that a gradient has the strides of its parameter, and mixes up
/// the elements otherwise. Here such tensors get copies.
pub fn with_fused_operands(
    lists: &[(&[Tensor], Access)],
    numbers: &[&[Tensor]],
    kernel: impl FnOnce(&[KernelOperands]) -> Result<()>,
) -> Result<()> {
    torch_check!(!lists.is_empty(), "missing parameter list");
    let count = lists[0].0.len();
    torch_check!(lists.iter().all(|(list, _)| list.len() == count), "invalid operand list length");
    let numbers = independent_numbers(lists, numbers)?;
    let mut operands = Vec::with_capacity(count);
    let mut copies = Vec::new();
    for i in 0..count {
        let tensors = lists.iter().map(|(list, access)| (&list[i], *access));
        let numbers = numbers.iter().map(|list| (&list[i % list.len()], Access::Read));
        let entry = KernelOperands::new(tensors.clone().chain(numbers.clone()));
        let first = entry.meta(0);
        for arg in lists.len()..entry.len() {
            let number = entry.meta(arg);
            torch_check!(
                number.device() == first.device(),
                "expected step and learning rate on {}, got {}",
                first.device(),
                number.device()
            );
        }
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
            is_line &=
                share_strides(first, other) && !(0..arg).any(|i| are_shifted(entry.meta(i), other));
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
        let lines = lines.iter().map(|(line, access)| (line.meta(), *access));
        let numbers = numbers.map(|(number, access)| (number.meta(), access));
        operands.push(KernelOperands::from_metas(lines.chain(numbers)));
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
    if tensor.is_cpu() && tensor.numel() == 1 && tensor.dtype() == ScalarType::Float {
        return tensor.try_with_data(|data: &[f32]| f64::from(data[0]));
    }
    ops::item::call(tensor)?.to()
}
