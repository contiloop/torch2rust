// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/ForeachUtils.h (missing: can_use_fast_route, _group_tensors_by_first_tensors_device_and_dtype)

//! What operators have in common that take several lists of tensors.

use crate::memory_overlap::assert_no_internal_overlap;
use crate::{KernelOperands, Tensor, ops};
use std::{collections::BTreeSet, sync::Arc};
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

/// A read and a write can use the same element in the same lane. Two
/// writes need distinct outputs, even when they begin at the same place.
fn needs_copy(row: &KernelOperands, i: usize, j: usize) -> bool {
    let (a, b) = (row.meta(i), row.meta(j));
    if !matches!((a.storage(), b.storage()), (Ok(a), Ok(b)) if a.is_alias_of(b)) {
        return false;
    }
    let distance = (a.storage_offset() - b.storage_offset()).abs();
    distance < a.numel()
        && (distance != 0 || (row.access(i) == Access::Write && row.access(j) == Access::Write))
}

/// Every lane reads a broadcast scalar. Use the same metadata for alias
/// checks and dispatch, since set_data can replace storage without changing
/// the shape. Copy a shared learning rate just once before any update.
fn bind_numbers(rows: &mut [KernelOperands], numbers: &[&[Tensor]]) -> Result<()> {
    if numbers.is_empty() || rows.is_empty() {
        return Ok(());
    }
    // Pointer identity is enough. A hash table here brings out-of-line
    // SSE2 calls into the unoptimized ATen part of CPU kernel tests.
    let mut writes = BTreeSet::new();
    for row in rows.iter() {
        for i in 0..row.len() {
            if row.access(i) == Access::Write
                && let Ok(storage) = row.meta(i).storage()
            {
                writes.insert(Arc::as_ptr(storage.as_arc()));
            }
        }
    }
    for list in numbers {
        torch_check!(list.len() == rows.len() || list.len() == 1, "invalid scalar list length");
        for (number, batch) in list.iter().zip(rows.chunks_mut(rows.len() / list.len())) {
            let mut meta = number.meta();
            if meta.storage().is_ok_and(|s| writes.contains(&Arc::as_ptr(s.as_arc()))) {
                meta = ops::clone::call(number, Some(MemoryFormat::Contiguous))?.meta();
            }
            torch_check!(
                meta.numel() == 1 && meta.dtype() == ScalarType::Float,
                "expected one float32 value for each step or learning rate"
            );
            for row in batch {
                torch_check!(
                    meta.device() == row.meta(0).device(),
                    "expected step and learning rate on the same device as the parameter"
                );
                row.push_read(meta.clone());
            }
        }
    }
    Ok(())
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
    let mut operands = Vec::with_capacity(count);
    let mut copies = Vec::new();
    for i in 0..count {
        let tensors = lists.iter().map(|(list, access)| (&list[i], *access));
        let entry = KernelOperands::new(tensors.clone());
        let first = entry.meta(0);
        torch_check!(first.device() == lists[0].0[0].device(), "params must be on the same device");
        for arg in 0..entry.len() {
            if entry.access(arg) == Access::Write {
                assert_no_internal_overlap(entry.meta(arg))?;
            }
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
            is_line &= share_strides(first, other) && !(0..arg).any(|i| needs_copy(&entry, i, arg));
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
        operands.push(KernelOperands::from_metas(lines));
    }
    bind_numbers(&mut operands, numbers)?;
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
