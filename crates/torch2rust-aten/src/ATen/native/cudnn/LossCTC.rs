// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cudnn/LossCTC.cpp

//! CUDA CTC compatibility operators. Compute the costs and saved raw gradient
//! with the native Rust recurrence. No vendor library or CPU fallback.
use super::loss_ctc;
use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, ScalarType, torch_check, torch_check_not_implemented};

fn compatible(x: &Tensor, y: &Tensor, blank: i64) -> Result<bool> {
    torch_check_not_implemented!(x.device().is_cuda(), "CUDA CTC requires CUDA log probabilities");
    Ok(blank == 0
        && x.dim() == 3
        && x.dtype() == ScalarType::Float
        && y.dim() == 1
        && y.dtype() == ScalarType::Int
        && y.is_contiguous(MemoryFormat::Contiguous))
}

pub fn use_list(x: &Tensor, y: &Tensor, times: &[i64], sizes: &[i64], blank: i64) -> Result<bool> {
    if !compatible(x, y, blank)? || !y.device().is_cpu() {
        return Ok(false);
    }
    let batch = x.try_size(1)? as usize;
    let steps = x.try_size(0)?;
    // Upstream reads times[b] using the length of sizes before checking both.
    Ok(times.len() == batch
        && sizes.len() == batch
        && times.iter().all(|&t| t == steps)
        && sizes.iter().all(|&s| (0..256).contains(&s) && s <= steps))
}

pub fn use_tensor(
    x: &Tensor,
    y: &Tensor,
    times: &Tensor,
    sizes: &Tensor,
    blank: i64,
) -> Result<bool> {
    if !compatible(x, y, blank)? {
        return Ok(false);
    }
    let batch = x.try_size(1)?;
    for t in [times, sizes] {
        if t.dtype() != ScalarType::Int || t.dim() > 1 || t.numel() != batch {
            return Ok(false);
        }
    }
    let times = ops::reshape::call(&times.try_to(x.device())?, &[batch])?;
    let sizes = ops::reshape::call(&sizes.try_to(x.device())?, &[batch])?;
    let valid = ops::logical_and::call(
        &sizes.try_ge_scalar(0)?,
        &ops::lt_scalar::call(&sizes, 256.into())?,
    )?;
    let valid = ops::logical_and::call(&valid, &ops::le::call(&sizes, &times)?)?;
    let valid = ops::logical_and::call(&valid, &times.try_le_scalar(x.try_size(0)?)?)?;
    ops::all::call(&valid)?.try_item()?.to::<bool>()
}

/// Device-independent recurrence shared by both CUDA schemas. Kept separate
/// from eligibility checks so its raw gradient can be verified on CPU.
pub fn costs_and_gradient(
    x: &Tensor,
    y: &Tensor,
    times: &Tensor,
    sizes: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (loss, alpha) = loss_ctc::forward_tensor(x, y, times, sizes, 0, false)?;
    let ones = ops::ones_like::call(&loss, None, None, None, None, None)?;
    let grad = loss_ctc::backward_tensor(&ones, x, y, times, sizes, &loss, &alpha, 0, false)?;
    Ok((loss, grad))
}

pub fn list(
    x: &Tensor,
    y: &Tensor,
    times: &[i64],
    sizes: &[i64],
    blank: i64,
    _deterministic: bool,
    _zero: bool,
) -> Result<(Tensor, Tensor)> {
    torch_check!(use_list(x, y, times, sizes, blank)?, "invalid CUDA CTC inputs or lengths");
    let times = Tensor::try_from_slice(times, [times.len() as i64])?;
    let sizes = Tensor::try_from_slice(sizes, [sizes.len() as i64])?;
    costs_and_gradient(x, y, &times, &sizes)
}

pub fn tensor(
    x: &Tensor,
    y: &Tensor,
    times: &Tensor,
    sizes: &Tensor,
    blank: i64,
    _deterministic: bool,
    _zero: bool,
) -> Result<(Tensor, Tensor)> {
    torch_check!(use_tensor(x, y, times, sizes, blank)?, "invalid CUDA CTC inputs or lengths");
    costs_and_gradient(x, y, times, sizes)
}
