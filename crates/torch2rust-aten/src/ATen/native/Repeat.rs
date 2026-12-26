// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/Repeat.cpp
//   replaced aten/src/ATen/native/Repeat.h
//   replaced aten/src/ATen/native/cuda/Repeat.cu

use crate::{Tensor, ops};
use torch2rust_c10::{
    MemoryFormat, Result, ScalarType, maybe_wrap_dim, torch_check, torch_check_not_implemented,
};

// A scan with logarithmic depth, using only device operations on GPUs.
fn scan(input: &Tensor) -> Result<Tensor> {
    if input.is_cpu() {
        return ops::cumsum::call(input, 0, Some(ScalarType::Long));
    }
    let mut sum = input.try_to(ScalarType::Long)?;
    let n = input.numel();
    let mut step = 1;
    while step < n {
        let head = ops::narrow::call(&sum, 0, 0, step)?;
        let tail = ops::narrow::call(&sum, 0, step, n - step)?;
        let previous = ops::narrow::call(&sum, 0, 0, n - step)?;
        sum = ops::cat::call(&[head, tail.try_add(&previous)?], 0)?;
        step = step.saturating_mul(2);
    }
    Ok(sum)
}

// Each end position increments the index of all subsequent elements. Equal
// positions combine before the scan, accounting for any runs of zero repeats.
pub fn repeat_interleave(repeats: &Tensor, output_size: Option<i64>) -> Result<Tensor> {
    torch_check_not_implemented!(
        matches!(repeats.dtype(), ScalarType::Int | ScalarType::Long),
        "repeat_interleave not implemented for {}",
        repeats.dtype()
    );
    torch_check!(repeats.dim() == 1, "repeat_interleave only accept 1D vector as repeat");
    if repeats.numel() == 0 {
        return ops::clone::call(repeats, Some(MemoryFormat::Contiguous));
    }
    if repeats.is_meta() {
        let size = output_size.ok_or_else(|| {
            torch2rust_c10::torch_error!(Runtime, "repeat_interleave requires output_size on meta")
        })?;
        return ops::new_empty::call(repeats, &[size], None, None, None, None);
    }
    let ends = scan(repeats)?;
    let total = ops::item::call(&ops::select::call(&ends, 0, -1)?)?.to::<i64>()?;
    torch_check!(
        output_size.is_none_or(|s| s == total),
        "allocated size does not match required size"
    );
    torch_check!(
        total >= 0 && !ops::item::call(&repeats.try_lt_scalar(0)?.try_any()?)?.to::<bool>()?,
        "repeats can not be negative"
    );
    let bins = total.checked_add(1).ok_or_else(|| {
        torch2rust_c10::torch_error!(Runtime, "repeat_interleave output size overflow")
    })?;
    let changes =
        ops::zeros::call(&[bins], Some(ScalarType::Long), None, Some(repeats.device()), None)?;
    let ones = ops::ones_like::call(&ends, None, None, None, None, None)?;
    ops::scatter_add_::call(&changes, 0, &ends, &ones)?;
    let result = scan(&ops::narrow::call(&changes, 0, 0, total)?)?;
    result.try_to(repeats.dtype())
}

fn input_for(x: &Tensor, dim: Option<i64>) -> Result<(Tensor, i64)> {
    match dim {
        Some(d) => Ok((x.shallow_clone(), maybe_wrap_dim(d, x.dim(), true)?)),
        None => Ok((ops::flatten::call(x, 0, -1)?, 0)),
    }
}

pub fn repeat_interleave_tensor(
    x: &Tensor,
    repeats: &Tensor,
    dim: Option<i64>,
    output: Option<i64>,
) -> Result<Tensor> {
    let (x, dim) = input_for(x, dim)?;
    let len = x.try_size(dim)?;
    torch_check!(repeats.dim() <= 1, "repeats must be 0-dim or 1-dim tensor");
    torch_check!(
        repeats.numel() == 1 || repeats.numel() == len,
        "repeats must have the same size as input along dim"
    );
    let reps = ops::expand::call(&ops::reshape::call(repeats, &[-1])?, &[len], false)?;
    let index = ops::repeat_interleave::call(&reps, output)?;
    ops::index_select::call(&x, dim, &index)
}

pub fn repeat_interleave_int(
    x: &Tensor,
    repeats: i64,
    dim: Option<i64>,
    output: Option<i64>,
) -> Result<Tensor> {
    let (x, dim) = input_for(x, dim)?;
    torch_check!(repeats >= 0, "Repeats must be non-negative");
    let expanded = ops::unsqueeze::call(&x, dim + 1)?;
    let mut shape = expanded.sizes();
    shape[(dim + 1) as usize] = repeats;
    torch_check!(
        output.is_none_or(|n| shape[dim as usize].checked_mul(repeats) == Some(n)),
        "repeat_interleave: Invalid output_size"
    );
    let view = ops::expand::call(&expanded, &shape, false)?;
    ops::flatten::call(&ops::clone::call(&view, Some(MemoryFormat::Contiguous))?, dim, dim + 1)
}
