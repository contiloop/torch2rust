// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/Unique.cpp
//   replaced aten/src/ATen/native/cuda/Unique.cu
//   replaced aten/src/ATen/native/mps/operations/Unique.mm

//! Sort rows, flag changes, and prefix-sum the flags to number runs.

use crate::{Tensor, ops};
use torch2rust_c10::{
    Result, ScalarType, maybe_wrap_dim, torch_check, torch_check_not_implemented,
};

pub fn unique(x: &Tensor, _sorted: bool, inverse: bool) -> Result<(Tensor, Tensor)> {
    let (values, inv, _) = groups(x, None, false, inverse, false)?;
    Ok((values, inv))
}

pub fn unique_consecutive_cpu(
    x: &Tensor,
    inverse: bool,
    counts: bool,
    dim: Option<i64>,
) -> Result<(Tensor, Tensor, Tensor)> {
    // Unique.cpp chooses its flat kernel before wrapping the dimension.
    // An explicit -1 and unique_dim_consecutive always use the row kernel.
    let dim = dim.filter(|&d| d != 0 || x.dim() != 1);
    groups(x, dim, true, inverse, counts)
}

pub fn groups(
    x: &Tensor,
    dim: Option<i64>,
    consecutive: bool,
    inverse: bool,
    counts: bool,
) -> Result<(Tensor, Tensor, Tensor)> {
    torch_check_not_implemented!(
        !x.is_complex(),
        "unique not implemented for {} on {}",
        x.dtype(),
        x.device()
    );
    let device = Some(x.device());
    let long = Some(ScalarType::Long);
    let empty = || ops::empty::call(&[0], long, None, device, None, None);
    let dim = dim.map(|d| maybe_wrap_dim(d, x.dim(), false)).transpose()?;
    let input = match dim {
        Some(d) => ops::movedim_int::call(x, d, 0)?,
        None => ops::reshape::call(x, &[-1])?,
    };
    let mut shape = input.sizes();
    let n = shape[0];
    if input.numel() == 0 {
        torch_check!(
            n == 0 && !shape[1..].contains(&0),
            "unique cannot be applied to an unselected zero-sized dimension"
        );
        let values = if dim.is_some() { x.sizes() } else { shape };
        let result = ops::empty::call(&values, Some(x.dtype()), None, device, None, None)?;
        // UniqueCub allocates the input-shaped inverse even when it was not requested.
        let inv = if dim.is_none() && (inverse || x.device().is_cuda()) {
            ops::reshape::call(&empty()?, &x.sizes())?
        } else {
            empty()?
        };
        return Ok((result, inv, empty()?));
    }
    let rows = ops::reshape::call(&input, &[n, -1])?;
    let mut perm = ops::arange::call(n.into(), long, None, device, None)?;
    // Stable sorts from the least significant column give lexicographic order.
    // Each pass sorts all rows together. Flat inputs take just one pass.
    if !consecutive {
        for col in (0..rows.try_size(1)?).rev() {
            let keys = ops::index_select::call(&ops::select::call(&rows, 1, col)?, 0, &perm)?;
            let order = ops::sort_stable::call(&keys, Some(true), 0, false)?.1;
            perm = ops::index_select::call(&perm, 0, &order)?;
        }
    }
    let sorted = ops::index_select::call(&rows, 0, &perm)?;
    let previous = ops::narrow::call(&sorted, 0, 0, n - 1)?;
    let next = ops::narrow::call(&sorted, 0, 1, n - 1)?;
    let different = ops::any_dim::call(&previous.try_ne(&next)?, 1, false)?;
    let first = ops::ones::call(&[1], Some(ScalarType::Bool), None, device, None)?;
    let flags = ops::cat::call(&[first, different], 0)?;
    let starts = ops::reshape::call(&ops::nonzero::call(&flags)?, &[-1])?;
    let values = if let Some(d) = dim
        && x.device().is_cuda()
    {
        // Unique.cu gathers from the original axis, producing contiguous output.
        let indices = ops::index_select::call(&perm, 0, &starts)?;
        ops::index_select::call(x, d, &indices)?
    } else {
        let distinct = ops::index_select::call(&sorted, 0, &starts)?;
        shape[0] = starts.numel();
        let values = ops::reshape::call(&distinct, &shape)?;
        if let Some(d) = dim { ops::movedim_int::call(&values, 0, d)? } else { values }
    };
    // The CPU dim kernel always supplies both auxiliaries, even if hidden by Python.
    let both = dim.is_some() && x.device().is_cpu();
    let inv = if inverse || both {
        let groups = ops::cumsum::call(&flags, 0, long)?.try_sub_scalar(1)?;
        let inv = ops::empty_like::call(&groups, None, None, None, None, None)?;
        ops::scatter_::call(&inv, 0, &perm, &groups)?;
        if dim.is_some() { inv } else { ops::reshape::call(&inv, &x.sizes())? }
    } else {
        empty()?
    };
    let counts = if counts || both {
        let end = ops::full::call(&[1], n.into(), long, None, device, None)?;
        let edges = ops::cat::call(&[starts.shallow_clone(), end], 0)?;
        ops::narrow::call(&edges, 0, 1, starts.numel())?.try_sub(&starts)?
    } else {
        empty()?
    };
    Ok((values, inv, counts))
}
