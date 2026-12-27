// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/EmbeddingBag.cpp (missing: sparse gradients)

//! Dense bags expressed in device tensor operations. Direct backward calls
//! cannot assume that their metadata came from a successful forward call.
#![allow(clippy::too_many_arguments)]

use crate::variable_hooks_interface::{get_variable_hooks, has_variable_hooks};
use crate::{Tensor, ops};
use torch2rust_c10::{DeviceType, Result, ScalarType, torch_check, torch_check_not_implemented};

type Bags = (Tensor, Tensor, Tensor, Tensor);

fn zeros(x: &Tensor, shape: &[i64], kind: ScalarType) -> Result<Tensor> {
    ops::zeros::call(shape, Some(kind), None, Some(x.device()), None)
}

fn positions(x: &Tensor, n: i64) -> Result<Tensor> {
    ops::arange::call(n.into(), Some(ScalarType::Long), None, Some(x.device()), None)
}

fn integer(x: &Tensor, t: &Tensor) -> Result<()> {
    torch_check!(
        t.device() == x.device() && matches!(t.dtype(), ScalarType::Long | ScalarType::Int),
        "expected int32 or int64 indices on the same device"
    );
    Ok(())
}

fn bounds(t: &Tensor, n: i64) -> Result<()> {
    if !t.is_meta() && t.numel() > 0 {
        let lo = ops::min::call(t)?.try_item()?.to::<i64>()?;
        let hi = ops::max::call(t)?.try_item()?.to::<i64>()?;
        torch_check!(lo >= 0 && hi < n, "index out of range in embedding_bag");
    }
    Ok(())
}

fn all(t: &Tensor) -> Result<bool> {
    ops::all::call(t)?.try_item()?.to::<bool>()
}

fn validate(
    x: &Tensor,
    indices: &Tensor,
    rows: i64,
    mode: i64,
    weights: Option<&Tensor>,
    padding: i64,
) -> Result<()> {
    torch_check!(x.dim() == 2 && x.dtype().is_floating_type(), "expected a floating point matrix");
    torch_check!(
        rows >= 0 && padding >= -1 && padding < rows,
        "padding_idx must be within the number of embeddings"
    );
    torch_check!((0..=2).contains(&mode), "invalid embedding_bag mode");
    integer(x, indices)?;
    torch_check!(indices.dim() == 1, "indices must be 1D");
    bounds(indices, rows)?;
    if let Some(w) = weights {
        torch_check!(
            mode == 0
                && w.device() == x.device()
                && w.dtype() == x.dtype()
                && w.is_same_size(indices),
            "per_sample_weights must match indices and weight and require sum mode"
        );
    }
    Ok(())
}

fn mapping(indices: &Tensor, offsets: &Tensor, bags: i64) -> Result<Tensor> {
    integer(indices, offsets)?;
    let n = indices.numel();
    let m = offsets.numel();
    torch_check!(
        offsets.dim() == 1 && bags >= 0 && (m == bags || m - 1 == bags) && (bags > 0 || n == 0),
        "invalid number of offsets"
    );
    if offsets.is_meta() {
        return zeros(indices, &[n], ScalarType::Long);
    }
    if m == 0 {
        return zeros(indices, &[0], ScalarType::Long);
    }
    let o = offsets.try_to(ScalarType::Long)?;
    torch_check!(
        ops::select::call(&o, 0, 0)?.try_item()?.to::<i64>()? == 0,
        "offsets[0] has to be 0"
    );
    let last = ops::select::call(&o, 0, m - 1)?.try_item()?.to::<i64>()?;
    torch_check!(last <= n && (m == bags || last == n), "invalid final offset");
    let left = ops::narrow::call(&o, 0, 0, m - 1)?;
    let right = ops::narrow::call(&o, 0, 1, m - 1)?;
    torch_check!(all(&ops::le::call(&left, &right)?)?, "offsets must be non-decreasing");
    let ends = ops::narrow::call(&o, 0, 0, bags)?;
    ops::searchsorted::call(&ends, &positions(indices, n)?, false, true, None, None)?
        .try_sub_scalar(1)
}

fn column(t: &Tensor) -> Result<Tensor> {
    ops::unsqueeze::call(t, 1)
}
fn counts(map: &Tensor, active: &Tensor, bags: i64) -> Result<Tensor> {
    let zeros = zeros(map, &[bags], ScalarType::Long)?;
    ops::scatter_add::call(&zeros, 0, map, &active.try_to(ScalarType::Long)?)
}

pub fn embedding_bag(
    weight: &Tensor,
    indices: &Tensor,
    offsets: &Tensor,
    scale: bool,
    mode: i64,
    sparse: bool,
    weights: Option<&Tensor>,
    last: bool,
) -> Result<Bags> {
    embedding_bag_padding_idx(weight, indices, offsets, scale, mode, sparse, weights, last, None)
}

pub fn embedding_bag_padding_idx(
    weight: &Tensor,
    indices: &Tensor,
    offsets: &Tensor,
    scale: bool,
    mode: i64,
    sparse: bool,
    weights: Option<&Tensor>,
    last: bool,
    padding: Option<i64>,
) -> Result<Bags> {
    let rows = weight.try_size(0)?;
    let pad = if let Some(p) = padding {
        torch_check!(
            (-rows..rows).contains(&p),
            "padding_idx must be within the number of embeddings"
        );
        if p < 0 { p + rows } else { p }
    } else {
        -1
    };
    let needs_grad = weight.requires_grad()
        || weights.is_some_and(Tensor::requires_grad)
        || (has_variable_hooks() && get_variable_hooks().is_ok_and(|h| h.has_forward_grad(weight)));
    if needs_grad {
        ops::_embedding_bag::call(weight, indices, offsets, scale, mode, sparse, weights, last, pad)
    } else {
        ops::_embedding_bag_forward_only::call(
            weight, indices, offsets, scale, mode, sparse, weights, last, pad,
        )
    }
}

pub fn forward_only(
    weight: &Tensor,
    indices: &Tensor,
    offsets: &Tensor,
    scale: bool,
    mode: i64,
    sparse: bool,
    weights: Option<&Tensor>,
    last: bool,
    pad: i64,
) -> Result<Bags> {
    let (out, map, sizes, max) =
        forward(weight, indices, offsets, scale, mode, sparse, weights, last, pad)?;
    // CPU sum without backward keeps both auxiliary vectors at offsets.size().
    if weight.device().is_cpu() && mode == 0 && last {
        let sizes = zeros(indices, &offsets.sizes(), sizes.dtype())?;
        let max = ops::clone::call(&sizes, None)?;
        return Ok((out, map, sizes, max));
    }
    Ok((out, map, sizes, max))
}

pub fn forward(
    weight: &Tensor,
    indices: &Tensor,
    offsets: &Tensor,
    _scale: bool,
    mode: i64,
    sparse: bool,
    weights: Option<&Tensor>,
    last: bool,
    pad: i64,
) -> Result<Bags> {
    torch_check_not_implemented!(!sparse, "sparse embedding bag gradients are not implemented");
    validate(weight, indices, weight.try_size(0)?, mode, weights, pad)?;
    let bags = offsets.numel() - i64::from(last);
    let width = weight.try_size(1)?;
    let map = mapping(indices, offsets, bags)?;
    let kind = if indices.dtype() == offsets.dtype() { indices.dtype() } else { ScalarType::Long };
    let empty = || zeros(indices, &[0], kind);
    let shape = [bags, width];
    let out = zeros(weight, &shape, weight.dtype())?;
    if weight.is_meta() {
        let sizes = zeros(indices, &[offsets.numel()], kind)?;
        let max = if mode == 2 { zeros(indices, &shape, kind)? } else { empty()? };
        return Ok((out, map.try_to(kind)?, sizes, max));
    }
    let ids = indices.try_to(ScalarType::Long)?;
    let active = ops::ne_scalar::call(&ids, pad.into())?;
    let sizes = counts(&map, &active, bags)?;
    let rows = ops::index_select::call(weight, 0, &ids)?;
    let scatter = ops::expand::call(&column(&map)?, &rows.sizes(), false)?;
    let (output, max) = if mode == 2 {
        let rows =
            ops::where_scalarother::call(&column(&active)?, &rows, f64::NEG_INFINITY.into())?;
        let values = ops::scatter_reduce::call(&out, 0, &scatter, &rows, "amax", false)?;
        let valid = column(&sizes.try_gt_scalar(0)?)?;
        let values = ops::where_scalarother::call(&valid, &values, 0.into())?;
        // Resolve ties by the first occurrence, not by the smallest row number.
        let equal = ops::eq::call(&rows, &ops::index_select::call(&values, 0, &map)?)?;
        let winner = ops::logical_and::call(&equal, &column(&active)?)?;
        let n = ids.numel();
        let pos = column(&positions(indices, n)?)?;
        let candidates = ops::where_scalarother::call(&winner, &pos, n.into())?;
        let first = ops::scatter_reduce::call(
            &zeros(indices, &shape, ScalarType::Long)?,
            0,
            &scatter,
            &candidates,
            "amin",
            false,
        )?;
        let padded = ops::constant_pad_nd::call(&ids, &[0, 1], 0.into())?;
        let winners = ops::index_select::call(&padded, 0, &ops::reshape::call(&first, &[-1])?)?;
        let winners = ops::reshape::call(&winners, &shape)?;
        let missing = if weight.device().is_cuda() { -1 } else { 0 };
        (
            values,
            Some(ops::where_scalarother::call(&valid, &winners, missing.into())?.try_to(kind)?),
        )
    } else {
        let rows = if let Some(w) = weights { rows.try_mul(&column(w)?)? } else { rows };
        let rows = ops::where_scalarother::call(&column(&active)?, &rows, 0.into())?;
        let sum = ops::scatter_add::call(&out, 0, &scatter, &rows)?;
        let y = if mode == 1 {
            sum.try_div(&column(&ops::clamp_min::call(&sizes, 1.into())?)?)?
        } else {
            sum
        };
        (y, None)
    };
    let cpu = weight.device().is_cpu();
    let fast = cpu
        && mode == 0
        && pad < 0
        && weight.dtype() != ScalarType::Double
        && weight.stride(1) == 1
        && weights.is_none_or(|w| w.stride(0) == 1);
    let map = if fast { empty()? } else { map.try_to(kind)? };
    let sizes =
        if cpu && mode == 0 { zeros(indices, &[bags], kind)? } else { sizes.try_to(kind)? };
    // CUDA sizes this result like offsets, even when the final offset is
    // only an end marker. Initialize the unused slot explicitly.
    let sizes = if weight.device().is_cuda() && last {
        ops::constant_pad_nd::call(&sizes, &[0, 1], 0.into())?
    } else {
        sizes
    };
    let max = match max {
        Some(t) => t,
        None if cpu => ops::clone::call(&sizes, None)?,
        None => empty()?,
    };
    Ok((output, map, sizes, max))
}

// The CPU sum fast path returns an empty offset2bag. Reconstruct it only
// from checked offsets. Nonempty maps must describe exactly those bags.
fn checked_map(grad: &Tensor, ids: &Tensor, offsets: &Tensor, map: &Tensor) -> Result<Tensor> {
    integer(grad, map)?;
    torch_check!(map.dim() == 1, "offset2bag must be a vector");
    let expected = mapping(ids, offsets, grad.try_size(0)?)?;
    if map.numel() != 0 {
        torch_check!(map.is_same_size(ids), "offset2bag size mismatch");
        if !grad.is_meta() {
            torch_check!(
                all(&ops::eq::call(map, &expected)?)?,
                "offset2bag disagrees with offsets"
            );
        }
    }
    Ok(expected)
}

pub fn backward(
    grad: &Tensor,
    ids: &Tensor,
    offsets: &Tensor,
    map: &Tensor,
    sizes: &Tensor,
    max: &Tensor,
    rows: i64,
    scale: bool,
    mode: i64,
    sparse: bool,
    weights: Option<&Tensor>,
    pad: i64,
) -> Result<Tensor> {
    torch_check_not_implemented!(!sparse, "sparse embedding bag gradients are not implemented");
    validate(grad, ids, rows, mode, weights, pad)?;
    let map = checked_map(grad, ids, offsets, map)?;
    ops::_embedding_bag_dense_backward::call(
        grad, ids, &map, sizes, max, rows, scale, mode, weights, pad,
    )
}

pub fn dense_backward(
    grad: &Tensor,
    ids: &Tensor,
    map: &Tensor,
    sizes: &Tensor,
    max: &Tensor,
    rows: i64,
    scale: bool,
    mode: i64,
    weights: Option<&Tensor>,
    pad: i64,
) -> Result<Tensor> {
    validate(grad, ids, rows, mode, weights, pad)?;
    let bags = grad.try_size(0)?;
    let width = grad.try_size(1)?;
    for t in [map, sizes, max] {
        integer(grad, t)?;
    }
    torch_check!(map.is_same_size(ids), "offset2bag size mismatch");
    // Only actual bags have a gradient. Never count the terminal offset
    // as another bag or use its size in the mean.
    let extra =
        (grad.device().is_cuda() || grad.is_meta()) && sizes.numel().checked_sub(1) == Some(bags);
    torch_check!(sizes.dim() == 1 && (sizes.numel() == bags || extra), "invalid bag_size shape");
    let prefix = extra.then(|| ops::narrow::call(sizes, 0, 0, bags)).transpose()?;
    let sizes = prefix.as_ref().unwrap_or(sizes);
    if mode == 2 {
        torch_check!(max.is_same_size(grad), "invalid maximum_indices shape");
        if !grad.device().is_cuda() && rows > 0 {
            bounds(max, rows)?;
        }
    } else {
        torch_check!(
            max.dim() == 1 && (max.numel() == 0 || max.numel() == bags),
            "invalid maximum_indices shape"
        );
    }
    bounds(map, bags)?;
    let ids = ids.try_to(ScalarType::Long)?;
    let map = map.try_to(ScalarType::Long)?;
    let active = ops::ne_scalar::call(&ids, pad.into())?;
    if !grad.is_meta() {
        if map.numel() > 1 {
            let n = map.numel() - 1;
            torch_check!(
                all(&ops::le::call(
                    &ops::narrow::call(&map, 0, 0, n)?,
                    &ops::narrow::call(&map, 0, 1, n)?
                )?)?,
                "offset2bag must be non-decreasing"
            );
        }
        let expected = counts(&map, &active, bags)?;
        let matches = all(&ops::eq::call(sizes, &expected)?)?;
        torch_check!(
            matches || (mode == 0 && all(&sizes.try_eq_scalar(0)?)?),
            "inconsistent bag_size"
        );
    }
    let out = zeros(grad, &[rows, width], grad.dtype())?;
    if grad.is_meta() || ids.numel() == 0 {
        return Ok(out);
    }
    if mode == 2 {
        let valid = column(&sizes.try_gt_scalar(0)?)?;
        let values = ops::where_scalarother::call(&valid, grad, 0.into())?;
        // CUDA uses -1 for empty and all-padding bags. Mask it before
        // indexing, then validate every winner that contributes a gradient.
        let winners = if grad.device().is_cuda() {
            let checked = ops::where_scalarother::call(&valid, max, 0.into())?;
            bounds(&checked, rows)?;
            checked
        } else {
            max.shallow_clone()
        };
        return ops::scatter_add::call(&out, 0, &winners.try_to(ScalarType::Long)?, &values);
    }
    let mut values = ops::index_select::call(grad, 0, &map)?;
    if let Some(w) = weights {
        values = values.try_mul(&column(w)?)?;
    }
    if scale && grad.device().device_type() != DeviceType::MPS {
        let ones = ops::ones_like::call(&ids, None, None, None, None, None)?;
        let freq = counts(&ids, &ones, rows)?;
        let divisor = if grad.device().is_cpu() {
            // Lossless reproduction of EmbeddingBag.cpp: counts[indices_data[i]]
            // uses the unique-row ordinal i in the sorted, repeated index list.
            let ranks = ops::cumsum::call(&freq.try_gt_scalar(0)?, 0, Some(ScalarType::Long))?
                .try_sub_scalar(1)?;
            let rank = ops::index_select::call(&ranks, 0, &ids)?;
            let selected = ops::index_select::call(&ops::sort::call(&ids, 0, false)?.0, 0, &rank)?;
            ops::index_select::call(&freq, 0, &selected)?
        } else {
            ops::index_select::call(&freq, 0, &ids)?
        };
        values = values.try_div(&column(&divisor)?)?;
    }
    if mode == 1 {
        let denom = ops::clamp_min::call(&ops::index_select::call(sizes, 0, &map)?, 1.into())?;
        values = values.try_div(&column(&denom)?)?;
    }
    let values = ops::where_scalarother::call(&column(&active)?, &values, 0.into())?;
    let index = ops::expand::call(&column(&ids)?, &values.sizes(), false)?;
    ops::scatter_add::call(&out, 0, &index, &values)
}

pub fn sample_backward(
    grad: &Tensor,
    weight: &Tensor,
    ids: &Tensor,
    offsets: &Tensor,
    map: &Tensor,
    mode: i64,
    pad: i64,
) -> Result<Tensor> {
    torch_check!(
        mode == 0
            && grad.dim() == 2
            && weight.dim() == 2
            && grad.device() == weight.device()
            && grad.dtype() == weight.dtype()
            && grad.try_size(1)? == weight.try_size(1)?,
        "invalid embedding_bag per-sample gradient"
    );
    validate(weight, ids, weight.try_size(0)?, mode, None, pad)?;
    let map = checked_map(grad, ids, offsets, map)?;
    if grad.is_meta() || ids.numel() == 0 {
        return zeros(grad, &ids.sizes(), grad.dtype());
    }
    torch_check_not_implemented!(
        !grad.device().is_cuda() || grad.dtype() != ScalarType::BFloat16,
        "\"_embedding_bag_per_sample_weights_backward_cuda\" not implemented for 'BFloat16'"
    );
    let rows = ops::index_select::call(weight, 0, ids)?;
    let g = ops::index_select::call(grad, 0, &map)?;
    let dots = ops::sum_dim_intlist::call(&g.try_mul(&rows)?, Some(&[1]), false, None)?;
    ops::where_scalarself::call(&ids.try_eq_scalar(pad)?, 0.into(), &dots)
}
