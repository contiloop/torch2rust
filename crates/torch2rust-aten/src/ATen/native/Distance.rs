// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Distance.cpp (missing: cosine_similarity)
//   merged  aten/src/ATen/native/Distance.h

//! Distances between the rows of matrices.

use super::linear_algebra_utils::{is_contiguous, linalg_broadcast_batch_dims, mt};
use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, Scalar, torch_check};

/// The kernels of a backend. All tensors are contiguous, have elements, and those that are compared have
/// the shape `[batch, rows, columns]`, or `[rows, columns]` for `pdist`. `p` is the order of the norm.
pub trait DistanceKernels {
    /// `out[b, i, j]` is the distance of the rows `x1[b, i]` and `x2[b, j]`.
    fn cdist(out: &Tensor, x1: &Tensor, x2: &Tensor, p: f64) -> Result<()>;

    /// The gradient for `x1`. `grad` and `dist` have the shape of the result of `cdist`.
    fn cdist_backward(
        out: &Tensor,
        grad: &Tensor,
        x1: &Tensor,
        x2: &Tensor,
        p: f64,
        dist: &Tensor,
    ) -> Result<()>;

    /// The distances of all pairs of rows `i < j`, those of the first row first.
    fn pdist(out: &Tensor, x: &Tensor, p: f64) -> Result<()>;

    fn pdist_backward(out: &Tensor, grad: &Tensor, x: &Tensor, p: f64, dist: &Tensor)
    -> Result<()>;
}

/// For tensors without memory.
pub(crate) struct NoDistanceKernels;

impl DistanceKernels for NoDistanceKernels {
    fn cdist(_: &Tensor, _: &Tensor, _: &Tensor, _: f64) -> Result<()> {
        Ok(())
    }
    fn cdist_backward(
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: f64,
        _: &Tensor,
    ) -> Result<()> {
        Ok(())
    }
    fn pdist(_: &Tensor, _: &Tensor, _: f64) -> Result<()> {
        Ok(())
    }
    fn pdist_backward(_: &Tensor, _: &Tensor, _: &Tensor, _: f64, _: &Tensor) -> Result<()> {
        Ok(())
    }
}

const CONTIGUOUS: MemoryFormat = MemoryFormat::Contiguous;

pub fn pairwise_distance(
    x1: &Tensor,
    x2: &Tensor,
    p: f64,
    eps: f64,
    keepdim: bool,
) -> Result<Tensor> {
    let last = x1.dim().max(x2.dim()) - 1;
    let difference = ops::sub::call(x1, x2, Scalar::Long(1))?;
    let difference = ops::add_scalar::call(&difference, Scalar::Double(eps), Scalar::Long(1))?;
    ops::norm_scalaropt_dim::call(&difference, Some(Scalar::Double(p)), &[last], keepdim)
}

pub fn pdist(x: &Tensor, p: f64) -> Result<Tensor> {
    torch_check!(x.dim() == 2, "pdist only supports 2D tensors, got: {}D", x.dim());
    torch_check!(x.is_floating_point(), "pdist only supports floating-point dtypes");
    torch_check!(p >= 0.0, "pdist only supports non-negative p values");
    // The gradient reads the same contiguous memory.
    ops::_pdist_forward::call(&ops::contiguous::call(x, CONTIGUOUS)?, p)
}

pub fn _euclidean_dist(x1: &Tensor, x2: &Tensor) -> Result<Tensor> {
    let squared_norm =
        |x: &Tensor| ops::sum_dim_intlist::call(&ops::mul::call(x, x)?, Some(&[-1]), true, None);
    let ones = |like: &Tensor| ops::ones_like::call(like, None, None, None, None, Some(CONTIGUOUS));
    let (norm1, norm2) = (squared_norm(x1)?, squared_norm(x2)?);
    let doubled = ops::mul_scalar::call(x1, Scalar::Long(-2))?;
    let (pad1, pad2) = (ones(&norm1)?, ones(&norm2)?);
    let left = ops::cat::call(&[doubled, norm1, pad1], -1)?;
    let right = ops::cat::call(&[x2.shallow_clone(), pad2, norm2], -1)?;
    let squares = ops::matmul::call(&left, &mt(&right)?)?;
    ops::sqrt_::call(&ops::clamp_min_::call(&squares, Scalar::Long(0))?)
}

/// Whether to compute the distance with a product of matrices.
fn uses_product(x1: &Tensor, x2: &Tensor, p: f64, mode: i64) -> Result<bool> {
    let is_long = x1.try_size(-2)? > 25 || x2.try_size(-2)? > 25;
    Ok(p == 2.0 && (mode == 1 || (mode == 0 && is_long)))
}

fn check_cdist(x1: &Tensor, x2: &Tensor) -> Result<()> {
    for (x, name) in [(x1, "X1"), (x2, "X2")] {
        torch_check!(
            x.dim() >= 2,
            "cdist only supports at least 2D tensors, {name} got: {}D",
            x.dim()
        );
    }
    let (columns1, columns2) = (x1.try_size(-1)?, x2.try_size(-1)?);
    torch_check!(
        columns1 == columns2,
        "X1 and X2 must have the same number of columns. X1: {columns1} X2: {columns2}"
    );
    Ok(())
}

pub fn cdist(x1: &Tensor, x2: &Tensor, p: f64, compute_mode: Option<i64>) -> Result<Tensor> {
    check_cdist(x1, x2)?;
    let is_empty = x1.numel() == 0 || x2.numel() == 0;
    if is_empty || !uses_product(x1, x2, p, compute_mode.unwrap_or(0))? {
        return ops::_cdist_forward::call(x1, x2, p, compute_mode);
    }
    // This consists of operators that have gradients.
    cdist_impl(x1, x2, p, compute_mode, |_, _, _| Ok(()))
}

pub fn _cdist_forward<K: DistanceKernels>(
    x1: &Tensor,
    x2: &Tensor,
    p: f64,
    compute_mode: Option<i64>,
) -> Result<Tensor> {
    check_cdist(x1, x2)?;
    cdist_impl(x1, x2, p, compute_mode, |out, x1, x2| K::cdist(out, x1, x2, p))
}

fn cdist_impl(
    x1: &Tensor,
    x2: &Tensor,
    p: f64,
    compute_mode: Option<i64>,
    kernel: impl FnOnce(&Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    for (x, name) in [(x1, "X1"), (x2, "X2")] {
        torch_check!(
            x.is_floating_point(),
            "cdist only supports floating-point dtypes, {name} got: {}",
            x.dtype()
        );
    }
    torch_check!(p >= 0.0, "cdist only supports non-negative p values");
    torch_check!(
        x1.device() == x2.device(),
        "X1 and X2 must have the same device type. X1: {} X2: {}",
        x1.device(),
        x2.device()
    );
    let mode = compute_mode.unwrap_or(0);
    torch_check!((0..=2).contains(&mode), "possible modes: 0, 1, 2, but was: {mode}");
    let (rows1, rows2, columns) = (x1.try_size(-2)?, x2.try_size(-2)?, x1.try_size(-1)?);
    let (wide1, wide2) = linalg_broadcast_batch_dims(x1, x2)?;
    let mut sizes = wide1.sizes();
    sizes.truncate(sizes.len() - 2);
    let batches: i64 = sizes.iter().product();
    sizes.extend([rows1, rows2]);
    let (dtype, device) = (Some(x1.dtype()), Some(x1.device()));
    if rows1 == 0 || rows2 == 0 || batches == 0 {
        return ops::empty::call(&sizes, dtype, None, device, None, None);
    }
    if columns == 0 {
        return ops::zeros::call(&sizes, dtype, None, device, None);
    }
    let flat = |x: &Tensor, rows: i64| {
        ops::view::call(&ops::contiguous::call(x, CONTIGUOUS)?, &[batches, rows, columns])
    };
    if uses_product(x1, x2, p, mode)? {
        let dist = if batches == 1 {
            ops::_euclidean_dist::call(x1, x2)?
        } else {
            ops::_euclidean_dist::call(&flat(&wide1, rows1)?, &flat(&wide2, rows2)?)?
        };
        return ops::view::call(&dist, &sizes);
    }
    let result = ops::empty::call(&sizes, dtype, None, device, None, None)?;
    kernel(&result, &flat(&wide1, rows1)?, &flat(&wide2, rows2)?)?;
    Ok(result)
}

pub fn _cdist_backward<K: DistanceKernels>(
    grad: &Tensor,
    x1: &Tensor,
    x2: &Tensor,
    p: f64,
    cdist: &Tensor,
) -> Result<Tensor> {
    let (rows1, rows2, columns) = (x1.try_size(-2)?, x2.try_size(-2)?, x1.try_size(-1)?);
    let (wide1, wide2) = linalg_broadcast_batch_dims(x1, x2)?;
    let sizes = wide1.sizes();
    let batches: i64 = sizes[..sizes.len() - 2].iter().product();
    if rows1 == 0 || rows2 == 0 || columns == 0 || batches == 0 {
        return ops::zeros_like::call(x1, None, None, None, None, None);
    }
    let flat =
        |x: &Tensor, sizes: &[i64]| ops::view::call(&ops::contiguous::call(x, CONTIGUOUS)?, sizes);
    let (dtype, device) = (Some(x1.dtype()), Some(x1.device()));
    let result = ops::zeros::call(&[batches, rows1, columns], dtype, None, device, None)?;
    // The zero norm is constant almost everywhere.
    if p != 0.0 {
        K::cdist_backward(
            &result,
            &flat(grad, &[batches, rows1, rows2])?,
            &flat(&wide1, &[batches, rows1, columns])?,
            &flat(&wide2, &[batches, rows2, columns])?,
            p,
            &flat(cdist, &[batches, rows1, rows2])?,
        )?;
    }
    ops::view::call(&result, &sizes)
}

pub fn _pdist_forward<K: DistanceKernels>(x: &Tensor, p: f64) -> Result<Tensor> {
    torch_check!(is_contiguous(x), "_pdist_forward requires contiguous input");
    let n = x.try_size(0)?;
    let pairs = if n <= 1 { 0 } else { n * (n - 1) / 2 };
    let result = ops::zeros::call(&[pairs], Some(x.dtype()), None, Some(x.device()), None)?;
    if pairs != 0 && x.try_size(1)? != 0 {
        K::pdist(&result, x, p)?;
    }
    Ok(result)
}

pub fn _pdist_backward<K: DistanceKernels>(
    grad: &Tensor,
    x: &Tensor,
    p: f64,
    pdist: &Tensor,
) -> Result<Tensor> {
    torch_check!(is_contiguous(x), "_pdist_backward requires self to be contiguous");
    torch_check!(is_contiguous(pdist), "_pdist_backward requires pdist to be contiguous");
    let result = ops::zeros_like::call(x, None, None, None, None, Some(CONTIGUOUS))?;
    if p != 0.0 && pdist.numel() != 0 && x.numel() != 0 {
        K::pdist_backward(&result, &ops::contiguous::call(grad, CONTIGUOUS)?, x, p, pdist)?;
    }
    Ok(result)
}
