// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Sorting.cpp (missing: operators outside selection.rs)

//! `sort` and `topk`.

use crate::expand_utils::infer_dense_strides;
use crate::native::reduce_ops_utils::with_dtype;
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{DimVector, Result, ScalarType, maybe_wrap_dim, torch_check};

pub fn topk_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    k: i64,
    dim: i64,
    _largest: bool,
    _sorted: bool,
) -> Result<()> {
    let dim = maybe_wrap_dim(dim, self_.dim(), true)? as usize;
    let mut sizes = self_.sizes();
    torch_check!(
        k >= 0 && k <= sizes.get(dim).copied().unwrap_or(1),
        "selected index k out of range"
    );
    torch_check!(!self_.is_complex(), "topk does not support complex dtypes");
    torch_check!(self_.dtype() != ScalarType::Bool, "topk does not support bool dtypes");
    if let Some(size) = sizes.get_mut(dim) {
        *size = k;
    }
    outputs.set_output_raw_strided(0, &sizes, None, self_.options())?;
    outputs.set_output_raw_strided(1, &sizes, None, with_dtype(self_, ScalarType::Long))
}

pub fn sort_stable_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    _stable: Option<bool>,
    dim: i64,
    _descending: bool,
) -> Result<()> {
    maybe_wrap_dim(dim, self_.dim(), true)?;
    torch_check!(!self_.is_complex(), "Sort does not support complex dtypes");
    let meta = self_.meta();
    let strides = if meta.is_non_overlapping_and_dense() {
        DimVector::from_slice(meta.strides())
    } else {
        infer_dense_strides(meta.sizes(), meta.strides())
    };
    let options = [self_.options(), with_dtype(self_, ScalarType::Long)];
    for (index, options) in options.into_iter().enumerate() {
        outputs.set_output_raw_strided(index, meta.sizes(), Some(&strides), options)?;
    }
    Ok(())
}

/// `topk.values` with the kernel of a backend, which gets the input, `k`, the dimension, `largest`,
/// `sorted`, the values and the indices. The input has a dimension, and there is a value to find.
#[allow(clippy::too_many_arguments)]
pub fn topk_out(
    self_: &Tensor,
    k: i64,
    dim: i64,
    largest: bool,
    sorted: bool,
    values: &Tensor,
    indices: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, i64, bool, bool, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    if self_.dim() == 0 {
        ops::copy_::call(values, self_, false)?;
        ops::zero_::call(indices)?;
        return Ok(());
    }
    if values.numel() == 0 {
        return Ok(());
    }
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    // TensorIterator in topk_kernel checks the resized outputs against the input.
    for output in [values, indices] {
        crate::memory_overlap::assert_no_internal_overlap(&output.meta())?;
        crate::memory_overlap::assert_no_partial_overlap(&output.meta(), &self_.meta())?;
    }
    kernel(self_, k, dim, largest, sorted, values, indices)
}

/// `sort.values_stable` with the kernel of a backend, which gets the input, the dimension and
/// whether to sort in descending order, whether the order of equal elements must stay, the values
/// and the indices. The CPU kernel consumes a prefilled values tensor.
pub fn sort_stable_out(
    self_: &Tensor,
    stable: Option<bool>,
    dim: i64,
    descending: bool,
    values: &Tensor,
    indices: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, bool, bool, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    // The GPU merge sort gathers the original keys into private storage. A
    // preliminary copy into a different view could overwrite those keys.
    let shared_view = (self_.is_cuda() || self_.is_mps())
        && self_.is_alias_of(values)
        && (self_.storage_offset() != values.storage_offset()
            || self_.strides() != values.strides());
    if shared_view && self_.dim() > 0 && self_.numel() > 0 {
        let out = values.meta();
        crate::memory_overlap::assert_no_internal_overlap(&out)?;
        crate::memory_overlap::assert_no_partial_overlap(&out, &self_.meta())?;
        // A positive-stride output can still map several sorted keys to
        // one location. A span shorter than the number of keys proves it.
        let span = crate::empty_tensor::compute_storage_nbytes(out.sizes(), out.strides(), 1, 0)?;
        torch_check!(
            span >= out.numel() as usize,
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation."
        );
    } else {
        ops::copy_::call(values, self_, false)?;
    }
    if self_.dim() == 0 {
        ops::zero_::call(indices)?;
        return Ok(());
    }
    if self_.numel() == 0 {
        return Ok(());
    }
    let dim = maybe_wrap_dim(dim, self_.dim(), true)?;
    // Like sort_kernel in SortingKernel.cpp, leave the copied keys alone
    // when every key along the sorted dimension is the same storage element.
    if self_.try_stride(dim)? == 0 && values.try_stride(dim)? == 0 {
        let n = self_.try_size(dim)?;
        let mut shape = DimVector::from_elem(1, self_.dim() as usize);
        shape[dim as usize] = n;
        let range =
            ops::arange::call(n.into(), Some(ScalarType::Long), None, Some(self_.device()), None)?;
        ops::copy_::call(indices, &ops::view::call(&range, &shape)?, false)?;
        return Ok(());
    }
    kernel(self_, dim, descending, stable.unwrap_or(false), values, indices)
}

pub fn sort(self_: &Tensor, dim: i64, descending: bool) -> Result<(Tensor, Tensor)> {
    ops::sort_stable::call(self_, Some(false), dim, descending)
}

pub fn sort_values(
    self_: &Tensor,
    dim: i64,
    descending: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<(Tensor, Tensor)> {
    ops::sort_values_stable::call(self_, Some(false), dim, descending, values, indices)
}

pub fn argsort_out(
    x: &Tensor,
    stable: bool,
    dim: i64,
    descending: bool,
    out: &Tensor,
) -> Result<Tensor> {
    let values = ops::empty::call(&[0], Some(x.dtype()), None, Some(x.device()), None, None)?;
    Ok(ops::sort_values_stable::call(x, Some(stable), dim, descending, &values, out)?.1)
}

pub fn msort_out(x: &Tensor, out: &Tensor) -> Result<Tensor> {
    let indices =
        ops::empty::call(&[0], Some(ScalarType::Long), None, Some(x.device()), None, None)?;
    Ok(sort_values(x, 0, false, out, &indices)?.0)
}

#[derive(Clone, Copy)]
pub enum Statistic {
    Kth(i64),
    Median(bool),
    Mode,
}

pub fn median_all(x: &Tensor, ignore_nan: bool) -> Result<Tensor> {
    if x.numel() == 0 {
        let nan = ops::full::call(
            &[],
            f64::NAN.into(),
            Some(ScalarType::Float),
            None,
            Some(x.device()),
            None,
        )?;
        return nan.try_to(x.dtype());
    }
    let flat = ops::reshape::call(x, &[-1])?;
    Ok(select_stat(&flat, 0, false, Statistic::Median(ignore_nan))?.0)
}

pub fn select_stat(x: &Tensor, dim: i64, keep: bool, kind: Statistic) -> Result<(Tensor, Tensor)> {
    let empty = |dtype| ops::empty::call(&[0], Some(dtype), None, Some(x.device()), None, None);
    select_out(x, dim, keep, kind, &empty(x.dtype())?, &empty(ScalarType::Long)?)
}

/// In a sorted line the length of the run ending at a position is its
/// distance from the most recent change plus one. The first largest length
/// picks the smallest mode, at the last position of its run.
fn mode_position(sorted: &Tensor, dim: i64, n: i64) -> Result<Tensor> {
    let left = ops::narrow::call(sorted, dim, 0, n - 1)?;
    let right = ops::narrow::call(sorted, dim, 1, n - 1)?;
    let changed = left.try_ne(&right)?;
    let mut shape = DimVector::from_elem(1, sorted.dim() as usize);
    shape[dim as usize] = n;
    let range =
        ops::arange::call(n.into(), Some(ScalarType::Long), None, Some(sorted.device()), None)?;
    let positions = ops::view::call(&range, &shape)?;
    let starts = ops::where_scalarother::call(
        &changed,
        &ops::narrow::call(&positions, dim, 1, n - 1)?,
        0.into(),
    )?;
    let mut first = sorted.sizes();
    first[dim as usize] = 1;
    let zero = ops::zeros::call(&first, Some(ScalarType::Long), None, Some(sorted.device()), None)?;
    let starts = ops::cat::call(&[zero, starts], dim)?;
    let latest = ops::cummax::call(&starts, dim)?.0;
    ops::argmax::call(&positions.try_sub(&latest)?, Some(dim), true)
}

pub fn select_out(
    x: &Tensor,
    dim: i64,
    keep: bool,
    kind: Statistic,
    values: &Tensor,
    indices: &Tensor,
) -> Result<(Tensor, Tensor)> {
    use super::reduce_ops_utils::zero_numel_check_dims;
    use super::resize::resize_output;
    let dim = maybe_wrap_dim(dim, x.dim(), true)?;
    let name = match kind {
        Statistic::Kth(_) => "kthvalue",
        Statistic::Median(true) => "nanmedian",
        Statistic::Median(false) => "median",
        Statistic::Mode => "mode",
    };
    zero_numel_check_dims(x, dim, name)?;
    let n = x.sizes().get(dim as usize).copied().unwrap_or(1);
    if let Statistic::Kth(k) = kind {
        torch_check!(
            (1..=n).contains(&k),
            "kthvalue(): selected number k out of range for dimension {dim}"
        );
        crate::memory_overlap::assert_no_overlap(values, x)?;
    }
    torch_check!(
        values.dtype() == x.dtype()
            && indices.dtype() == ScalarType::Long
            && values.device() == x.device()
            && indices.device() == x.device(),
        "invalid output type or device for {name}"
    );
    torch2rust_c10::torch_check_not_implemented!(
        !x.is_complex()
            && !x.dtype().is_barebones_unsigned_type()
            && (matches!(kind, Statistic::Mode) || x.dtype() != ScalarType::Bool),
        "{name} not implemented for {} on {}",
        x.dtype(),
        x.device()
    );
    let (v, i) = if x.dim() == 0 {
        (
            x.shallow_clone(),
            ops::zeros::call(&[], Some(ScalarType::Long), None, Some(x.device()), None)?,
        )
    } else {
        let (sorted, order) = ops::sort_stable::call(x, Some(true), dim, false)?;
        let position = match kind {
            Statistic::Mode => Some(mode_position(&sorted, dim, n)?),
            Statistic::Median(ignore) if x.is_floating_point() => {
                let valid = ops::logical_not::call(&ops::isnan::call(&sorted)?)?;
                let count = ops::sum_dim_intlist::call(&valid, Some(&[dim]), true, None)?;
                Some(if ignore {
                    ops::clamp_min::call(&count.try_sub_scalar(1)?, 0.into())?
                        .try_div_scalar_mode(2, Some("floor"))?
                } else {
                    ops::where_scalarself::call(
                        &count.try_eq_scalar(n)?,
                        ((n - 1) / 2).into(),
                        &count,
                    )?
                })
            }
            _ => None,
        };
        let take = |source: &Tensor| {
            let result = match &position {
                Some(index) => ops::gather::call(source, dim, index, false)?,
                None => {
                    let rank = if let Statistic::Kth(k) = kind { k - 1 } else { (n - 1) / 2 };
                    ops::narrow::call(source, dim, rank, 1)?
                }
            };
            if keep { Ok(result) } else { ops::squeeze_dim::call(&result, dim) }
        };
        (take(&sorted)?, take(&order)?)
    };
    for (dst, src) in [(values, &v), (indices, &i)] {
        resize_output(dst, &src.sizes())?;
        ops::copy_::call(dst, src, false)?;
    }
    Ok((values.shallow_clone(), indices.shallow_clone()))
}

pub fn scalar_q(x: &Tensor, q: f64) -> Result<Tensor> {
    torch_check!((0.0..=1.0).contains(&q), "quantile() q must be in the range [0, 1]");
    ops::full::call(&[], q.into(), Some(x.dtype()), None, Some(x.device()), None)
}

pub fn quantile(
    x: &Tensor,
    q: &Tensor,
    dim: Option<i64>,
    keep: bool,
    mode: &str,
    ignore_nan: bool,
    out: Option<&Tensor>,
) -> Result<Tensor> {
    torch_check!(x.numel() > 0, "quantile() input tensor must be non-empty");
    torch_check!(q.dim() <= 1, "quantile() q must be a scalar or 1D tensor");
    torch_check!(
        matches!(x.dtype(), ScalarType::Float | ScalarType::Double)
            && x.dtype() == q.dtype()
            && x.device() == q.device(),
        "quantile() requires matching float or double inputs on one device"
    );
    torch_check!(
        matches!(mode, "linear" | "midpoint" | "lower" | "higher" | "nearest"),
        "quantile() invalid interpolation"
    );
    if x.device().is_cpu() {
        let valid = q.try_ge_scalar(0)?.try_logical_and(&q.try_le_scalar(1)?)?;
        torch_check!(
            ops::item::call(&ops::all::call(&valid)?)?.to::<bool>()?,
            "quantile() q values must be in the range [0, 1]"
        );
    }
    let axis = maybe_wrap_dim(dim.unwrap_or(0), x.dim(), true)?;
    let mut shape = super::reduce_ops_utils::get_reduction_shape(x, dim.as_slice(), keep, false)?;
    let input = if dim.is_none() || x.dim() == 0 {
        ops::reshape::call(x, &[-1])?
    } else {
        ops::movedim_int::call(x, axis, -1)?
    };
    let n = input.try_size(-1)?;
    torch_check!(n <= 1 << 24, "quantile() input tensor is too large");
    shape.push(n);
    let sorted = ops::reshape::call(&ops::sort::call(&input, -1, false)?.0, &shape)?;
    let missing = ops::isnan::call(&sorted)?;
    let ranks = if ignore_nan {
        let count = ops::sum_dim_intlist::call(
            &ops::logical_not::call(&missing)?,
            Some(&[-1]),
            true,
            None,
        )?;
        let r = q.try_mul(&count.try_sub_scalar(1)?)?;
        ops::masked_fill_scalar::call(&r, &r.try_lt_scalar(0)?, 0.into())?
    } else {
        let any = ops::any_dim::call(&missing, -1, true)?;
        shape.pop();
        shape.push(q.numel());
        let r = ops::expand::call(&q.try_mul_scalar(n - 1)?, &shape, false)?;
        ops::masked_fill_scalar::call(&r, &any, (n - 1).into())?
    };
    let ranks = match mode {
        "lower" => ranks.try_floor()?,
        "higher" => ranks.try_ceil()?,
        "nearest" => ranks.try_round()?,
        _ => ranks,
    };
    let low = ranks.try_to(ScalarType::Long)?;
    let mut result = ops::gather::call(&sorted, -1, &low, false)?;
    if matches!(mode, "linear" | "midpoint") {
        let high = ranks.try_ceil()?.try_to(ScalarType::Long)?;
        let upper = ops::gather::call(&sorted, -1, &high, false)?;
        let weight = if mode == "linear" {
            ranks.try_sub(&low)?
        } else {
            ops::full_like::call(&ranks, 0.5.into(), None, None, None, None, None)?
        };
        result = ops::lerp_::call(&result, &upper, &weight)?;
    }
    let result = if q.dim() == 0 {
        ops::squeeze__dim::call(&result, -1)?
    } else {
        ops::squeeze__dim::call(
            &ops::transpose_::call(&ops::unsqueeze_::call(&result, 0)?, 0, -1)?,
            -1,
        )?
    };
    if let Some(out) = out {
        torch_check!(
            out.dtype() == x.dtype() && out.device() == x.device(),
            "quantile() out must match input"
        );
        super::resize::resize_output(out, &result.sizes())?;
        return ops::copy_::call(out, &result, false);
    }
    Ok(result)
}
