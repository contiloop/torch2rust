// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/SegmentReduce.cpp
//   replaced aten/src/ATen/native/cuda/SegmentReduce.cu

use crate::{Tensor, ops};
use torch2rust_c10::{
    DimVector, Result, Scalar, ScalarType, maybe_wrap_dim, torch_check,
    torch_check_not_implemented, torch_error,
};

#[derive(Clone, Copy, PartialEq)]
enum Reduction {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
}

impl Reduction {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "sum" => Self::Sum,
            "mean" => Self::Mean,
            "prod" => Self::Prod,
            "max" | "amax" => Self::Max,
            "min" | "amin" => Self::Min,
            _ => return Err(torch_error!(Runtime, "segment_reduce: invalid reduction {name}")),
        })
    }
    fn identity(self) -> Scalar {
        match self {
            Self::Sum | Self::Mean => 0.into(),
            Self::Max => f64::NEG_INFINITY.into(),
            Self::Min => f64::INFINITY.into(),
            Self::Prod => 1.into(),
        }
    }
    fn combine(self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        match self {
            Self::Sum | Self::Mean => a.try_add(b),
            Self::Prod => a.try_mul(b),
            Self::Max => a.try_maximum(b),
            Self::Min => a.try_minimum(b),
        }
    }
}

struct Segments {
    axis: i64,
    size: i64,
    shape: DimVector,
    lengths: Tensor,
    ends: Tensor,
    ids: Tensor,
}

fn all(t: &Tensor) -> Result<bool> {
    ops::item::call(&ops::all::call(t)?)?.to()
}

impl Segments {
    fn new(
        x: &Tensor,
        lengths: Option<&Tensor>,
        offsets: Option<&Tensor>,
        axis: i64,
        unchecked: bool,
    ) -> Result<Self> {
        let axis = maybe_wrap_dim(axis, x.dim(), false)?;
        let spec = offsets.or(lengths).ok_or_else(|| {
            torch_error!(Runtime, "segment_reduce: either lengths or offsets must be defined")
        })?;
        torch_check!(
            spec.device() == x.device()
                && spec.dim() == axis + 1
                && spec.sizes()[..axis as usize] == x.sizes()[..axis as usize],
            "segment_reduce: incompatible segment dimensions"
        );
        let size = x.try_size(axis)?;
        let count = spec.try_size(-1)? - i64::from(offsets.is_some());
        torch_check!(count >= 0, "segment_reduce: offsets must be nonempty");
        if offsets.is_none() && !unchecked {
            torch_check!(spec.numel() > 0, "segment_reduce: lengths must be nonempty");
            torch_check!(all(&spec.try_ge_scalar(0)?)?, "lengths contains negative value!");
            let sum = ops::sum_dim_intlist::call(spec, Some(&[-1]), false, None)?;
            torch_check!(
                all(&sum.try_eq_scalar(size)?)?,
                "segment_reduce: lengths must sum to the axis size"
            );
        }
        torch_check_not_implemented!(
            matches!(spec.dtype(), ScalarType::Long | ScalarType::Int) && x.is_floating_point(),
            "segment_reduce not implemented for {} and {} on {}",
            x.dtype(),
            spec.dtype(),
            x.device()
        );
        let spec = spec.try_to(ScalarType::Long)?;
        let (ends, lengths) = if offsets.is_some() {
            let ends = spec.try_narrow(axis, 1, count)?;
            let starts = spec.try_narrow(axis, 0, count)?;
            torch_check!(
                all(&ends.try_ge(&starts)?)?
                    && all(&starts.try_ge_scalar(0)?)?
                    && all(&ends.try_le_scalar(size)?)?,
                "segment_reduce: invalid offsets"
            );
            let lengths = ends.try_sub(&starts)?;
            (ends.try_contiguous()?, lengths)
        } else {
            (ops::cumsum::call(&spec, axis, None)?, spec.shallow_clone())
        };
        let mut shape = x.sizes();
        shape[axis as usize] = count;
        let positions =
            ops::arange::call(size.into(), Some(ScalarType::Long), None, Some(x.device()), None)?;
        let positions =
            ops::expand::call(&positions, &x.sizes()[..=axis as usize], false)?.try_contiguous()?;
        let ids = if offsets.is_some() {
            // The first offset can leave a prefix outside all segments.
            ops::searchsorted::call(&spec, &positions, false, true, None, None)?
                .try_sub_scalar(1)?
        } else {
            ops::searchsorted::call(&ends, &positions, false, true, None, None)?
        };
        let extend = |t: &Tensor| {
            let mut dims = t.sizes();
            dims.resize(x.dim() as usize, 1);
            ops::reshape::call(t, &dims)
        };
        Ok(Self {
            axis,
            size,
            shape,
            lengths: extend(&lengths)?,
            ends: extend(&ends)?,
            ids: extend(&ids)?,
        })
    }

    fn reduce(&self, x: &Tensor, op: Reduction, initial: Option<Scalar>) -> Result<Tensor> {
        let axis = self.axis;
        let seed = initial.unwrap_or_else(|| op.identity());
        let base =
            ops::full::call(&self.shape, seed, Some(x.dtype()), None, Some(x.device()), None)?;
        let empty = if op == Reduction::Mean && initial.is_none() { f64::NAN.into() } else { seed };
        if self.size == 0 {
            return ops::full_like::call(&base, empty, None, None, None, None, None);
        }
        // A prefix can grow by another span only when its two endpoints
        // belong to the same segment. No intermediate crosses a boundary.
        let mut prefix = x.shallow_clone();
        let mut span = 1;
        while span < self.size {
            let left = |t: &Tensor| t.try_narrow(axis, 0, self.size - span);
            let right = |t: &Tensor| t.try_narrow(axis, span, self.size - span);
            let same = left(&self.ids)?.try_eq(&right(&self.ids)?)?;
            let b = right(&prefix)?;
            let combined = op.combine(&left(&prefix)?, &b)?;
            let next = ops::where_self::call(&same, &combined, &b)?;
            prefix = ops::cat::call(&[prefix.try_narrow(axis, 0, span)?, next], axis)?;
            span = span.saturating_mul(2);
        }
        let last = self.ends.try_sub_scalar(1)?.try_clamp_min(0)?;
        let values = ops::gather::call(&prefix, axis, &last.try_expand_as(&base)?, false)?;
        let mut result = op.combine(&base, &values)?;
        if op == Reduction::Mean {
            result = result.try_div(&self.lengths)?;
        }
        ops::where_scalarother::call(&self.lengths.try_gt_scalar(0)?, &result, empty)
    }
    fn distribute(&self, t: &Tensor, x: &Tensor) -> Result<Tensor> {
        let ids = self
            .ids
            .try_clamp_min(0)?
            .try_clamp_max(self.shape[self.axis as usize] - 1)?
            .try_expand_as(x)?;
        ops::gather::call(&t.try_expand(&self.shape[..])?, self.axis, &ids, false)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn segment_reduce(
    x: &Tensor,
    reduce: &str,
    lengths: Option<&Tensor>,
    indices: Option<&Tensor>,
    offsets: Option<&Tensor>,
    axis: i64,
    unchecked: bool,
    initial: Option<Scalar>,
) -> Result<Tensor> {
    torch_check!(
        indices.is_none(),
        "segment_reduce(): indices based reduction is not supported yet."
    );
    let op = Reduction::parse(reduce)?;
    Segments::new(x, lengths, offsets, axis, unchecked)?.reduce(x, op, initial)
}

#[allow(clippy::too_many_arguments)]
pub fn backward(
    grad: &Tensor,
    output: &Tensor,
    x: &Tensor,
    reduce: &str,
    lengths: Option<&Tensor>,
    offsets: Option<&Tensor>,
    axis: i64,
    initial: Option<Scalar>,
) -> Result<Tensor> {
    let op = Reduction::parse(reduce)?;
    let s = Segments::new(x, lengths, offsets, axis, true)?;
    torch_check!(
        grad.sizes() == s.shape
            && output.sizes() == s.shape
            && grad.dtype() == x.dtype()
            && output.dtype() == x.dtype(),
        "segment_reduce: invalid backward inputs"
    );
    if grad.numel() == 0 {
        return ops::zeros_like::call(x, None, None, None, None, None);
    }
    let broadcast = |t: &Tensor| s.distribute(t, x);
    let g = broadcast(grad)?;
    let result = match op {
        Reduction::Sum => Ok(g),
        Reduction::Mean => g.try_div(&broadcast(&s.lengths)?),
        Reduction::Max | Reduction::Min => {
            let hit = x.try_isnan()?.try_logical_or(&x.try_eq(&broadcast(output)?)?)?;
            let count = s.reduce(&hit.try_to(ScalarType::Long)?, Reduction::Sum, None)?;
            // PyTorch divides only strictly positive gradients on ties.
            let share = g.try_div(&broadcast(&count)?.try_clamp_min(1)?)?;
            let weighted = ops::where_self::call(&g.try_gt_scalar(0)?, &share, &g)?;
            ops::where_scalarother::call(&hit, &weighted, 0.into())
        }
        Reduction::Prod => {
            let regular = broadcast(&grad.try_mul(output)?)?.try_div(x)?;
            let exceptional = x.try_isnan()?.try_logical_or(&x.try_eq_scalar(0)?)?;
            let others = ops::masked_fill_scalar::call(x, &exceptional, 1.into())?;
            let prod = s.reduce(&others, op, initial)?;
            let count = s.reduce(&exceptional.try_to(ScalarType::Long)?, Reduction::Sum, None)?;
            let nan_count =
                s.reduce(&x.try_isnan()?.try_to(ScalarType::Long)?, Reduction::Sum, None)?;
            let other_nan =
                broadcast(&nan_count)?.try_gt(&x.try_isnan()?.try_to(ScalarType::Long)?)?;
            let value = ops::where_scalarother::call(
                &broadcast(&count)?.try_eq_scalar(1)?,
                &broadcast(&prod)?,
                0.into(),
            )?;
            let exclusive = ops::masked_fill_scalar::call(&value, &other_nan, f64::NAN.into())?;
            ops::where_self::call(&exceptional, &g.try_mul(&exclusive)?, &regular)
        }
    }?;
    let valid =
        s.ids.try_ge_scalar(0)?.try_logical_and(&s.ids.try_lt_scalar(s.shape[s.axis as usize])?)?;
    ops::where_scalarother::call(&valid, &result, 0.into())
}
