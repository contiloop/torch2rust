// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/Histogram.cpp
//   replaced aten/src/ATen/native/cpu/HistogramKernel.cpp
//   replaced aten/src/ATen/native/mps/operations/HistogramKernel.mm

use crate::{Tensor, ops};
use torch2rust_c10::{
    DimVector, Result, Scalar, ScalarType, torch_check, torch_check_not_implemented,
};

fn extrema(x: &Tensor) -> Result<(f64, f64)> {
    let (lo, hi) = ops::aminmax::call(x, None, false)?;
    Ok((ops::item::call(&lo)?.to()?, ops::item::call(&hi)?.to()?))
}

fn copy_out(value: &Tensor, out: &Tensor) -> Result<Tensor> {
    torch_check!(
        value.dtype() == out.dtype() && value.device() == out.device(),
        "histogram: output must match input dtype and device"
    );
    super::resize::resize_output(out, &value.sizes())?;
    ops::copy_::call(out, value, false)
}

// Send out-of-range samples to bin zero with zero weight. Masking the
// weights instead of multiplying by a boolean also discards NaN weights.
fn accumulate(
    x: &Tensor,
    shape: &[i64],
    index: &Tensor,
    valid: &Tensor,
    w: Option<&Tensor>,
) -> Result<Tensor> {
    let result = ops::zeros::call(shape, Some(x.dtype()), None, Some(x.device()), None)?;
    if index.numel() == 0 {
        return Ok(result);
    }
    let index = ops::where_scalarother::call(valid, index, 0.into())?;
    let weight = if let Some(w) = w {
        ops::where_scalarother::call(valid, &ops::reshape::call(w, &[-1])?, 0.into())?
    } else {
        valid.try_to(x.dtype())?
    };
    ops::scatter_add_::call(&ops::view::call(&result, &[-1])?, 0, &index, &weight)?;
    Ok(result)
}

pub fn histc(x: &Tensor, bins: i64, min: Scalar, max: Scalar) -> Result<Tensor> {
    torch_check!(bins > 0, "histc: bins must be > 0");
    let cuda = x.device().is_cuda();
    torch_check!(!cuda || x.dtype() != ScalarType::Half, "HalfTensor is not supported");
    torch_check_not_implemented!(
        if cuda {
            matches!(x.dtype(), ScalarType::Float | ScalarType::Double)
                || (x.dtype().is_integral_type(false) && !x.dtype().is_barebones_unsigned_type())
        } else {
            x.is_floating_point()
        },
        "histc not implemented for {} on {}",
        x.dtype(),
        x.device()
    );
    let (mut lo, mut hi) = (min.to::<f64>()?, max.to::<f64>()?);
    if lo == hi && x.numel() > 0 {
        (lo, hi) = extrema(x)?;
    }
    if lo == hi {
        let (prev, next) = match x.dtype() {
            ScalarType::Double if !cuda => (lo.next_down(), hi.next_up()),
            ScalarType::Float if !cuda => {
                ((lo as f32).next_down() as f64, (hi as f32).next_up() as f64)
            }
            _ => (lo, hi),
        };
        lo = (lo - 1.).min(prev);
        hi = (hi + 1.).max(next);
    }
    torch_check!(lo.is_finite() && hi.is_finite(), "histc: range is not finite");
    torch_check!(lo < hi, "histc: max must be larger than min");
    let values = ops::reshape::call(x, &[-1])?;
    let valid = values.try_ge_scalar(lo)?.try_logical_and(&values.try_le_scalar(hi)?)?;
    let values =
        if x.dtype().is_integral_type(false) { values.try_to(ScalarType::Double)? } else { values };
    let idx = values
        .try_sub_scalar(lo)?
        .try_mul_scalar(bins)?
        .try_div_scalar(hi - lo)?
        .try_to(ScalarType::Long)?
        .try_clamp_max(bins - 1)?
        .try_clamp_min(0)?;
    accumulate(x, &[bins], &idx, &valid, None)
}

pub fn histc_out(x: &Tensor, bins: i64, min: Scalar, max: Scalar, out: &Tensor) -> Result<Tensor> {
    copy_out(&histc(x, bins, min, max)?, out)
}

fn dimensions(x: &Tensor) -> Result<usize> {
    torch_check_not_implemented!(
        !x.device().is_cuda(),
        "histogram and histogramdd are not implemented on {}",
        x.device()
    );
    torch_check!(x.dim() >= 2, "histogramdd: input tensor should have at least 2 dimensions");
    Ok(x.try_size(-1)? as usize)
}

pub fn edges(
    x: &Tensor,
    bins: &[i64],
    range: Option<&[f64]>,
    _weight: Option<&Tensor>,
    _density: bool,
) -> Result<Vec<Tensor>> {
    let n = dimensions(x)?;
    torch_check!(n == bins.len(), "histogramdd: expected one bin count per dimension");
    torch_check!(
        range.is_none_or(|r| r.len() == 2 * n),
        "histogramdd: expected two bounds per dimension"
    );
    bins.iter()
        .enumerate()
        .map(|(d, &count)| {
            let (mut lo, mut hi) = if let Some(r) = range {
                (r[2 * d], r[2 * d + 1])
            } else if x.numel() == 0 {
                (0., 1.)
            } else {
                torch_check_not_implemented!(
                    matches!(x.dtype(), ScalarType::Float | ScalarType::Double),
                    "histogramdd not implemented for {} on {}",
                    x.dtype(),
                    x.device()
                );
                extrema(&x.try_select(-1, d as i64)?)?
            };
            torch_check!(
                lo.is_finite() && hi.is_finite() && lo <= hi,
                "histogramdd: invalid range for dimension {d}"
            );
            if lo == hi {
                lo -= 0.5;
                hi += 0.5;
            }
            torch_check!(count < i64::MAX, "histogramdd: bin count overflow");
            ops::linspace::call(
                lo.into(),
                hi.into(),
                count + 1,
                Some(x.dtype()),
                None,
                Some(x.device()),
                None,
            )
        })
        .collect()
}

pub fn from_edges(
    x: &Tensor,
    bins: &[Tensor],
    w: Option<&Tensor>,
    density: bool,
) -> Result<Tensor> {
    let n = dimensions(x)?;
    torch_check!(n == bins.len(), "histogramdd: expected one set of edges per dimension");
    let mut shape = DimVector::new();
    for b in bins {
        torch_check!(
            b.device() == x.device() && b.dtype() == x.dtype() && b.dim() == 1 && b.numel() >= 2,
            "histogramdd: invalid bin edges"
        );
        shape.push(b.numel() - 1);
    }
    if let Some(w) = w {
        let expected = &x.sizes()[..x.dim() as usize - 1];
        torch_check!(
            w.dtype() == x.dtype()
                && w.device() == x.device()
                && (w.sizes().as_slice() == expected || (w.dim() == 0 && expected == [1])),
            "histogramdd: invalid weight"
        );
    }
    torch_check_not_implemented!(
        x.is_floating_point(),
        "histogram not implemented for {} on {}",
        x.dtype(),
        x.device()
    );
    if n == 0 {
        return ops::zeros::call(&[], Some(x.dtype()), None, Some(x.device()), None);
    }
    let points = ops::reshape::call(x, &[-1, n as i64])?;
    let options = Some(x.device());
    let mut index =
        ops::zeros::call(&[points.try_size(0)?], Some(ScalarType::Long), None, options, None)?;
    let mut valid = ops::ones::call(&index.sizes(), Some(ScalarType::Bool), None, options, None)?;
    // Row-major linear index. Searching only interior edges includes the final endpoint.
    for (d, b) in bins.iter().enumerate() {
        let v = points.try_select(1, d as i64)?.try_contiguous()?;
        let count = shape[d];
        valid = valid
            .try_logical_and(&v.try_ge(&b.try_select(0, 0)?)?)?
            .try_logical_and(&v.try_le(&b.try_select(0, count)?)?)?;
        let digit = ops::bucketize::call(
            &v,
            &b.try_narrow(0, 1, count - 1)?.try_contiguous()?,
            false,
            true,
        )?;
        index = index.try_mul_scalar(count)?.try_add(&digit)?;
    }
    let mut hist = accumulate(x, &shape, &index, &valid, w)?;
    if density {
        hist = hist.try_div(&hist.try_sum()?)?;
        for (d, b) in bins.iter().enumerate() {
            let count = shape[d];
            let widths = b.try_narrow(0, 1, count)?.try_sub(&b.try_narrow(0, 0, count)?)?;
            let mut view = DimVector::from_elem(1, n);
            view[d] = count;
            hist = hist.try_div(&ops::view::call(&widths, &view)?)?;
        }
    }
    Ok(hist)
}

pub fn from_counts(
    x: &Tensor,
    bins: &[i64],
    r: Option<&[f64]>,
    w: Option<&Tensor>,
    density: bool,
) -> Result<Tensor> {
    from_edges(x, &edges(x, bins, r, w, density)?, w, density)
}

pub fn histogramdd(
    x: &Tensor,
    bins: &[i64],
    r: Option<&[f64]>,
    w: Option<&Tensor>,
    density: bool,
) -> Result<(Tensor, Vec<Tensor>)> {
    let edges = ops::_histogramdd_bin_edges::call(x, bins, r, w, density)?;
    let hist = ops::_histogramdd_from_bin_cts::call(x, bins, r, w, density)?;
    Ok((hist, edges))
}

pub fn histogramdd_int(
    x: &Tensor,
    bins: i64,
    r: Option<&[f64]>,
    w: Option<&Tensor>,
    density: bool,
) -> Result<(Tensor, Vec<Tensor>)> {
    histogramdd(x, &vec![bins; dimensions(x)?], r, w, density)
}

pub fn histogramdd_tensors(
    x: &Tensor,
    bins: &[Tensor],
    _r: Option<&[f64]>,
    w: Option<&Tensor>,
    density: bool,
) -> Result<(Tensor, Vec<Tensor>)> {
    Ok((
        ops::_histogramdd_from_bin_tensors::call(x, bins, w, density)?,
        bins.iter().map(Tensor::shallow_clone).collect(),
    ))
}

pub fn histogram(
    x: &Tensor,
    b: &Tensor,
    w: Option<&Tensor>,
    density: bool,
) -> Result<(Tensor, Tensor)> {
    let x = ops::reshape::call(x, &[-1, 1])?;
    let w = w.map(|v| ops::reshape::call(v, &[-1])).transpose()?;
    Ok((
        from_edges(&x, std::slice::from_ref(b), w.as_ref(), density)?,
        b.try_contiguous()?.try_clone()?,
    ))
}

pub fn histogram_bin_ct(
    x: &Tensor,
    b: i64,
    r: Option<&[f64]>,
    w: Option<&Tensor>,
    density: bool,
) -> Result<(Tensor, Tensor)> {
    torch_check!(b > 0, "histogram: bins must be > 0");
    let e = edges(&ops::reshape::call(x, &[-1, 1])?, &[b], r, w, density)?;
    histogram(x, &e[0], w, density)
}

pub fn outputs(
    (h, e): (Tensor, Tensor),
    hist: &Tensor,
    edges: &Tensor,
) -> Result<(Tensor, Tensor)> {
    Ok((copy_out(&h, hist)?, copy_out(&e, edges)?))
}
