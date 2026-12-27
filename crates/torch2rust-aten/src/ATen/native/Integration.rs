// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Integration.cpp

use crate::{Tensor, ops};
use torch2rust_c10::{DimVector, Result, Scalar, ScalarType, maybe_wrap_dim, torch_check};

fn empty(y: &Tensor, dim: i64) -> Result<Tensor> {
    let mut shape = y.sizes();
    shape.remove(dim as usize);
    ops::zeros::call(&shape, Some(y.dtype()), None, Some(y.device()), None)
}

fn adjacent(x: &Tensor, dim: i64) -> Result<(Tensor, Tensor)> {
    Ok((
        ops::slice::call(x, dim, Some(0), Some(-1), 1)?,
        ops::slice::call(x, dim, Some(1), None, 1)?,
    ))
}

pub fn samples(y: &Tensor, x: &Tensor, dim: i64, cumulative: bool) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, y.dim(), false)?;
    let n = y.try_size(dim)?;
    if !cumulative && n == 0 {
        return empty(y, dim);
    }
    torch_check!(
        y.dtype() != ScalarType::Bool && x.dtype() != ScalarType::Bool,
        "trapezoid: received a bool input for `x` or `y`, but bool is not supported"
    );
    // Broadcast the intervals, not the coordinates.
    let x = if x.dim() == 1 {
        torch_check!(
            x.numel() == n,
            "trapezoid: There must be one `x` value for each sample point"
        );
        let mut sizes = DimVector::from_elem(1, y.dim() as usize);
        sizes[dim as usize] = n;
        ops::view::call(x, &sizes)?
    } else if x.dim() < y.dim() {
        let mut sizes = DimVector::from_elem(1, (y.dim() - x.dim()) as usize);
        sizes.extend_from_slice(&x.sizes());
        ops::view::call(x, &sizes)?
    } else {
        x.shallow_clone()
    };
    let (a, b) = adjacent(&x, dim)?;
    let (l, r) = adjacent(y, dim)?;
    let areas = l.try_add(&r)?.try_mul(&b.try_sub(&a)?)?;
    let total = if cumulative {
        ops::cumsum::call(&areas, dim, None)?
    } else {
        ops::sum_dim_intlist::call(&areas, Some(&[dim]), false, None)?
    };
    total.try_div_scalar(2.0)
}

pub fn uniform(y: &Tensor, dx: Scalar, dim: i64, cumulative: bool) -> Result<Tensor> {
    let dim = maybe_wrap_dim(dim, y.dim(), false)?;
    if !cumulative && y.try_size(dim)? == 0 {
        return empty(y, dim);
    }
    torch_check!(
        y.dtype() != ScalarType::Bool,
        "trapezoid: received a bool input for `y`, but bool is not supported"
    );
    torch_check!(
        !dx.is_complex() && !dx.is_boolean(),
        "trapezoid: Currently, we only support dx as a real number."
    );
    let dx = dx.to::<f64>()?;
    if cumulative {
        let (l, r) = adjacent(y, dim)?;
        return ops::cumsum::call(&l.try_add(&r)?.try_mul_scalar(dx / 2.)?, dim, None);
    }
    let sum = ops::sum_dim_intlist::call(y, Some(&[dim]), false, None)?;
    let ends = ops::select::call(y, dim, 0)?.try_add(&ops::select::call(y, dim, -1)?)?;
    sum.try_sub(&ends.try_mul_scalar(0.5)?)?.try_mul_scalar(dx)
}
