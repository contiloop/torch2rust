// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/DilatedMaxPool3d.cpp

//! Reduce each plane, then the depth of the volume. This visits equal maxima
//! and NaNs in the same order as a depth, row, column traversal.
#![allow(clippy::too_many_arguments)]

use super::{
    adaptive_max_pooling,
    pool::{PoolParams, check_output_size},
    resize::resize_output,
};
use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check};

fn empty(x: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    ops::empty::call(&[0], Some(dtype), None, Some(x.device()), None, None)
}

pub fn max_pool3d(
    x: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    d: &[i64],
    ceil: bool,
) -> Result<Tensor> {
    ops::max_pool3d_with_indices::call(x, k, s, p, d, ceil).map(|pair| pair.0)
}

pub fn with_indices(
    x: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    d: &[i64],
    ceil: bool,
) -> Result<(Tensor, Tensor)> {
    out(x, k, s, p, d, ceil, &empty(x, x.dtype())?, &empty(x, ScalarType::Long)?)
}

pub fn out(
    x: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    d: &[i64],
    ceil: bool,
    y: &Tensor,
    indices: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let params = PoolParams::<3>::new("max_pool3d", k, s, p, d)?;
    let size = params.volume_size(x, ceil, false)?;
    torch_check!(
        x.dtype() == y.dtype()
            && indices.dtype() == ScalarType::Long
            && x.device() == y.device()
            && x.device() == indices.device(),
        "max_pool3d: expected matching output dtype and device and Long indices"
    );
    torch_check!(
        !x.is_same(y) && !x.is_same(indices) && !y.is_same(indices),
        "max_pool3d: outputs must be distinct"
    );
    resize_output(y, &size)?;
    resize_output(indices, &size)?;
    if !x.is_meta() && y.numel() != 0 {
        let PoolParams { kernel: k, stride: s, padding: p, dilation: d } = params;
        let (depth, h, w) = (x.try_size(-3)?, x.try_size(-2)?, x.try_size(-1)?);
        let planes = ops::reshape::call(x, &[-1, depth, h, w])?;
        let (values, places) =
            ops::max_pool2d_with_indices::call(&planes, &k[1..], &s[1..], &p[1..], &d[1..], ceil)?;
        let area = values.try_size(-2)? * values.try_size(-1)?;
        // Each depth line is a separate channel, with a single row.
        let lines = |t: &Tensor| -> Result<Tensor> {
            let t = ops::reshape::call(t, &[-1, depth, area])?;
            ops::reshape::call(&ops::transpose::call(&t, 1, 2)?, &[-1, 1, depth])
        };
        let (max, z) = ops::max_pool2d_with_indices::call(
            &lines(&values)?,
            &[1, k[0]],
            &[1, s[0]],
            &[0, p[0]],
            &[1, d[0]],
            ceil,
        )?;
        let spatial = ops::gather::call(&lines(&places)?, -1, &z.try_clamp_max(depth - 1)?, false)?;
        let global = spatial.try_add(&z.try_mul_scalar(h * w)?)?;
        for (src, dest) in [(&max, y), (&global, indices)] {
            let t = ops::reshape::call(src, &[-1, area, y.try_size(-3)?])?;
            let t = ops::transpose::call(&t, 1, 2)?;
            ops::copy_::call(dest, &ops::reshape::call(&t, &size)?, false)?;
        }
    }
    Ok((y.shallow_clone(), indices.shallow_clone()))
}

pub fn backward(
    g: &Tensor,
    x: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    d: &[i64],
    ceil: bool,
    indices: &Tensor,
) -> Result<Tensor> {
    backward_out(g, x, k, s, p, d, ceil, indices, &empty(x, x.dtype())?)
}

pub fn backward_out(
    g: &Tensor,
    x: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    d: &[i64],
    ceil: bool,
    indices: &Tensor,
    out: &Tensor,
) -> Result<Tensor> {
    let size = PoolParams::<3>::new("max_pool3d", k, s, p, d)?.volume_size(x, ceil, false)?;
    check_output_size(g, &size)?;
    check_output_size(indices, &size)?;
    torch_check!(
        g.dtype() == x.dtype() && x.dtype() == out.dtype() && indices.dtype() == ScalarType::Long,
        "max_pool3d_backward: invalid dtype"
    );
    torch_check!(
        [g, indices, out].iter().all(|t| t.device() == x.device()),
        "max_pool3d_backward: expected tensors on the same device"
    );
    torch_check!(
        !out.is_same(g) && !out.is_same(indices),
        "max_pool3d_backward: output overlaps input"
    );
    resize_output(out, &x.sizes())?;
    if !x.is_meta() {
        adaptive_max_pooling::backward::<3>(g, x, indices, out)?;
    }
    Ok(out.shallow_clone())
}
