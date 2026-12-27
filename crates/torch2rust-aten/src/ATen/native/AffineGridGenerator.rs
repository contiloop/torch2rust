// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/AffineGridGenerator.cpp

//! Homogeneous coordinates in x, y, z order, followed by a constant one.
use crate::{Tensor, ops};
use torch2rust_c10::{Result, torch_check};

fn base(x: &Tensor, size: &[i64], align: bool) -> Result<(Tensor, Vec<i64>)> {
    torch_check!(
        matches!(size.len(), 4 | 5),
        "AffineGridGenerator needs 4d (spatial) or 5d (volumetric) inputs."
    );
    let spatial = &size[2..];
    let n = spatial.len() as i64;
    let mut shape = vec![size[0]];
    shape.extend_from_slice(spatial);
    shape.push(n + 1);
    let dtype = Some(x.dtype());
    let device = Some(x.device());
    let grid = ops::ones::call(&shape, dtype, None, device, None)?;
    for (d, &len) in spatial.iter().rev().enumerate() {
        let dst = ops::select::call(&grid, -1, d as i64)?;
        if len <= 1 {
            ops::zero_::call(&dst)?;
            continue;
        }
        let mut line = ops::linspace::call((-1).into(), 1.into(), len, dtype, None, device, None)?;
        if !align {
            line = line.try_mul_scalar(len - 1)?.try_div_scalar(len)?;
        }
        let mut view = vec![1; d + 1];
        view[0] = len;
        ops::copy_::call(&dst, &ops::reshape::call(&line, &view)?, false)?;
    }
    shape[spatial.len() + 1] = n;
    Ok((ops::flatten::call(&grid, 1, -2)?, shape))
}

pub fn forward(theta: &Tensor, size: &[i64], align: bool) -> Result<Tensor> {
    let (coords, shape) = base(theta, size, align)?;
    let y = ops::bmm::call(&coords, &ops::transpose::call(theta, 1, 2)?)?;
    ops::reshape::call(&y, &shape)
}

pub fn backward(grad: &Tensor, size: &[i64], align: bool) -> Result<Tensor> {
    let (coords, shape) = base(grad, size, align)?;
    torch_check!(
        grad.sizes().as_slice() == shape.as_slice(),
        "expected grid gradient of size {shape:?}"
    );
    let g = ops::flatten::call(grad, 1, -2)?;
    let result = ops::bmm::call(&ops::transpose::call(&coords, 1, 2)?, &g)?;
    ops::transpose::call(&result, 1, 2)
}
