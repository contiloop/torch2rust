// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cudnn/ConvShared.cpp
//   replaced aten/src/ATen/native/cudnn/GridSampler.cpp
//   replaced aten/src/ATen/native/cudnn/AffineGridGenerator.cpp

//! CUDA-only operator names implemented with the device's Rust kernels.
//! Benchmark and TF32 switches do not select a different algorithm here.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, Scalar, ScalarType, torch_check, torch_check_not_implemented};

fn cuda(x: &Tensor, name: &str) -> Result<()> {
    torch_check_not_implemented!(
        x.device().is_cuda(),
        "The operator 'aten::{name}' is not currently implemented for the MPS device."
    );
    Ok(())
}

fn same(x: &Tensor, t: &Tensor) -> Result<()> {
    torch_check!(
        t.device() == x.device() && t.dtype() == x.dtype(),
        "expected tensors on the same device with the same dtype"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn convolution(
    x: &Tensor,
    w: &Tensor,
    padding: &[i64],
    stride: &[i64],
    dilation: &[i64],
    groups: i64,
    output_padding: Option<&[i64]>,
    bias: Option<&Tensor>,
    name: &str,
) -> Result<Tensor> {
    cuda(x, name)?;
    same(x, w)?;
    if let Some(b) = bias {
        same(x, b)?;
    }
    torch_check!(
        matches!(
            x.dtype(),
            ScalarType::Float | ScalarType::Half | ScalarType::Double | ScalarType::BFloat16
        ),
        "unsupported convolution dtype {}",
        x.dtype()
    );
    torch_check!(
        x.dim() == w.dim() && matches!(x.dim(), 3..=5),
        "expected a 3D, 4D or 5D input and matching weight"
    );
    let dims = x.dim() as usize - 2;
    torch_check!(
        [padding, stride, dilation].iter().all(|v| v.len() == dims)
            && output_padding.is_none_or(|v| v.len() == dims),
        "expected {dims} values per spatial argument"
    );
    ops::convolution::call(
        x,
        w,
        bias,
        stride,
        padding,
        dilation,
        output_padding.is_some(),
        output_padding.unwrap_or(&[0]),
        groups,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn convolution_out(
    x: &Tensor,
    w: &Tensor,
    p: &[i64],
    s: &[i64],
    d: &[i64],
    groups: i64,
    out: &Tensor,
) -> Result<Tensor> {
    cuda(x, "cudnn_convolution.out")?;
    // ConvShared.cpp does not resize an empty out argument.
    if out.numel() == 0 {
        return Ok(out.shallow_clone());
    }
    same(x, out)?;
    let y = convolution(x, w, p, s, d, groups, None, None, "cudnn_convolution.out")?;
    torch_check!(out.sizes() == y.sizes(), "expected convolution output of shape {:?}", y.sizes());
    ops::copy_::call(out, &y, false)
}

#[allow(clippy::too_many_arguments)]
pub fn add_relu(
    x: &Tensor,
    w: &Tensor,
    z: &Tensor,
    alpha: Option<Scalar>,
    bias: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    d: &[i64],
    groups: i64,
) -> Result<Tensor> {
    let y = convolution(x, w, p, s, d, groups, None, bias, "cudnn_convolution_add_relu")?;
    same(x, z)?;
    torch_check!(z.sizes() == y.sizes(), "expected residual of shape {:?}", y.sizes());
    let factor = alpha.map(Scalar::try_to_float).transpose()?.unwrap_or(1.);
    ops::relu::call(&ops::add::call(&y, z, factor.into())?)
}

fn sampling(x: &Tensor, grid: &Tensor, name: &str) -> Result<()> {
    cuda(x, name)?;
    same(x, grid)?;
    torch_check!(
        matches!(x.dtype(), ScalarType::Half | ScalarType::Float | ScalarType::Double)
            && x.dim() == 4
            && grid.dim() == 4
            && x.try_size(1)? <= 1024
            && [x, grid].iter().all(|t| fits_descriptor(t)),
        "Invalid arguments to {name}"
    );
    Ok(())
}

// The spatial transformer descriptor uses signed 32-bit offsets.
fn fits_descriptor(t: &Tensor) -> bool {
    if t.numel() >= i64::from(i32::MAX) {
        return false;
    }
    let mut offset = 0i128;
    for (&size, &stride) in t.sizes().iter().zip(t.strides().iter()) {
        offset += i128::from((size - 1).max(0)) * i128::from(stride);
        if offset >= i128::from(i32::MAX) {
            return false;
        }
    }
    true
}

pub fn sample(x: &Tensor, grid: &Tensor) -> Result<Tensor> {
    sampling(x, grid, "cudnn_grid_sampler")?;
    ops::grid_sampler_2d::call(x, grid, 0, 0, true)
}

pub fn sample_backward(x: &Tensor, grid: &Tensor, grad: &Tensor) -> Result<(Tensor, Tensor)> {
    sampling(x, grid, "cudnn_grid_sampler_backward")?;
    same(x, grad)?;
    let (a, b) = ops::grid_sampler_2d_backward::call(grad, x, grid, 0, 0, true, [true, true])?;
    Ok((a.expect("requested input gradient"), b.expect("requested grid gradient")))
}

pub fn affine<const BACKWARD: bool>(x: &Tensor, n: i64, c: i64, h: i64, w: i64) -> Result<Tensor> {
    cuda(
        x,
        if BACKWARD {
            "cudnn_affine_grid_generator_backward"
        } else {
            "cudnn_affine_grid_generator"
        },
    )?;
    let size = [n, c, h, w];
    torch_check!(
        size.iter().all(|&v| v > 0 && i32::try_from(v).is_ok()),
        "expected positive spatial transformer dimensions"
    );
    torch_check!(
        matches!(x.dtype(), ScalarType::Half | ScalarType::Float | ScalarType::Double),
        "unsupported spatial transformer dtype {}",
        x.dtype()
    );
    if BACKWARD {
        torch_check!(
            x.sizes().as_slice() == [n, h, w, 2],
            "expected grid gradient of shape [{n}, {h}, {w}, 2]"
        );
        let dt = ops::affine_grid_generator_backward::call(x, &size, true)?;
        ops::contiguous::call(&dt, torch2rust_c10::MemoryFormat::Contiguous)
    } else {
        torch_check!(x.sizes().as_slice() == [n, 2, 3], "expected theta of shape [{n}, 2, 3]");
        ops::affine_grid_generator::call(x, &size, true)
    }
}
