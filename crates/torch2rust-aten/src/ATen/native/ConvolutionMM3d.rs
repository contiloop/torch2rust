// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/ConvolutionMM3d.cpp
//   replaced aten/src/ATen/native/ConvolutionMM3d.h
//   replaced aten/src/ATen/native/NaiveConvolutionTranspose2d.cpp
//   replaced aten/src/ATen/native/NaiveConvolutionTranspose3d.cpp
//   replaced aten/src/ATen/native/cuda/DepthwiseConv3d.cu
//   replaced aten/src/ATen/native/cuda/NaiveConvolutionTranspose2d.cu
//   replaced aten/src/ATen/native/cuda/NaiveConvolutionTranspose3d.cu

//! The native convolution entry points have stricter shape and type rules
//! than convolution itself. Reuse its checked geometry and device kernels.

#![allow(clippy::too_many_arguments)]

use super::{ConvParams, batchify, result_memory_format, unbatchify};
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, ScalarType, TensorOptions, torch_check, torch_error};

fn backend(x: &Tensor, name: &str) -> Result<()> {
    if x.is_mps() {
        if name == "_slow_conv2d_forward" {
            return Err(torch_error!(
                Runtime,
                "slow_conv2d_forward_mps should not be called for both tensors on MPS device"
            ));
        }
        return Err(torch_error!(
            NotImplemented,
            "The operator 'aten::{name}' is not currently implemented for the MPS device."
        ));
    }
    Ok(())
}

fn check_type(x: &Tensor, name: &str, integral: bool) -> Result<()> {
    use ScalarType::*;
    let cpu_int = x.is_cpu()
        && (x.dtype() == Long || integral && matches!(x.dtype(), Byte | Char | Short | Int));
    if !cpu_int && !matches!(x.dtype(), Half | BFloat16 | Float | Double) {
        return Err(crate::dispatch_macros::dtype_not_implemented(name, x.dtype()));
    }
    Ok(())
}

fn check<const D: usize>(k: &[i64], stride: &[i64], padding: &[i64]) -> Result<()> {
    for (name, v) in [("kernel_size", k), ("stride", stride), ("padding", padding)] {
        torch_check!(v.len() == D, "{D}D {name} expected");
    }
    torch_check!(k.iter().all(|&v| v > 0), "kernel size should be greater than zero");
    torch_check!(stride.iter().all(|&v| v > 0), "stride should be greater than zero");
    Ok(())
}

// The native entry points accept negative padding. The common convolution
// takes nonnegative padding, so crop the input or extend the adjoint instead.
fn padding_parts(padding: &[i64]) -> Result<(Vec<i64>, Vec<i64>)> {
    let positive = padding.iter().map(|&p| p.max(0)).collect();
    let mut border = Vec::new();
    if padding.iter().any(|&p| p < 0) {
        for &p in padding.iter().rev() {
            let width = p
                .min(0)
                .checked_neg()
                .filter(|&w| w <= i64::MAX / 2)
                .ok_or_else(|| torch_error!(Runtime, "padding overflow"))?;
            border.extend([width, width]);
        }
    }
    Ok((positive, border))
}

// CPU Unfold2d.cpp uses the same origin for copy and accumulation, in
// both contiguous and channels-last layouts. Unless either pad is positive,
// negative pads reduce the output size without shifting the first window.
// Move the whole crop to the trailing edge, and restore that edge in dx.
fn unfold_padding(x: &Tensor, padding: &[i64]) -> Result<(Vec<i64>, Vec<i64>)> {
    let (positive, mut border) = padding_parts(padding)?;
    if x.is_cpu() && padding.len() == 2 && padding.iter().all(|&p| p <= 0) {
        for pair in border.as_chunks_mut::<2>().0 {
            pair[1] += pair[0];
            pair[0] = 0;
        }
    }
    Ok((positive, border))
}

fn crop(input: &Tensor, border: &[i64]) -> Result<Tensor> {
    if border.is_empty() {
        return Ok(input.shallow_clone());
    }
    let crop: Vec<_> = border.iter().map(|w| -w).collect();
    ops::constant_pad_nd::call(input, &crop, 0.into())
}

fn extend(input: Tensor, border: &[i64]) -> Result<Tensor> {
    if border.is_empty() {
        return Ok(input);
    }
    ops::constant_pad_nd::call(&input, border, 0.into())
}

fn transpose(
    input: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    op: &[i64],
    d: &[i64],
) -> Result<Tensor> {
    let (positive, border) = padding_parts(p)?;
    if border.is_empty() {
        return ops::convolution::call(input, w, b, s, p, d, true, op, 1);
    }
    let result =
        extend(ops::convolution::call(input, w, None, s, &positive, d, true, op, 1)?, &border)?;
    if let Some(bias) = b {
        let mut shape = vec![1; d.len() + 2];
        shape[1] = result.try_size(1)?;
        return result.try_add(&ops::reshape::call(bias, &shape)?);
    }
    Ok(result)
}

fn filter<const D: usize>(w: &Tensor, k: &[i64]) -> Result<Tensor> {
    torch_check!(w.numel() > 0, "non-empty weight tensor expected");
    if w.dim() == 2 {
        let mut shape = vec![w.try_size(0)?, -1];
        shape.extend(k);
        return ops::reshape::call(w, &shape);
    }
    let size = w.sizes();
    torch_check!(
        size.len() == D + 2 && &size[2..] == k,
        "weight shape {size:?} does not match kernel_size {k:?}"
    );
    Ok(w.shallow_clone())
}

fn write(out: &Tensor, value: Tensor) -> Result<Tensor> {
    torch_check!(
        out.device() == value.device() && out.dtype() == value.dtype(),
        "output must match input dtype and device"
    );
    let format = value.suggest_memory_format();
    if out.sizes() != value.sizes() {
        ops::resize_::call(out, &value.sizes(), Some(format))?;
    }
    torch_check!(out.is_contiguous(format), "output tensor must be contiguous");
    ops::copy_::call(out, &value, false)
}

pub fn forward<const D: usize>(
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
) -> Result<Tensor> {
    backend(x, if D == 2 { "_slow_conv2d_forward" } else { "slow_conv3d_forward" })?;
    check::<D>(k, s, p)?;
    let xs = x.sizes();
    torch_check!(
        xs.len() == D + 2 && xs[2..].iter().all(|&d| d > 0),
        "Expected {}D input tensor, but got: {xs:?}",
        D + 2
    );
    let w = filter::<D>(w, k)?;
    let groups = if D == 3 {
        xs[1]
            .checked_div(w.try_size(1)?)
            .ok_or_else(|| torch_error!(Runtime, "non-empty weight tensor expected"))?
    } else {
        1
    };
    check_type(x, if D == 2 { "slow_conv2d_cpu" } else { "slow_conv3d_cpu" }, true)?;
    let (positive, border) = unfold_padding(x, p)?;
    ops::convolution::call(&crop(x, &border)?, &w, b, s, &positive, &[1], false, &[0], groups)
}

pub fn forward_out<const D: usize>(
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    out: &Tensor,
) -> Result<Tensor> {
    backend(x, if D == 2 { "_slow_conv2d_forward.output" } else { "slow_conv3d_forward.output" })?;
    write(out, forward::<D>(x, w, k, b, s, p)?)
}

type Gradients = (Option<Tensor>, Option<Tensor>, Option<Tensor>);
pub fn backward(
    dy: &Tensor,
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    mask: [bool; 3],
) -> Result<Gradients> {
    backend(x, "_slow_conv2d_backward.output_mask")?;
    check::<2>(k, s, p)?;
    let weight = filter::<2>(w, k)?;
    if !x.is_floating_point() && (mask[0] || mask[1]) {
        return Err(crate::dispatch_macros::dtype_not_implemented(
            "slow_conv2d_backward",
            x.dtype(),
        ));
    }
    let (positive, border) = unfold_padding(x, p)?;
    let (dx, dw, db) = ops::convolution_backward::call(
        dy,
        &crop(x, &border)?,
        &weight,
        Some(&[weight.try_size(0)?]),
        s,
        &positive,
        &[1, 1],
        false,
        &[0, 0],
        1,
        mask,
    )?;
    let dx = dx.map(|g| extend(g, &border)).transpose()?;
    Ok((dx, dw.map(|g| ops::reshape::call(&g, &w.sizes())).transpose()?, db))
}

pub fn backward_out(
    dy: &Tensor,
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    dx: &Tensor,
    dw: &Tensor,
    db: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    backend(x, "_slow_conv2d_backward.grad_input")?;
    let (Some(gx), Some(gw), Some(gb)) = backward(dy, x, w, k, s, p, [true; 3])? else {
        return Err(torch_error!(Internal, "missing convolution gradients"));
    };
    Ok((write(dx, gx)?, write(dw, gw)?, write(db, gb)?))
}

pub fn dilated<const D: usize>(
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    d: &[i64],
) -> Result<Tensor> {
    backend(x, if D == 2 { "slow_conv_dilated2d" } else { "slow_conv_dilated3d" })?;
    check::<D>(k, s, p)?;
    torch_check!(d.len() == D && w.dim() == D as i64 + 2, "invalid dilation or weight dimensions");
    let (x, batched) = batchify(x, D as i64, "slow_conv_dilated")?;
    let w = filter::<D>(w, k)?;
    check_type(&x, "slow_conv_dilated<>", false)?;
    let (positive, border) = padding_parts(p)?;
    unbatchify(
        ops::convolution::call(&crop(&x, &border)?, &w, b, s, &positive, d, false, &[0], 1)?,
        batched,
    )
}

pub fn depthwise<const D: usize>(
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    d: &[i64],
) -> Result<Tensor> {
    backend(x, if D == 2 { "_conv_depthwise2d" } else { "conv_depthwise3d" })?;
    check::<D>(k, s, p)?;
    torch_check!(
        w.dim() == D as i64 + 2 && w.try_size(1)? == 1 && d.len() == D,
        "invalid depthwise convolution filter or dilation"
    );
    torch_check!(D != 2 || (x.dim() == 4 && x.numel() > 0), "Expected 4D input tensor");
    let (x, batched) = batchify(x, D as i64, "depthwise convolution")?;
    let w = filter::<D>(w, k)?;
    check_type(&x, "depthwise convolution", false)?;
    unbatchify(ops::convolution::call(&x, &w, b, s, p, d, false, &[0], x.try_size(1)?)?, batched)
}

pub fn depthwise_out(
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    d: &[i64],
    out: &Tensor,
) -> Result<Tensor> {
    write(out, depthwise::<2>(x, w, k, b, s, p, d)?)
}

pub fn transpose2d_shape(
    outputs: &mut StructuredOutputs,
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    op: &[i64],
    d: &[i64],
) -> Result<()> {
    backend(x, "slow_conv_transpose2d.out")?;
    check::<2>(k, s, p)?;
    torch_check!(
        d.len() == 2 && op.len() == 2 && d.iter().all(|&v| v > 0),
        "invalid dilation or output padding"
    );
    torch_check!(
        x.numel() > 0 && matches!(x.dim(), 3 | 4),
        "non-empty 3D or 4D input tensor expected"
    );
    torch_check!(w.sizes().get(2..) == Some(k), "invalid transposed convolution weight");
    let (input, batched) = batchify(x, 2, "slow_conv_transpose2d")?;
    let (positive, border) = padding_parts(p)?;
    let params = ConvParams::new(w, [s, &positive, d], true, op, 1)?;
    let xs = input.sizes();
    let ws = w.sizes();
    params.check_shape(&xs, &ws, b)?;
    let mut shape = params.output_size(&xs, &ws)?;
    for (size, width) in shape.iter_mut().rev().zip(border.iter().step_by(2)) {
        *size = size
            .checked_add(2 * width)
            .ok_or_else(|| torch_error!(Runtime, "output size overflow"))?;
    }
    // In NaiveConvolutionTranspose2d the meta function resizes a contiguous
    // temporary. Only when contiguous() returns the input does the batch
    // dimension persist into the implementation and its output.
    if !batched {
        if x.is_contiguous(MemoryFormat::Contiguous) {
            crate::native::resize::resize_(x, &xs, None)?;
        } else {
            shape.remove(0);
        }
    }
    let options =
        TensorOptions { memory_format_opt: Some(result_memory_format(&input, w)), ..x.options() };
    outputs.set_output_raw_strided(0, &shape, None, options)
}

pub fn transpose2d_out(
    x: &Tensor,
    w: &Tensor,
    _k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    op: &[i64],
    d: &[i64],
    out: &Tensor,
) -> Result<()> {
    check_type(x, "slow_conv_transpose2d_out_cpu", false)?;
    let (input, batched) = batchify(x, 2, "slow_conv_transpose2d")?;
    let result = transpose(&input, w, b, s, p, op, d)?;
    ops::copy_::call(out, &unbatchify(result, batched)?, false)?;
    Ok(())
}

pub fn transpose3d(
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    op: &[i64],
    d: &[i64],
) -> Result<Tensor> {
    backend(x, "slow_conv_transpose3d")?;
    check::<3>(k, s, p)?;
    torch_check!(
        x.numel() > 0 && d.len() == 3 && op.len() == 3 && d.iter().all(|&v| v > 0),
        "invalid input, dilation or output padding"
    );
    torch_check!(w.sizes().get(2..) == Some(k), "invalid transposed convolution weight");
    let (input, batched) = batchify(x, 3, "slow_conv_transpose3d")?;
    check_type(x, "slow_conv_transpose3d_out_cpu", false)?;
    unbatchify(transpose(&input, w, b, s, p, op, d)?, batched)
}
pub fn transpose3d_out(
    x: &Tensor,
    w: &Tensor,
    k: &[i64],
    b: Option<&Tensor>,
    s: &[i64],
    p: &[i64],
    op: &[i64],
    d: &[i64],
    out: &Tensor,
) -> Result<Tensor> {
    write(out, transpose3d(x, w, k, b, s, p, op, d)?)
}
