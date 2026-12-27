// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/FractionalMaxPool2d.cpp
//   merged  aten/src/ATen/native/FractionalMaxPool3d.cpp
//   merged  aten/src/ATen/native/FractionalMaxPooling.h
//   replaced aten/src/ATen/native/cuda/FractionalMaxPool2d.cu
//   replaced aten/src/ATen/native/cuda/FractionalMaxPool3d.cu

//! Select a different grid of stride-one maxima for each batch and channel.
//! Samples, intervals and indices stay on the input device.
use super::{adaptive_max_pooling, resize::resize_output};
use crate::ops::fractional_max_pool3d_output::Precomputed;
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{Result, ScalarType, TensorOptions, torch_check};

fn check<const N: usize>(x: &Tensor, k: &[i64], size: &[i64]) -> Result<()> {
    let shape = x.sizes();
    let rank = shape.len();
    torch_check!(
        (rank == N + 1 || rank == N + 2) && shape[1..].iter().all(|&s| s > 0),
        "fractional_max_pool{N}d: invalid input shape {shape:?}"
    );
    torch_check!(
        k.len() == N && size.len() == N,
        "fractional_max_pool{N}d: expected {N} kernel and output dimensions"
    );
    for (d, &length) in size.iter().enumerate() {
        let extent = shape[rank - N + d];
        torch_check!(
            k[d] > 0
                && k[d] <= extent
                && length >= 0
                && length <= extent - k[d] + i64::from(N == 2),
            "fractional_max_pool{N}d: pool size {} too large relative to input size {extent}",
            k[d]
        );
    }
    Ok(())
}

pub fn shape<const N: usize>(
    outputs: &mut StructuredOutputs,
    x: &Tensor,
    k: &[i64],
    size: &[i64],
    samples: &Tensor,
) -> Result<()> {
    check::<N>(x, k, size)?;
    let mut shape = x.sizes();
    let rank = shape.len();
    let batch = if rank == N + 2 { shape[0] } else { 1 };
    let r = samples.sizes();
    torch_check!(
        x.dtype() == samples.dtype(),
        "Expect _random_samples to have the same dtype as input"
    );
    torch_check!(
        x.device() == samples.device(),
        "Expected input and random samples on the same device"
    );
    torch_check!(
        r.len() == 3 && r[0] >= batch && r[1] == shape[rank - N - 1] && r[2] == N as i64,
        "Expect _random_samples of shape (batch, channels, {N}), got {r:?}"
    );
    shape[rank - N..].copy_from_slice(size);
    outputs.set_output_raw_strided(0, &shape, None, x.options())?;
    outputs.set_output_raw_strided(
        1,
        &shape,
        None,
        TensorOptions { dtype_opt: Some(ScalarType::Long), ..x.options() },
    )
}

pub fn shape3(
    outputs: &mut StructuredOutputs,
    x: &Tensor,
    k: &[i64],
    size: &[i64],
    samples: &Tensor,
) -> Result<Precomputed> {
    shape::<3>(outputs, x, k, size, samples)?;
    Ok(Precomputed {
        poolsizet: k[0],
        poolsizeh: k[1],
        poolsizew: k[2],
        outputt: size[0],
        outputh: size[1],
        outputw: size[2],
        numbatch: if x.dim() == 5 { x.try_size(0)? } else { 1 },
        numplanes: x.try_size(-4)?,
        inputt: x.try_size(-3)?,
        inputh: x.try_size(-2)?,
        inputw: x.try_size(-1)?,
    })
}

fn intervals(sample: &Tensor, last: i64, count: i64) -> Result<Tensor> {
    let sample = ops::reshape::call(sample, &[-1, 1])?;
    let end =
        ops::full_like::call(&sample, last.into(), Some(ScalarType::Long), None, None, None, None)?;
    if count == 1 {
        return Ok(end);
    }
    let sample = if !sample.device().is_cpu() && sample.dtype().is_reduced_floating_type() {
        sample.try_to(ScalarType::Float)?
    } else {
        sample
    };
    let constant = |n: i64| ops::full_like::call(&sample, n.into(), None, None, None, None, None);
    let alpha = constant(last)?.try_div(&constant(count - 1)?)?;
    let seq = ops::arange::call(
        (count - 1).into(),
        Some(ScalarType::Long),
        None,
        Some(sample.device()),
        None,
    )?
    .try_to(sample.dtype())?;
    let shift = |x: &Tensor| x.try_mul(&alpha)?.try_to(ScalarType::Long);
    let starts = shift(&sample.try_add(&seq)?)?.try_sub(&shift(&sample)?)?;
    ops::cat::call(&[starts, end], 1)
}

pub fn out<const N: usize>(
    x: &Tensor,
    k: &[i64],
    size: &[i64],
    samples: &Tensor,
    y: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    if y.numel() == 0 {
        return Ok(());
    }
    if !x.is_floating_point() {
        return Err(crate::dispatch_macros::dtype_not_implemented(
            "fractional_max_pool",
            x.dtype(),
        ));
    }
    let (mut values, mut places) = if N == 2 {
        ops::max_pool2d_with_indices::call(x, k, &[1], &[0], &[1], false)?
    } else {
        ops::max_pool3d_with_indices::call(x, k, &[1], &[0], &[1], false)?
    };
    let batch = if x.dim() == N as i64 + 2 { x.try_size(0)? } else { 1 };
    let samples = ops::narrow::call(samples, 0, 0, batch)?;
    let mut shape = values.sizes();
    let rank = shape.len();
    for (d, &length) in size.iter().enumerate() {
        let axis = rank - N + d;
        // 2D stores width before height. 3D stores depth, height, width.
        let column = if N == 2 { 1 - d } else { d };
        let sample = ops::select::call(&samples, 2, column as i64)?;
        let starts = intervals(&sample, shape[axis] - 1, length)?;
        shape[axis] = length;
        let mut view = shape.clone();
        view[rank - N..].fill(1);
        view[axis] = length;
        let idx = ops::expand::call(&ops::reshape::call(&starts, &view)?, &shape, false)?;
        values = ops::gather::call(&values, axis as i64, &idx, false)?;
        places = ops::gather::call(&places, axis as i64, &idx, false)?;
    }
    ops::copy_::call(y, &values, false)?;
    ops::copy_::call(indices, &places, false)?;
    Ok(())
}

fn check_grad<const N: usize>(
    g: &Tensor,
    x: &Tensor,
    k: &[i64],
    size: &[i64],
    indices: &Tensor,
) -> Result<()> {
    check::<N>(x, k, size)?;
    let mut expected = x.sizes();
    let start = expected.len() - N;
    expected[start..].copy_from_slice(size);
    torch_check!(
        g.sizes() == expected
            && indices.sizes() == expected
            && indices.dtype() == ScalarType::Long
            && g.dtype() == x.dtype(),
        "fractional_max_pool{N}d_backward: invalid gradient or indices"
    );
    torch_check!(
        g.device() == x.device() && indices.device() == x.device(),
        "expected all tensors on the same device"
    );
    Ok(())
}

pub fn backward_shape(
    outputs: &mut StructuredOutputs,
    g: &Tensor,
    x: &Tensor,
    k: &[i64],
    size: &[i64],
    i: &Tensor,
) -> Result<()> {
    check_grad::<2>(g, x, k, size, i)?;
    outputs.set_output_raw_strided(0, &x.sizes(), None, x.options())
}

pub fn backward3_out(
    g: &Tensor,
    x: &Tensor,
    k: &[i64],
    size: &[i64],
    i: &Tensor,
    dest: &Tensor,
) -> Result<Tensor> {
    check_grad::<3>(g, x, k, size, i)?;
    torch_check!(
        dest.device() == x.device() && dest.dtype() == x.dtype(),
        "invalid grad_input device or dtype"
    );
    torch_check!(
        !dest.is_same(g) && !dest.is_same(i),
        "grad_input must be distinct from grad_output and indices"
    );
    resize_output(dest, &x.sizes())?;
    if !x.is_meta() {
        adaptive_max_pooling::backward::<3>(g, x, i, dest)?;
    }
    Ok(dest.shallow_clone())
}

pub fn backward3(g: &Tensor, x: &Tensor, k: &[i64], size: &[i64], i: &Tensor) -> Result<Tensor> {
    let dest = ops::empty::call(&[0], Some(x.dtype()), None, Some(x.device()), None, None)?;
    backward3_out(g, x, k, size, i, &dest)
}
