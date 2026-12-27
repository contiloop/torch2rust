// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/AdaptiveMaxPooling2d.cpp
//   merged  aten/src/ATen/native/AdaptiveMaxPooling3d.cpp

//! Use the same device's indexed max reduction on each adaptive window.
//! The coordinate grid converts local offsets back to flat spatial indices.
use super::pool::{Averages, with_dense_writes};
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{Result, ScalarType, TensorOptions, torch_check};

pub fn shape<const N: usize>(
    outputs: &mut StructuredOutputs,
    input: &Tensor,
    size: &[i64],
) -> Result<()> {
    let mut shape = input.sizes();
    let rank = shape.len();
    torch_check!(
        rank == N + 1 || rank == N + 2,
        "adaptive_max_pool{N}d(): invalid input shape {shape:?}"
    );
    torch_check!(
        shape[1..].iter().all(|&s| s > 0),
        "adaptive_max_pool{N}d(): Expected input to have non-zero size for non-batch dimensions"
    );
    torch_check!(size.len() == N, "adaptive_max_pool{N}d: output_size must be {N}");
    shape[rank - N..].copy_from_slice(size);
    let options = TensorOptions {
        memory_format_opt: (N == 2 && rank == 4).then(|| input.suggest_memory_format()),
        ..input.options()
    };
    outputs.set_output_raw_strided(0, &shape, None, options)?;
    outputs.set_output_raw_strided(
        1,
        &shape,
        None,
        TensorOptions { dtype_opt: Some(ScalarType::Long), ..options },
    )
}

pub fn backward_shape<const N: usize>(
    outputs: &mut StructuredOutputs,
    grad: &Tensor,
    input: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    let sizes = input.sizes();
    let rank = sizes.len();
    let g = grad.sizes();
    torch_check!(
        (rank == N + 1 || rank == N + 2)
            && g.len() == rank
            && g[..rank - N] == sizes[..rank - N]
            && g[1..].iter().all(|&s| s > 0),
        "adaptive_max_pool{N}d_backward: invalid gradient shape {g:?}"
    );
    torch_check!(
        grad.dtype() == input.dtype()
            && indices.sizes() == g
            && indices.dtype() == ScalarType::Long,
        "invalid gradient or indices for adaptive_max_pool{N}d_backward"
    );
    outputs.set_output_raw_strided(
        0,
        &sizes,
        None,
        TensorOptions {
            memory_format_opt: (N == 2 && rank == 4).then(|| input.suggest_memory_format()),
            ..input.options()
        },
    )
}

pub fn out<const N: usize>(
    input: &Tensor,
    size: &[i64],
    out: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    if !input.is_floating_point() {
        return Err(crate::dispatch_macros::dtype_not_implemented(
            "adaptive_max_pool",
            input.dtype(),
        ));
    }
    if out.numel() == 0 {
        return Ok(());
    }
    let sizes = input.sizes();
    let spatial = &sizes[sizes.len() - N..];
    let windows: [_; N] =
        std::array::from_fn(|d| Averages::<N>::Adaptive.windows(d, spatial[d], size[d]));
    let grid = coordinates(input, spatial)?;
    let mut values = Vec::new();
    let mut places = Vec::new();
    for mut cell in 0..size.iter().product::<i64>() {
        let mut x = input.shallow_clone();
        let mut offset = grid.shallow_clone();
        for d in (0..N).rev() {
            let w = &windows[d][(cell % size[d]) as usize];
            cell /= size[d];
            let axis = d as i64 - N as i64;
            x = ops::narrow::call(&x, axis, w.start, w.count)?;
            offset = ops::narrow::call(&offset, axis, w.start, w.count)?;
        }
        let (v, i) = reduce_window(&x, &offset)?;
        values.push(v);
        places.push(i);
    }
    for (parts, dest) in [(&values, out), (&places, indices)] {
        let flat = ops::stack::call(parts, 1)?;
        let source = ops::reshape::call(&flat, &dest.sizes())?;
        if N == 3 {
            // AdaptiveMaxPooling3d.cpp addresses both outputs linearly.
            // Keep writes to holes in private storage.
            with_dense_writes(dest, false, |dense| {
                ops::copy_::call(dense, &source, false).map(drop)
            })?;
        } else {
            ops::copy_::call(dest, &source, false)?;
        }
    }
    Ok(())
}

pub(super) fn coordinates(input: &Tensor, spatial: &[i64]) -> Result<Tensor> {
    let count = spatial.iter().product::<i64>();
    let grid =
        ops::arange::call(count.into(), Some(ScalarType::Long), None, Some(input.device()), None)?;
    ops::reshape::call(&grid, spatial)
}

pub(super) fn reduce_window(x: &Tensor, offset: &Tensor) -> Result<(Tensor, Tensor)> {
    let count = offset.numel();
    let x = ops::reshape::call(x, &[-1, 1, count])?;
    let (v, i) = ops::max_pool2d_with_indices::call(&x, &[1, count], &[], &[0], &[1], false)?;
    let flat = |t: &Tensor| ops::reshape::call(t, &[-1]);
    Ok((flat(&v)?, ops::index_select::call(&flat(offset)?, 0, &flat(&i)?)?))
}

pub fn backward<const N: usize>(
    grad: &Tensor,
    _input: &Tensor,
    indices: &Tensor,
    out: &Tensor,
) -> Result<()> {
    if out.numel() == 0 {
        return Ok(());
    }
    let flat = |t: &Tensor| ops::flatten::call(t, -(N as i64), -1);
    let zeros = ops::zeros_like::call(&flat(out)?, None, None, None, None, None)?;
    let result = ops::scatter_add::call(&zeros, -1, &flat(indices)?, &flat(grad)?)?;
    ops::copy_::call(out, &ops::reshape::call(&result, &out.sizes())?, false)?;
    Ok(())
}

/// Only the adaptive volume operator zeroes a strided view and then writes
/// dense offsets. Ordinary and fractional pooling share the scatter below.
pub fn backward3_out(grad: &Tensor, input: &Tensor, indices: &Tensor, out: &Tensor) -> Result<()> {
    with_dense_writes(out, true, |dense| backward::<3>(grad, input, indices, dense))
}
