// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/PadNd.h
//   partial aten/src/ATen/native/PadNd.cpp (missing: quantized tensors)

use crate::{Tensor, ops};
use torch2rust_c10::{
    MemoryFormat, Result, Scalar, ScalarType, torch_check, torch_check_not_implemented, torch_error,
};

const MODES: [&str; 4] = ["reflect", "replicate", "circular", "constant"];

pub fn pad(input: &Tensor, pad: &[i64], mode: &str, value: Option<f64>) -> Result<Tensor> {
    let kind = MODES
        .iter()
        .position(|&m| m == mode)
        .ok_or_else(|| torch_error!(NotImplemented, "Unrecognised padding mode {mode}"))?;
    _pad_enum(input, pad, kind as i64, value)
}

pub fn _pad_enum(input: &Tensor, pad: &[i64], mode: i64, value: Option<f64>) -> Result<Tensor> {
    let rank = input.dim() as usize;
    torch_check!(pad.len().is_multiple_of(2), "Padding length must be divisible by 2");
    let n = pad.len() / 2;
    torch_check!(
        n <= rank,
        "Padding length should be less than or equal to two times the input dimension but got padding length {} and input of dimension {rank}",
        pad.len()
    );
    if mode == 3 {
        return ops::constant_pad_nd::call(input, pad, Scalar::Double(value.unwrap_or_default()));
    }
    if value.unwrap_or_default() != 0.0 {
        let name = MODES
            .get(mode as usize)
            .ok_or_else(|| torch_error!(Runtime, "Invalid padding mode ({mode})"))?;
        return Err(torch_error!(
            Runtime,
            "Padding mode \"{name}\" doesn't take in value argument"
        ));
    }
    torch_check_not_implemented!(
        (1..=3).contains(&n) && (1..=2).contains(&(rank - n)) && (0..=2).contains(&mode),
        "Padding size {} is not supported for {rank}D input tensor.\nSupported combinations for non-constant padding:\n  - 2D or 3D input: padding size = 2 (pads last dimension)\n  - 3D or 4D input: padding size = 4 (pads last 2 dimensions)\n  - 4D or 5D input: padding size = 6 (pads last 3 dimensions)",
        pad.len()
    );
    if mode == 2 {
        return ops::_pad_circular::call(input, pad);
    }
    match (mode, n) {
        (0, 1) => ops::reflection_pad1d::call(input, pad),
        (0, 2) => ops::reflection_pad2d::call(input, pad),
        (0, 3) => ops::reflection_pad3d::call(input, pad),
        (1, 1) => ops::replication_pad1d::call(input, pad),
        (1, 2) => ops::replication_pad2d::call(input, pad),
        (1, 3) => ops::replication_pad3d::call(input, pad),
        _ => unreachable!(),
    }
}

fn edge_sizes<const N: usize, const MODE: i64>(input: &Tensor, pad: &[i64]) -> Result<Vec<i64>> {
    let rank = input.dim() as usize;
    let n = N;
    let mode = MODE;
    torch_check!(
        pad.len() == 2 * N,
        "padding size is expected to be {}, but got: {}",
        2 * N,
        pad.len()
    );
    torch_check!(rank == N + 1 || rank == N + 2, "Expected {}D or {}D input", N + 1, N + 2);
    let mut result = input.sizes().to_vec();
    let sizes = input.sizes();
    torch_check!(
        !sizes[rank - n - 1..].contains(&0),
        "Expected {}D or {}D (batch mode) tensor with possibly 0 batch size and other non-zero dimensions for input, but got: {sizes:?}",
        n + 1,
        n + 2
    );
    let mut nonempty = false;
    for (i, p) in pad.as_chunks::<2>().0.iter().enumerate() {
        let size = sizes[rank - 1 - i];
        torch_check!(
            mode != 0 || p[0].max(p[1]) < size,
            "Padding size should be less than the corresponding input dimension, but got: padding ({}, {}) at dimension {} of input {sizes:?}",
            p[0],
            p[1],
            rank - 1 - i
        );
        result[rank - 1 - i] = output_size(size, p)?;
        nonempty |= result[rank - 1 - i] > 0;
    }
    torch_check!(nonempty, "input is too small for the requested padding");
    let dtype = input.dtype();
    torch_check_not_implemented!(
        input.device().is_mps()
            || !(matches!(dtype, ScalarType::Bool | ScalarType::ComplexHalf)
                || dtype.is_barebones_unsigned_type()),
        "\"{}_pad{n}d\" not implemented for '{dtype:?}'",
        if mode == 0 { "reflection" } else { "replication" }
    );
    Ok(result)
}

// CUDA allocates reflection and replication outputs and their gradients
// in contiguous order. CPU kernels also handle channels-last output directly.
fn edge_format(input: &Tensor) -> MemoryFormat {
    if input.device().is_cuda() { MemoryFormat::Contiguous } else { input.suggest_memory_format() }
}

pub fn edge_shape<const N: usize, const MODE: i64>(
    outputs: &mut crate::StructuredOutputs,
    input: &Tensor,
    pad: &[i64],
) -> Result<()> {
    let shape = edge_sizes::<N, MODE>(input, pad)?;
    let mut options = input.options();
    options.memory_format_opt = Some(edge_format(input));
    outputs.set_output_raw_strided(0, &shape, None, options)
}

pub fn grad_check<const N: usize, const MODE: i64>(
    grad: &Tensor,
    input: &Tensor,
    pad: &[i64],
) -> Result<()> {
    let shape = edge_sizes::<N, MODE>(input, pad)?;
    torch_check!(
        grad.sizes().as_slice() == shape,
        "Expected grad_output of size {shape:?}, got {:?}",
        grad.sizes()
    );
    torch_check!(
        grad.dtype() == input.dtype() && grad.device() == input.device(),
        "grad_output must match input dtype and device"
    );
    torch_check_not_implemented!(
        grad.dtype().is_floating_type() || grad.dtype().is_complex_type(),
        "padding backward not implemented for {:?}",
        grad.dtype()
    );
    Ok(())
}

pub fn grad_shape<const N: usize, const MODE: i64>(
    outputs: &mut crate::StructuredOutputs,
    grad: &Tensor,
    input: &Tensor,
    pad: &[i64],
) -> Result<()> {
    grad_check::<N, MODE>(grad, input, pad)?;
    let mut options = input.options();
    options.memory_format_opt = Some(edge_format(input));
    outputs.set_output_raw_strided(0, &input.sizes(), None, options)
}

pub fn edge_out<const MODE: i64>(input: &Tensor, pad: &[i64], out: &Tensor) -> Result<()> {
    // ReflectionPad.cpp and ReplicationPadding.cpp restride these CPU
    // destinations even when the structured shape check did not resize.
    if input.is_cpu() && (pad.len() == 6 || (MODE == 1 && pad.len() == 4)) {
        crate::native::resize::resize_(out, &out.sizes(), Some(edge_format(input)))?;
    }
    ops::copy_::call(out, &edges(input, pad, MODE)?, false)?;
    Ok(())
}

pub fn reflection_pad2d(input: &Tensor, pad: &[i64]) -> Result<Tensor> {
    edge_sizes::<2, 0>(input, pad)?;
    ops::contiguous::call(&edges(input, pad, 0)?, edge_format(input))
}

pub fn write_out(result: Tensor, out: &Tensor) -> Result<Tensor> {
    torch_check!(
        result.dtype() == out.dtype() && result.device() == out.device(),
        "out must match input dtype and device"
    );
    crate::native::resize::resize_output(out, &result.sizes())?;
    ops::copy_::call(out, &result, false)
}

pub fn reflection_pad2d_out(input: &Tensor, pad: &[i64], out: &Tensor) -> Result<Tensor> {
    write_out(reflection_pad2d(input, pad)?, out)
}

// Fold the borders into the interior in reverse order. Each add completes before
// the next one, including when both borders contribute to the same input.
pub fn backward<const N: usize, const MODE: i64>(
    grad: &Tensor,
    input: &Tensor,
    pad: &[i64],
) -> Result<Tensor> {
    grad_check::<N, MODE>(grad, input, pad)?;
    if grad.is_cpu() && grad.numel() > 0 {
        // Accumulate one spatial plane at a time in row-major order. A separate
        // reduction per axis would round intermediate sums differently for halves.
        let shape = input.sizes();
        let spatial = &shape[shape.len() - N..];
        let width = spatial.iter().product::<i64>();
        let planes = input.numel() / width;
        let indices = ops::arange::call(
            width.into(),
            Some(ScalarType::Long),
            None,
            Some(input.device()),
            None,
        )?;
        let places = edges(&ops::view::call(&indices, spatial)?, pad, MODE)?;
        let places = ops::reshape::call(&places, &[1, -1])?;
        let grad = ops::reshape::call(grad, &[planes, -1])?;
        let places = ops::expand::call(&places, &grad.sizes(), false)?;
        let result = ops::zeros::call(
            &[planes, width],
            Some(input.dtype()),
            None,
            Some(input.device()),
            None,
        )?;
        ops::scatter_add_::call(&result, 1, &places, &grad)?;
        return ops::contiguous::call(&ops::view::call(&result, &shape)?, edge_format(input));
    }
    // Keep corner contributions in float across axes. CUDA's reduced atomic
    // adds round in an unspecified order (see test_padding_gradient_rounds_the_full_sum).
    let dtype = if (grad.device().is_mps() || (grad.device().is_cuda() && N > 1))
        && matches!(grad.dtype(), ScalarType::Half | ScalarType::BFloat16)
    {
        ScalarType::Float
    } else {
        grad.dtype()
    };
    let mut g = grad.try_to(dtype)?;
    for (i, p) in pad.as_chunks::<2>().0.iter().enumerate().rev() {
        let d = input.dim() - 1 - i as i64;
        let size = input.try_size(d)?;
        let length = g.try_size(d)?;
        let left = p[0].clamp(0, length);
        let right = p[1].clamp(0, length);
        let mut sizes = g.sizes();
        sizes[d as usize] = size;
        let next = ops::zeros::call(&sizes, Some(g.dtype()), None, Some(g.device()), None)?;
        let middle = length - left - right;
        if middle > 0 {
            let dst = ops::narrow::call(&next, d, p[0].saturating_neg().max(0), middle)?;
            ops::copy_::call(&dst, &ops::narrow::call(&g, d, left, middle)?, false)?;
        }
        for (leading, count, start) in [(true, left, 0), (false, right, length - right)] {
            if count == 0 {
                continue;
            }
            let part = ops::narrow::call(&g, d, start, count)?;
            let (offset, values) = if MODE == 0 {
                let offset = if leading { p[0] - count + 1 } else { size - 1 - p[1] };
                (offset, ops::flip::call(&part, &[d])?)
            } else {
                (
                    if leading { 0 } else { size - 1 },
                    ops::sum_dim_intlist::call(&part, Some(&[d]), true, None)?,
                )
            };
            let dst = ops::narrow::call(&next, d, offset, values.try_size(d)?)?;
            ops::add_::call(&dst, &values, Scalar::Long(1))?;
        }
        g = next;
    }
    ops::contiguous::call(&g.try_to(grad.dtype())?, edge_format(input))
}

pub fn backward_out<const N: usize, const MODE: i64>(
    grad: &Tensor,
    input: &Tensor,
    pad: &[i64],
    out: &Tensor,
) -> Result<Tensor> {
    write_out(backward::<N, MODE>(grad, input, pad)?, out)
}

pub fn grad_impl<const N: usize, const MODE: i64>(
    grad: &Tensor,
    input: &Tensor,
    pad: &[i64],
    out: &Tensor,
) -> Result<()> {
    backward_out::<N, MODE>(grad, input, pad, out)?;
    Ok(())
}

fn output_size(size: i64, p: &[i64]) -> Result<i64> {
    let length = i128::from(size) + i128::from(p[0]) + i128::from(p[1]);
    torch_check!(
        (0..=i128::from(i64::MAX)).contains(&length),
        "Invalid padded dimension size {length}"
    );
    Ok(length as i64)
}

pub fn constant_pad_nd(input: &Tensor, pad: &[i64], value: Scalar) -> Result<Tensor> {
    torch_check!(
        pad.len().is_multiple_of(2),
        "Length of pad must be even but instead it equals {}",
        pad.len()
    );
    let mut sizes = input.sizes();
    torch_check!(
        pad.len() / 2 <= sizes.len(),
        "Length of pad should be no more than twice the number of dimensions of the input. Pad length is {} while the input has {} dimensions.",
        pad.len(),
        sizes.len()
    );
    let mut source = input.shallow_clone();
    for (i, p) in pad.as_chunks::<2>().0.iter().enumerate().rev() {
        let d = sizes.len() - 1 - i;
        let start = p[0].saturating_neg().max(0);
        let len = sizes[d] - start + p[1].min(0).max(-sizes[d]);
        torch_check!(
            p[1] >= -sizes[d] && p[0] >= -sizes[d] && len >= 0,
            "narrow(): length must be non-negative."
        );
        if len != sizes[d] {
            source = ops::narrow::call(&source, d as i64, start, len)?;
        }
        sizes[d] = output_size(sizes[d], p)?;
    }
    if pad.iter().all(|&v| v <= 0) {
        return ops::clone::call(&source, None);
    }
    let output = ops::empty::call(
        &sizes,
        Some(input.dtype()),
        None,
        Some(input.device()),
        None,
        Some(input.suggest_memory_format()),
    )?;
    ops::fill__scalar::call(&output, value)?;
    let mut target = output.shallow_clone();
    for (i, p) in pad.as_chunks::<2>().0.iter().enumerate() {
        let d = input.dim() - 1 - i as i64;
        if p[0].max(p[1]) > 0 {
            target = ops::narrow::call(&target, d, p[0].max(0), source.try_size(d)?)?;
        }
    }
    ops::copy_::call(&target, &source, false)?;
    Ok(output)
}

pub fn _pad_circular(input: &Tensor, pad: &[i64]) -> Result<Tensor> {
    torch_check!(
        (1..=2).contains(&(input.dim() - (pad.len() / 2) as i64)),
        "Invalid padding size, expected 1 or 2 non-padded dimensions"
    );
    let mut shape = input.sizes();
    let rank = shape.len();
    let mut center = input.shallow_clone();
    for (i, p) in pad.as_chunks::<2>().0.iter().enumerate() {
        let d = rank - 1 - i;
        let size = shape[d];
        torch_check!(
            p[0].max(p[1]) <= size,
            "Padding value causes wrapping around more than once."
        );
        shape[d] = output_size(size, p)?;
        let start = p[0].saturating_neg().max(0);
        let len = size + p[1].min(0) - start.min(size);
        torch_check!(
            len >= p[0].max(p[1]).max(0),
            "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location"
        );
        center = ops::narrow::call(&center, d as i64, start, len)?;
    }
    let out =
        ops::empty::call(&shape, Some(input.dtype()), None, Some(input.device()), None, None)?;
    let mut target = out.shallow_clone();
    for (i, p) in pad.as_chunks::<2>().0.iter().enumerate() {
        let d = (rank - 1 - i) as i64;
        target = ops::narrow::call(&target, d, p[0].max(0), center.try_size(d)?)?;
    }
    ops::copy_::call(&target, &center, false)?;
    // Extend the initialized rectangle one axis at a time. Each copy writes a
    // disjoint slice, so corners are read only after they have been filled.
    for (i, p) in pad.as_chunks::<2>().0.iter().enumerate() {
        let d = (rank - 1 - i) as i64;
        let mut region = out.shallow_clone();
        for (j, q) in pad.as_chunks::<2>().0.iter().enumerate().skip(i + 1) {
            let axis = (rank - 1 - j) as i64;
            region = ops::narrow::call(&region, axis, q[0].max(0), center.try_size(axis)?)?;
        }
        let left = p[0].max(0);
        let end = left + center.try_size(d)?;
        for (from, to, count) in [(end - left, 0, left), (left, end, p[1].max(0))] {
            if count > 0 {
                let src = ops::narrow::call(&region, d, from, count)?;
                let dst = ops::narrow::call(&region, d, to, count)?;
                ops::copy_::call(&dst, &src, false)?;
            }
        }
    }
    Ok(out)
}

// Reflection and replication join the two borders and the surviving interior.
fn edges(input: &Tensor, pad: &[i64], mode: i64) -> Result<Tensor> {
    let mut x = input.shallow_clone();
    if pad.len() < 2 {
        return ops::clone::call(input, Some(MemoryFormat::Contiguous));
    }
    for (i, p) in pad.as_chunks::<2>().0.iter().enumerate() {
        let d = input.dim() - 1 - i as i64;
        let size = x.try_size(d)?;
        let length = output_size(size, p)?;
        let left = p[0].clamp(0, length);
        let right = p[1].clamp(0, length);
        let middle = length - left - right;
        let start = p[0].saturating_neg().clamp(0, size);
        let center = ops::narrow::call(&x, d, start, middle)?;
        let border = |count: i64, leading: bool| -> Result<Tensor> {
            match mode {
                0 => {
                    let offset = if leading { p[0] - count + 1 } else { size - 1 - p[1] };
                    ops::flip::call(&ops::narrow::call(&x, d, offset, count)?, &[d])
                }
                1 => {
                    let mut shape = x.sizes();
                    shape[d as usize] = count;
                    ops::expand::call(
                        &ops::narrow::call(&x, d, if leading { 0 } else { size - 1 }, 1)?,
                        &shape,
                        false,
                    )
                }
                _ => unreachable!(),
            }
        };
        let mut parts = Vec::with_capacity(3);
        if left > 0 {
            parts.push(border(left, true)?);
        }
        parts.push(center.shallow_clone());
        if right > 0 {
            parts.push(border(right, false)?);
        }
        x = ops::cat::call(&parts, d)?;
    }
    Ok(x)
}
