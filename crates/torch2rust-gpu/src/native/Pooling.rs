// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Pooling.mm (missing: 1d and 3d poolings, max_unpool)
//   partial aten/src/ATen/native/mps/operations/AdaptivePooling.mm (missing: adaptive_max_pool2d)
//   partial aten/src/ATen/native/mps/kernels/Pooling.metal (missing: 3d poolings, max_unpool)
//   replaced aten/src/ATen/native/cuda/AveragePool2d.cu
//   replaced aten/src/ATen/native/cuda/DilatedMaxPool2d.cu
//   replaced aten/src/ATen/native/cuda/AdaptiveAveragePooling.cu

//! The largest element and the mean of windows of images. A thread computes one element of the output.
//!
//! The gradient of a mean gives each pixel its share from all windows that cover it. That of a maximum is
//! a sum at the places that the indices name, which `scatter_add` computes and checks.

use super::elem::{Elem, is_nan};
use super::indexing_kernels::{Update, scatter_kernel};
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::pool::{Averages, Pool2dParams};
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, Result, TensorMeta, torch_check};

/// The order of the numbers that all kernels here get. Each stands for the height, and the one after it
/// for the width.
mod geometry {
    pub const INPUT: usize = 0;
    pub const OUTPUT: usize = 2;
    pub const KERNEL: usize = 4;
    pub const STRIDE: usize = 6;
    pub const PADDING: usize = 8;
    pub const DILATION: usize = 10;
    pub const COUNT: usize = 12;
}
use geometry::*;

/// The first pixel under the window at a position, and how many of its elements lie on the image.
#[cube]
fn covered(position: u32, shape: &Sequence<u32>, #[comptime] dim: usize) -> (u32, u32) {
    let (padding, dilation) = (shape[PADDING + dim], shape[DILATION + dim]);
    let start = position * shape[STRIDE + dim];
    let before = select(padding > start, padding - start, 0u32).div_ceil(dilation);
    let first = start + before * dilation - padding;
    let count = (shape[INPUT + dim] - first).div_ceil(dilation);
    (first, clamp_max(shape[KERNEL + dim] - before, count))
}

#[cube(launch_unchecked)]
fn max_pool<E: Numeric>(
    input: &[E],
    out: &mut [E],
    indices: &mut [i64],
    count: u32,
    shape: Sequence<u32>,
    #[define(E)] _e: ElemType,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let (x, rest) = (index % shape[OUTPUT + 1], index / shape[OUTPUT + 1]);
        let (y, image) = (rest % shape[OUTPUT], rest / shape[OUTPUT]);
        let width = shape[INPUT + 1];
        let start = image * shape[INPUT] * width;
        let (row, rows) = covered(y, &shape, 0usize);
        let (column, columns) = covered(x, &shape, 1usize);
        let mut place = row * width + column;
        let mut largest = input[(start + place) as usize];
        for i in 0..rows {
            for j in 0..columns {
                let candidate =
                    (row + i * shape[DILATION]) * width + column + j * shape[DILATION + 1];
                let value = input[(start + candidate) as usize];
                // NaN stays, and a later one wins.
                let is_larger = value > largest || is_nan::<E>(value);
                largest = select(is_larger, value, largest);
                place = select(is_larger, candidate, place);
            }
        }
        out[index as usize] = largest;
        indices[index as usize] = i64::cast_from(place);
    }
}

/// What is fixed when the kernels for means are compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MeanKind {
    is_adaptive: bool,
    /// Whether the padding counts as elements.
    includes_padding: bool,
    /// Whether another number takes the place of the count.
    has_divisor: bool,
}

/// The first pixel under a window, the one behind the last, and by how many the sum is divided. See
/// `Averages::windows`.
#[cube]
fn window(
    position: u32,
    shape: &Sequence<u32>,
    #[comptime] dim: usize,
    #[comptime] kind: MeanKind,
) -> (u32, u32, u32) {
    let (input, output) = (shape[INPUT + dim], shape[OUTPUT + dim]);
    if kind.is_adaptive {
        let start = position * input / output;
        let end = ((position + 1) * input).div_ceil(output);
        (start, end, end - start)
    } else {
        // Both count from the start of the padding.
        let padding = shape[PADDING + dim];
        let first = position * shape[STRIDE + dim];
        let last = clamp_max(first + shape[KERNEL + dim], input + 2 * padding);
        let start = clamp_min(first, padding) - padding;
        let end = clamp_min(clamp(last, padding, input + padding) - padding, start);
        let mut count = end - start;
        if kind.includes_padding {
            count = last - first;
        }
        (start, end, count)
    }
}

/// The first window that covers a pixel, and the one behind the last.
#[cube]
fn windows_over(
    pixel: u32,
    shape: &Sequence<u32>,
    #[comptime] dim: usize,
    #[comptime] kind: MeanKind,
) -> (u32, u32) {
    let (input, output) = (shape[INPUT + dim], shape[OUTPUT + dim]);
    if kind.is_adaptive {
        (pixel * output / input, ((pixel + 1) * output).div_ceil(input))
    } else {
        let (kernel, stride) = (shape[KERNEL + dim], shape[STRIDE + dim]);
        let place = pixel + shape[PADDING + dim];
        let first = select(place + 1 > kernel, place + 1 - kernel, 0u32).div_ceil(stride);
        (first, clamp_max(place / stride + 1, output))
    }
}

#[cube(launch_unchecked)]
fn mean_pool(
    input: &[f32],
    out: &mut [f32],
    count: u32,
    shape: Sequence<u32>,
    divisor: f32,
    #[comptime] kind: MeanKind,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let (x, rest) = (index % shape[OUTPUT + 1], index / shape[OUTPUT + 1]);
        let (y, image) = (rest % shape[OUTPUT], rest / shape[OUTPUT]);
        let width = shape[INPUT + 1];
        let start = image * shape[INPUT] * width;
        let (top, bottom, height) = window(y, &shape, 0usize, kind);
        let (left, right, length) = window(x, &shape, 1usize, kind);
        let mut sum = 0.0f32;
        for row in top..bottom {
            for column in left..right {
                sum += input[(start + row * width + column) as usize];
            }
        }
        let mut mean = 0.0f32;
        if top < bottom && left < right {
            if kind.has_divisor {
                mean = sum / divisor;
            } else {
                mean = sum / f32::cast_from(height * length);
            }
        }
        out[index as usize] = mean;
    }
}

#[cube(launch_unchecked)]
fn mean_pool_backward(
    grad: &[f32],
    out: &mut [f32],
    count: u32,
    shape: Sequence<u32>,
    divisor: f32,
    #[comptime] kind: MeanKind,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let (column, rest) = (index % shape[INPUT + 1], index / shape[INPUT + 1]);
        let (row, image) = (rest % shape[INPUT], rest / shape[INPUT]);
        let width = shape[OUTPUT + 1];
        let start = image * shape[OUTPUT] * width;
        let (top, bottom) = windows_over(row, &shape, 0usize, kind);
        let (left, right) = windows_over(column, &shape, 1usize, kind);
        let mut sum = 0.0f32;
        for y in top..bottom {
            let (_, _, height) = window(y, &shape, 0usize, kind);
            for x in left..right {
                let value = grad[(start + y * width + x) as usize];
                if kind.has_divisor {
                    sum += value / divisor;
                } else {
                    let (_, _, length) = window(x, &shape, 1usize, kind);
                    sum += value / f32::cast_from(height * length);
                }
            }
        }
        out[index as usize] = sum;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MaxPool(Elem);

impl Kernel for MaxPool {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(max_pool::MaxPool::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            (),
            numbers(COUNT),
            self.0.ty(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MeanPool {
    kind: MeanKind,
    is_backward: bool,
}

impl Kernel for MeanPool {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        let (from, to, shape) = (buffer(), buffer(), numbers(COUNT));
        if self.is_backward {
            Box::new(mean_pool_backward::MeanPoolBackward::new(
                settings,
                device,
                properties,
                from,
                to,
                (),
                shape,
                (),
                self.kind,
            ))
        } else {
            Box::new(mean_pool::MeanPool::new(
                settings,
                device,
                properties,
                from,
                to,
                (),
                shape,
                (),
                self.kind,
            ))
        }
    }
}

/// The height and the width.
fn image(meta: &TensorMeta) -> [i64; 2] {
    let sizes = meta.sizes();
    [sizes[sizes.len() - 2], sizes[sizes.len() - 1]]
}

/// Checks that the numbers of elements fit the 32 bits with which the kernels compute.
fn check(
    metas: &[&TensorMeta],
    input: [i64; 2],
    output: [i64; 2],
    params: &Pool2dParams,
) -> Result<()> {
    let max = i64::from(u32::MAX);
    let fits = |dim: usize| {
        let reach = output[dim] * params.stride[dim] + params.kernel[dim] * params.dilation[dim];
        reach + input[dim] + 2 * params.padding[dim] <= max
            && (input[dim] + 1) * (output[dim] + 1) <= max
    };
    torch_check!(
        metas.iter().all(|meta| meta.numel() <= max) && fits(0) && fits(1),
        "a pooling is too large for the GPU"
    );
    Ok(())
}

fn add_shape<'a>(
    command: Command<'a>,
    input: [i64; 2],
    output: [i64; 2],
    params: &Pool2dParams,
) -> Command<'a> {
    command
        .dims(&input)
        .dims(&output)
        .dims(&params.kernel)
        .dims(&params.stride)
        .dims(&params.padding)
        .dims(&params.dilation)
}

pub(crate) fn max_pool2d_kernel(
    params: &Pool2dParams,
    input: &Tensor,
    out: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    let elem = Elem::computed(input.dtype(), "max_pool2d")?;
    let operands = KernelOperands::new([
        (input, Access::Read),
        (out, Access::Write),
        (indices, Access::Write),
    ]);
    let locked = operands.lock()?;
    let metas = [0, 1, 2].map(|arg| operands.meta(arg));
    let (from, to) = (image(metas[0]), image(metas[1]));
    check(&metas, from, to, params)?;
    let memory = |arg: usize| locked.guard().data_ptr(metas[arg].storage()?);
    let start = |arg: usize| metas[arg].storage_offset() as usize * metas[arg].itemsize();
    let count = metas[1].numel() as u32;
    let kernel = MaxPool(elem);
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(memory(0)?, start(0), u32::MAX)
        .write(memory(1)?, start(1), u32::MAX)
        .write(memory(2)?, start(2), u32::MAX)
        .u32(count);
    queue(input.device())?.push(add_shape(command, from, to, params))
}

pub(crate) fn max_pool2d_backward_kernel(
    grad_output: &Tensor,
    indices: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    ops::zero_::call(grad_input)?;
    // Every image is a line, in which the indices count.
    let lines = |tensor: &Tensor| {
        let [height, width] = image(&tensor.meta());
        ops::view::call(tensor, &[tensor.numel() / (height * width), height * width])
    };
    let source = lines(grad_output)?;
    scatter_kernel(&lines(grad_input)?, 1, &lines(indices)?, Ok(&source), Update::Add)
}

/// Runs a kernel for means. `images` and `means` have the sizes of the input and the output of the pooling,
/// and the command writes one of them.
fn mean(averages: &Averages, images: &Tensor, means: &Tensor, is_backward: bool) -> Result<()> {
    let name = if is_backward { "avg_pool2d_backward" } else { "avg_pool2d" };
    Elem::floating(images.dtype(), name)?;
    let (from, to) = if is_backward { (means, images) } else { (images, means) };
    let operands = KernelOperands::new([(from, Access::Read), (to, Access::Write)]);
    let locked = operands.lock()?;
    let metas = [0, 1].map(|arg| operands.meta(arg));
    let mut sizes = metas.map(image);
    if is_backward {
        sizes.reverse();
    }
    let [input, output] = sizes;
    let ones = Pool2dParams { kernel: [1; 2], stride: [1; 2], padding: [0; 2], dilation: [1; 2] };
    let (params, includes_padding, divisor) = match averages {
        Averages::Fixed { params, count_include_pad, divisor } => {
            (*params, *count_include_pad, *divisor)
        }
        Averages::Adaptive => (ones, false, None),
    };
    check(&metas, input, output, &params)?;
    let kind = MeanKind {
        is_adaptive: *averages == Averages::Adaptive,
        includes_padding,
        has_divisor: divisor.is_some(),
    };
    let memory = |arg: usize| locked.guard().data_ptr(metas[arg].storage()?);
    let start = |arg: usize| metas[arg].storage_offset() as usize * metas[arg].itemsize();
    let count = metas[1].numel() as u32;
    let kernel = MeanPool { kind, is_backward };
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(memory(0)?, start(0), u32::MAX)
        .write(memory(1)?, start(1), u32::MAX)
        .u32(count);
    let command = add_shape(command, input, output, &params).f32(divisor.unwrap_or(1) as f32);
    queue(images.device())?.push(command)
}

/// `avg_pool2d` and `adaptive_avg_pool2d`.
pub(crate) fn avg_pool2d_kernel(averages: &Averages, input: &Tensor, out: &Tensor) -> Result<()> {
    mean(averages, input, out, false)
}

pub(crate) fn avg_pool2d_backward_kernel(
    averages: &Averages,
    grad_output: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    mean(averages, grad_input, grad_output, true)
}
