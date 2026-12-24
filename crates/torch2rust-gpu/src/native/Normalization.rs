// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Normalization.mm (missing: layer_norm)
//   replaced aten/src/ATen/native/mps/operations/SoftMax.mm
//   partial aten/src/ATen/native/cuda/SoftMax.cu (missing: _masked_softmax)
//   replaced aten/src/ATen/native/cuda/PersistentSoftmax.cuh

//! Kernels that bring the elements of a line into relation with each other. Every kind has its
//! section, and later tasks fill those that are empty.

use super::dims::{Dims, offset_of};
use super::elem::{Elem, is_nan};
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::normalization::{BatchNorm, BatchNormBackward};
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, Result, torch_check};

// === Softmax ===
//
// A short line belongs to one thread. For a long one, a group of threads works together, because
// neighbouring threads then read neighbouring elements.

/// From this length on, a group of threads shares a line.
const MIN_SHARED_LINE: i64 = 32;

/// So many threads share it.
const SHARED_UNITS: u32 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SoftmaxKind {
    Softmax,
    LogSoftmax,
    /// `(grad - Σ grad·y)·y`
    Backward,
    /// `grad - exp(y)·Σ grad`
    LogBackward,
}

impl SoftmaxKind {
    fn is_backward(self) -> bool {
        matches!(self, SoftmaxKind::Backward | SoftmaxKind::LogBackward)
    }
}

/// What an element adds to the sum of its line. The input is `x`, or the gradient `x` and the output
/// `y`. `max` is the largest element, which keeps the exponential function finite.
#[cube]
fn summand(x: f32, y: f32, max: f32, #[comptime] kind: SoftmaxKind) -> f32 {
    if comptime![kind == SoftmaxKind::Backward] {
        x * y
    } else if comptime![kind == SoftmaxKind::LogBackward] {
        x
    } else {
        (x - max).exp()
    }
}

/// `scale` is the inverse of the sum for `softmax` and its logarithm for `log_softmax`.
#[cube]
fn softmax_result(x: f32, y: f32, max: f32, scale: f32, #[comptime] kind: SoftmaxKind) -> f32 {
    if comptime![kind == SoftmaxKind::Backward] {
        (x - scale) * y
    } else if comptime![kind == SoftmaxKind::LogBackward] {
        x - y.exp() * scale
    } else if comptime![kind == SoftmaxKind::LogSoftmax] {
        x - max - scale
    } else {
        (x - max).exp() * scale
    }
}

#[cube]
fn scale_of(sum: f32, #[comptime] kind: SoftmaxKind) -> f32 {
    if comptime![kind == SoftmaxKind::Softmax] {
        sum.recip()
    } else if comptime![kind == SoftmaxKind::LogSoftmax] {
        sum.ln()
    } else {
        sum
    }
}

/// `max`, with NaN if there is one, so that the whole line becomes NaN.
#[cube]
fn larger(a: f32, b: f32) -> f32 {
    select(a > b || is_nan::<f32>(a), a, b)
}

/// One thread for each line.
#[cube(launch_unchecked)]
fn softmax_line(
    x: &[f32],
    y: &[f32],
    out: &mut [f32],
    lines: u32,
    length: u32,
    x_stride: u32,
    y_stride: u32,
    out_stride: u32,
    sizes: Sequence<u32>,
    x_strides: Sequence<u32>,
    y_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    #[comptime] kind: SoftmaxKind,
) {
    let line = ABSOLUTE_POS_X;
    if line < lines {
        let x_start = offset_of(line, &sizes, &x_strides);
        let y_start = offset_of(line, &sizes, &y_strides);
        let out_start = offset_of(line, &sizes, &out_strides);
        let mut max = f32::NEG_INFINITY.runtime();
        if comptime![!kind.is_backward()] {
            for i in 0..length {
                max = larger(max, x[(x_start + i * x_stride) as usize]);
            }
        }
        let mut sum = 0.0f32;
        for i in 0..length {
            let (a, b) =
                (x[(x_start + i * x_stride) as usize], y[(y_start + i * y_stride) as usize]);
            sum += summand(a, b, max, kind);
        }
        let scale = scale_of(sum, kind);
        for i in 0..length {
            let (a, b) =
                (x[(x_start + i * x_stride) as usize], y[(y_start + i * y_stride) as usize]);
            out[(out_start + i * out_stride) as usize] = softmax_result(a, b, max, scale, kind);
        }
    }
}

/// One group for each line.
#[cube(launch_unchecked)]
fn softmax_group(
    x: &[f32],
    y: &[f32],
    out: &mut [f32],
    length: u32,
    x_stride: u32,
    y_stride: u32,
    out_stride: u32,
    sizes: Sequence<u32>,
    x_strides: Sequence<u32>,
    y_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    #[comptime] kind: SoftmaxKind,
    #[comptime] planes: u32,
) {
    let mut shared = Shared::<[f32]>::new_slice(planes as usize);
    let line = CUBE_POS_X;
    let x_start = offset_of(line, &sizes, &x_strides);
    let y_start = offset_of(line, &sizes, &y_strides);
    let out_start = offset_of(line, &sizes, &out_strides);
    let mut max = f32::NEG_INFINITY.runtime();
    if comptime![!kind.is_backward()] {
        let mut i = UNIT_POS;
        while i < length {
            max = larger(max, x[(x_start + i * x_stride) as usize]);
            i += SHARED_UNITS;
        }
        // The functions for a plane do not promise anything about NaN, so it goes separately.
        let has_nan = plane_max(select(is_nan::<f32>(max), 1u32, 0u32));
        max = plane_max(select(is_nan::<f32>(max), f32::NEG_INFINITY, max));
        max = select(has_nan != 0u32, f32::NAN, max);
        shared[PLANE_POS as usize] = max;
        sync_cube();
        for plane in 0..planes {
            max = larger(max, shared[plane as usize]);
        }
        sync_cube();
    }
    let mut sum = 0.0f32;
    let mut i = UNIT_POS;
    while i < length {
        let (a, b) = (x[(x_start + i * x_stride) as usize], y[(y_start + i * y_stride) as usize]);
        sum += summand(a, b, max, kind);
        i += SHARED_UNITS;
    }
    shared[PLANE_POS as usize] = plane_sum(sum);
    sync_cube();
    let mut sum = 0.0f32;
    for plane in 0..planes {
        sum += shared[plane as usize];
    }
    let scale = scale_of(sum, kind);
    let mut i = UNIT_POS;
    while i < length {
        let (a, b) = (x[(x_start + i * x_stride) as usize], y[(y_start + i * y_stride) as usize]);
        out[(out_start + i * out_stride) as usize] = softmax_result(a, b, max, scale, kind);
        i += SHARED_UNITS;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Softmax {
    kind: SoftmaxKind,
    is_shared: bool,
    rank: u8,
}

impl Kernel for Softmax {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let rank = usize::from(self.rank);
        if self.is_shared {
            // The smallest planes need the most places.
            let planes = SHARED_UNITS.div_ceil(target.min_plane_size());
            Box::new(softmax_group::SoftmaxGroup::new(
                target.settings([SHARED_UNITS, 1, 1]),
                device,
                properties,
                buffer(),
                buffer(),
                buffer(),
                (),
                (),
                (),
                (),
                numbers(rank),
                numbers(rank),
                numbers(rank),
                numbers(rank),
                self.kind,
                planes,
            ))
        } else {
            Box::new(softmax_line::SoftmaxLine::new(
                target.settings([UNITS, 1, 1]),
                device,
                properties,
                buffer(),
                buffer(),
                buffer(),
                (),
                (),
                (),
                (),
                (),
                numbers(rank),
                numbers(rank),
                numbers(rank),
                numbers(rank),
                self.kind,
            ))
        }
    }
}

/// Runs a kernel on the lines along a dimension. `y` is the input again if there is only one.
fn softmax_along(x: &Tensor, y: &Tensor, dim: i64, out: &Tensor, kind: SoftmaxKind) -> Result<()> {
    Elem::floating(x.dtype(), "softmax")?;
    let operands =
        KernelOperands::new([(x, Access::Read), (y, Access::Read), (out, Access::Write)]);
    let locked = operands.lock()?;
    let metas = [0, 1, 2].map(|arg| operands.meta(arg));
    let (sizes, dim) = (metas[0].sizes(), dim as usize);
    let others: Vec<usize> = (0..sizes.len()).rev().filter(|other| *other != dim).collect();
    let lines = Dims::select(&metas, sizes, &others).simplify();
    torch_check!(lines.fits_32_bits(), "a tensor is too large for softmax on the GPU");
    let (count, length) = (lines.numel(), sizes[dim]);
    let is_shared = length >= MIN_SHARED_LINE;
    let kernel = Softmax { kind, is_shared, rank: lines.rank() as u8 };
    let groups = if is_shared { count as u32 } else { (count as u32).div_ceil(UNITS) };
    let memory = |arg: usize| locked.guard().data_ptr(metas[arg].storage()?);
    let mut command = Command::new(&kernel, [groups, 1, 1])
        .read(memory(0)?, lines.walks[0].start, u32::MAX)
        .read(memory(1)?, lines.walks[1].start, u32::MAX)
        .write(memory(2)?, lines.walks[2].start, u32::MAX);
    if !is_shared {
        command = command.u32(count as u32);
    }
    command =
        command.dims(&[length]).dims(&metas.map(|meta| meta.strides()[dim])).dims(&lines.sizes);
    let command = lines.walks.iter().fold(command, |command, walk| command.dims(&walk.strides));
    queue(x.device())?.push(command)
}

pub(crate) fn softmax_kernel(x: &Tensor, dim: i64, out: &Tensor) -> Result<()> {
    softmax_along(x, x, dim, out, SoftmaxKind::Softmax)
}

pub(crate) fn log_softmax_kernel(x: &Tensor, dim: i64, out: &Tensor) -> Result<()> {
    softmax_along(x, x, dim, out, SoftmaxKind::LogSoftmax)
}

pub(crate) fn softmax_backward_kernel(
    grad: &Tensor,
    output: &Tensor,
    dim: i64,
    out: &Tensor,
) -> Result<()> {
    softmax_along(grad, output, dim, out, SoftmaxKind::Backward)
}

pub(crate) fn log_softmax_backward_kernel(
    grad: &Tensor,
    output: &Tensor,
    dim: i64,
    out: &Tensor,
) -> Result<()> {
    softmax_along(grad, output, dim, out, SoftmaxKind::LogBackward)
}

// === Batch norm ===
//
// Both passes first need sums over each channel. A group of threads computes them for a part of a channel, a
// thread for each channel puts the parts together, and then a thread for each element computes the output.

/// The elements of a channel for each group.
const PART: i64 = 32 * SHARED_UNITS as i64;

/// The elements of a channel that belong to a part: the first one, and the one behind the last.
#[cube]
fn part_of_channel(part: u32, count: u32) -> (u32, u32) {
    let size = PART as u32;
    (part * size, clamp_max((part + 1) * size, count))
}

/// The place of an element of a channel in a tensor with the sizes `[batch, channels, length]`.
#[cube]
fn place_in_images(index: u32, channel: u32, channels: u32, length: u32) -> u32 {
    let image = index / length;
    (image * channels + channel) * length + (index - image * length)
}

/// The mean of a part of a channel, and the sum of the squared distances from it.
#[cube(launch_unchecked)]
fn batch_statistics(
    input: &[f32],
    out: &mut [f32],
    channels: u32,
    length: u32,
    count: u32,
    parts: u32,
    #[comptime] planes: u32,
) {
    let (channel, part) = (CUBE_POS_X / parts, CUBE_POS_X % parts);
    let (first, end) = part_of_channel(part, count);
    // Every thread keeps the mean of what it has seen (Welford). Large means then cost no digits.
    let mut seen = 0.0f32;
    let mut mean = 0.0f32;
    let mut squares = 0.0f32;
    // After an infinity, the mean is NaN, but this is still infinite.
    let mut sum = 0.0f32;
    let mut index = first + UNIT_POS;
    while index < end {
        let x = input[place_in_images(index, channel, channels, length) as usize];
        let distance = x - mean;
        seen += 1.0f32;
        mean += distance / seen;
        squares += distance * (x - mean);
        sum += x;
        index += SHARED_UNITS;
    }
    let plane_seen = plane_sum(seen);
    let plane_mean = plane_sum(seen * mean) / max(plane_seen, 1.0f32);
    let distance = mean - plane_mean;
    let mut shared = Shared::<[f32]>::new_slice(comptime!((4 * planes) as usize));
    let place = 4 * PLANE_POS;
    shared[place as usize] = plane_seen;
    shared[(place + 1) as usize] = plane_mean;
    shared[(place + 2) as usize] = plane_sum(squares + seen * distance * distance);
    shared[(place + 3) as usize] = plane_sum(sum);
    sync_cube();
    if UNIT_POS == 0 {
        let count = f32::cast_from(end - first);
        let mut mean = 0.0f32;
        let mut sum = 0.0f32;
        for plane in 0..SHARED_UNITS / PLANE_DIM {
            mean += shared[(4 * plane) as usize] * shared[(4 * plane + 1) as usize];
            sum += shared[(4 * plane + 3) as usize];
        }
        mean /= count;
        let mut squares = 0.0f32;
        for plane in 0..SHARED_UNITS / PLANE_DIM {
            let distance = shared[(4 * plane + 1) as usize] - mean;
            squares += shared[(4 * plane + 2) as usize]
                + shared[(4 * plane) as usize] * distance * distance;
        }
        out[(2 * CUBE_POS_X) as usize] = select(is_nan::<f32>(mean), sum / count, mean);
        out[(2 * CUBE_POS_X + 1) as usize] = squares;
    }
}

/// What a batch norm has besides its input, when a kernel is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BatchNormKind {
    training: bool,
    has_weight: bool,
    has_bias: bool,
    has_running_mean: bool,
    has_running_var: bool,
}

/// Puts the parts of [`batch_statistics`] together, and updates the running statistics.
#[cube(launch_unchecked)]
fn finish_statistics(
    from: &[f32],
    mean_out: &mut [f32],
    invstd_out: &mut [f32],
    running_mean: &mut [f32],
    running_var: &mut [f32],
    channels: u32,
    count: u32,
    parts: u32,
    strides: Sequence<u32>,
    eps: f32,
    momentum: f32,
    rest: f32,
    #[comptime] kind: BatchNormKind,
) {
    let channel = ABSOLUTE_POS_X;
    if channel < channels {
        let start = 2 * channel * parts;
        let total = f32::cast_from(count);
        let mut mean = 0.0f32;
        for part in 0..parts {
            let (first, end) = part_of_channel(part, count);
            mean += from[(start + 2 * part) as usize] * (f32::cast_from(end - first) / total);
        }
        let mut squares = 0.0f32;
        for part in 0..parts {
            let (first, end) = part_of_channel(part, count);
            let distance = from[(start + 2 * part) as usize] - mean;
            squares += from[(start + 2 * part + 1) as usize]
                + f32::cast_from(end - first) * distance * distance;
        }
        let var = squares / total + eps;
        mean_out[(channel * strides[0]) as usize] = mean;
        invstd_out[(channel * strides[1]) as usize] =
            select(var == 0.0f32, 0.0f32, var.sqrt().recip());
        if kind.has_running_mean {
            let place = (channel * strides[2]) as usize;
            running_mean[place] = momentum * mean + rest * running_mean[place];
        }
        if kind.has_running_var {
            let place = (channel * strides[3]) as usize;
            // Without a degree of freedom, this is NaN.
            let new = squares / f32::cast_from(count - 1);
            running_var[place] = momentum * new + rest * running_var[place];
        }
    }
}

/// `1 / sqrt(var + eps)` for a channel, which `spread` has in training. In evaluation it has the variance.
#[cube]
fn invstd_of(spread: f32, eps: f32, #[comptime] training: bool) -> f32 {
    if training { spread } else { (spread + eps).sqrt().recip() }
}

/// `out = (x - mean) * invstd * weight + bias`
#[cube(launch_unchecked)]
fn normalize(
    input: &[f32],
    mean: &[f32],
    spread: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    count: u32,
    channels: u32,
    length: u32,
    strides: Sequence<u32>,
    eps: f32,
    #[comptime] kind: BatchNormKind,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let channel = index / length % channels;
        let spread = spread[(channel * strides[1]) as usize];
        let mut factor = invstd_of(spread, eps, kind.training);
        if kind.has_weight {
            factor *= weight[(channel * strides[2]) as usize];
        }
        let mut result = (input[index as usize] - mean[(channel * strides[0]) as usize]) * factor;
        if kind.has_bias {
            result += bias[(channel * strides[3]) as usize];
        }
        out[index as usize] = result;
    }
}

/// The sum of the gradient over a part of a channel, and that of its product with `x - mean`.
#[cube(launch_unchecked)]
fn gradient_sums(
    grad: &[f32],
    input: &[f32],
    mean: &[f32],
    out: &mut [f32],
    channels: u32,
    length: u32,
    count: u32,
    parts: u32,
    mean_stride: u32,
    #[comptime] planes: u32,
) {
    let (channel, part) = (CUBE_POS_X / parts, CUBE_POS_X % parts);
    let (first, end) = part_of_channel(part, count);
    let mean = mean[(channel * mean_stride) as usize];
    let mut sum = 0.0f32;
    let mut product = 0.0f32;
    let mut index = first + UNIT_POS;
    while index < end {
        let place = place_in_images(index, channel, channels, length) as usize;
        let value = grad[place];
        sum += value;
        product += value * (input[place] - mean);
        index += SHARED_UNITS;
    }
    let mut shared = Shared::<[f32]>::new_slice(comptime!((2 * planes) as usize));
    shared[(2 * PLANE_POS) as usize] = plane_sum(sum);
    shared[(2 * PLANE_POS + 1) as usize] = plane_sum(product);
    sync_cube();
    if UNIT_POS == 0 {
        let mut sum = 0.0f32;
        let mut product = 0.0f32;
        for plane in 0..SHARED_UNITS / PLANE_DIM {
            sum += shared[(2 * plane) as usize];
            product += shared[(2 * plane + 1) as usize];
        }
        out[(2 * CUBE_POS_X) as usize] = sum;
        out[(2 * CUBE_POS_X + 1) as usize] = product;
    }
}

/// Which gradients of the channels somebody wants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GradientKind {
    training: bool,
    has_grad_weight: bool,
    has_grad_bias: bool,
}

/// Puts the parts of [`gradient_sums`] together. `out` gets the mean of the gradient and the slope that
/// [`batch_norm_backward`] needs, for each channel.
#[cube(launch_unchecked)]
fn finish_gradient(
    from: &[f32],
    spread: &[f32],
    out: &mut [f32],
    grad_weight: &mut [f32],
    grad_bias: &mut [f32],
    channels: u32,
    count: u32,
    parts: u32,
    strides: Sequence<u32>,
    eps: f32,
    #[comptime] kind: GradientKind,
) {
    let channel = ABSOLUTE_POS_X;
    if channel < channels {
        let mut sum = 0.0f32;
        let mut product = 0.0f32;
        for part in 0..parts {
            let place = 2 * (channel * parts + part);
            sum += from[place as usize];
            product += from[(place + 1) as usize];
        }
        let invstd = invstd_of(spread[(channel * strides[0]) as usize], eps, kind.training);
        let total = f32::cast_from(count);
        out[(2 * channel) as usize] = sum / total;
        out[(2 * channel + 1) as usize] = product * invstd * invstd / total;
        if kind.has_grad_weight {
            grad_weight[(channel * strides[1]) as usize] = product * invstd;
        }
        if kind.has_grad_bias {
            grad_bias[(channel * strides[2]) as usize] = sum;
        }
    }
}

/// `(grad - grad_mean - (x - mean) * slope) * invstd * weight`, or without the means in evaluation.
#[cube(launch_unchecked)]
fn batch_norm_backward(
    grad: &[f32],
    input: &[f32],
    mean: &[f32],
    spread: &[f32],
    weight: &[f32],
    sums: &[f32],
    out: &mut [f32],
    count: u32,
    channels: u32,
    length: u32,
    strides: Sequence<u32>,
    eps: f32,
    #[comptime] training: bool,
    #[comptime] has_weight: bool,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let channel = index / length % channels;
        let mut factor = invstd_of(spread[(channel * strides[1]) as usize], eps, training);
        if has_weight {
            factor *= weight[(channel * strides[2]) as usize];
        }
        let mut value = grad[index as usize];
        if training {
            let distance = input[index as usize] - mean[(channel * strides[0]) as usize];
            let slope = sums[(2 * channel + 1) as usize];
            value = value - sums[(2 * channel) as usize] - distance * slope;
        }
        out[index as usize] = value * factor;
    }
}

/// The kernels of batch norm.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum BatchNormKernel {
    Statistics,
    FinishStatistics(BatchNormKind),
    Normalize(BatchNormKind),
    GradientSums,
    FinishGradient(GradientKind),
    Backward { training: bool, has_weight: bool },
}

impl Kernel for BatchNormKernel {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        // The smallest planes need the most places.
        let planes = SHARED_UNITS.div_ceil(target.min_plane_size());
        let shared = target.settings([SHARED_UNITS, 1, 1]);
        let single = target.settings([UNITS, 1, 1]);
        let b = buffer;
        match *self {
            BatchNormKernel::Statistics => Box::new(batch_statistics::BatchStatistics::new(
                shared,
                device,
                properties,
                b(),
                b(),
                (),
                (),
                (),
                (),
                planes,
            )),
            BatchNormKernel::FinishStatistics(kind) => {
                Box::new(finish_statistics::FinishStatistics::new(
                    single,
                    device,
                    properties,
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    (),
                    (),
                    numbers(4),
                    (),
                    (),
                    (),
                    kind,
                ))
            }
            BatchNormKernel::Normalize(kind) => Box::new(normalize::Normalize::new(
                single,
                device,
                properties,
                b(),
                b(),
                b(),
                b(),
                b(),
                b(),
                (),
                (),
                (),
                numbers(4),
                (),
                kind,
            )),
            BatchNormKernel::GradientSums => Box::new(gradient_sums::GradientSums::new(
                shared,
                device,
                properties,
                b(),
                b(),
                b(),
                b(),
                (),
                (),
                (),
                (),
                (),
                planes,
            )),
            BatchNormKernel::FinishGradient(kind) => {
                Box::new(finish_gradient::FinishGradient::new(
                    single,
                    device,
                    properties,
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    (),
                    (),
                    numbers(3),
                    (),
                    kind,
                ))
            }
            BatchNormKernel::Backward { training, has_weight } => {
                Box::new(batch_norm_backward::BatchNormBackward::new(
                    single,
                    device,
                    properties,
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    (),
                    (),
                    numbers(3),
                    (),
                    training,
                    has_weight,
                ))
            }
        }
    }
}

/// The numbers that the kernels of batch norm share.
#[derive(Debug, Clone, Copy)]
struct BatchShape {
    channels: i64,
    length: i64,
    /// The elements of a channel in all images.
    count: i64,
    parts: i64,
}

impl BatchShape {
    fn new(input: &Tensor) -> Result<BatchShape> {
        let sizes = input.sizes();
        torch_check!(input.numel() <= u32::MAX.into(), "a batch norm is too large for the GPU");
        let count = sizes[0] * sizes[2];
        let parts = (count as u64).div_ceil(PART as u64) as i64;
        Ok(BatchShape { channels: sizes[1], length: sizes[2], count, parts })
    }

    fn elements(&self) -> i64 {
        self.channels * self.count
    }

    /// Room for two numbers for each part of each channel, or for each channel.
    fn pairs(&self, like: &Tensor, parts: i64) -> Result<Tensor> {
        let sizes = [2 * self.channels * parts];
        ops::empty::call(&sizes, Some(like.dtype()), None, Some(like.device()), None, None)
    }
}

/// The groups for a thread for each of some elements.
fn groups_for(count: i64) -> [u32; 3] {
    [(count as u32).div_ceil(UNITS), 1, 1]
}

pub(crate) fn batch_norm_kernel(args: &BatchNorm) -> Result<()> {
    Elem::floating(args.input.dtype(), "batch_norm")?;
    let shape = BatchShape::new(args.input)?;
    let parts = args.training.as_ref().map(|_| shape.pairs(args.input, shape.parts)).transpose()?;
    let given = args.per_channel;
    let kind = BatchNormKind {
        training: args.training.is_some(),
        has_weight: given.weight.is_some(),
        has_bias: given.bias.is_some(),
        has_running_mean: given.running_mean.is_some(),
        has_running_var: given.running_var.is_some(),
    };
    // The kernels do not look at buffers that they do not need, so any other tensor can stand there.
    let any = args.input;
    let running = if kind.training { Access::Write } else { Access::Read };
    let (mean, spread) = match &args.training {
        Some(statistics) => (statistics.mean, statistics.invstd),
        None => (given.running_mean.unwrap_or(any), given.running_var.unwrap_or(any)),
    };
    let operands = KernelOperands::new([
        (args.input, Access::Read),
        (args.output, Access::Write),
        (given.weight.unwrap_or(any), Access::Read),
        (given.bias.unwrap_or(any), Access::Read),
        (mean, running),
        (spread, running),
        (given.running_mean.unwrap_or(mean), running),
        (given.running_var.unwrap_or(spread), running),
        (parts.as_ref().unwrap_or(any), if kind.training { Access::Write } else { Access::Read }),
    ]);
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let start =
        |arg: usize| operands.meta(arg).storage_offset() as usize * operands.meta(arg).itemsize();
    let stride = |arg: usize| operands.meta(arg).strides()[0];
    let mut queue = queue(args.input.device())?;
    if let Some(statistics) = &args.training {
        let groups = [(shape.channels * shape.parts) as u32, 1, 1];
        let command = Command::new(&BatchNormKernel::Statistics, groups)
            .read(memory(0)?, start(0), u32::MAX)
            .write(memory(8)?, start(8), u32::MAX)
            .dims(&[shape.channels, shape.length, shape.count, shape.parts]);
        queue.push(command)?;
        let kernel = BatchNormKernel::FinishStatistics(kind);
        let command = Command::new(&kernel, groups_for(shape.channels))
            .read(memory(8)?, start(8), u32::MAX)
            .write(memory(4)?, start(4), u32::MAX)
            .write(memory(5)?, start(5), u32::MAX)
            .write(memory(6)?, start(6), u32::MAX)
            .write(memory(7)?, start(7), u32::MAX)
            .dims(&[shape.channels, shape.count, shape.parts])
            .dims(&[4, 5, 6, 7].map(stride))
            .f32(args.eps as f32)
            .f32(statistics.momentum as f32)
            .f32((1.0 - statistics.momentum) as f32);
        queue.push(command)?;
    }
    let kernel = BatchNormKernel::Normalize(kind);
    let command = Command::new(&kernel, groups_for(shape.elements()))
        .read(memory(0)?, start(0), u32::MAX)
        .read(memory(4)?, start(4), u32::MAX)
        .read(memory(5)?, start(5), u32::MAX)
        .read(memory(2)?, start(2), u32::MAX)
        .read(memory(3)?, start(3), u32::MAX)
        .write(memory(1)?, start(1), u32::MAX)
        .dims(&[shape.elements(), shape.channels, shape.length])
        .dims(&[4, 5, 2, 3].map(stride))
        .f32(args.eps as f32);
    queue.push(command)
}

pub(crate) fn batch_norm_backward_kernel(args: &BatchNormBackward) -> Result<()> {
    Elem::floating(args.input.dtype(), "batch_norm_backward")?;
    let shape = BatchShape::new(args.input)?;
    let kind = GradientKind {
        training: args.training,
        has_grad_weight: args.grad_weight.is_some(),
        has_grad_bias: args.grad_bias.is_some(),
    };
    // In evaluation, the gradient of the input alone needs no sums.
    let has_sums = kind.training || kind.has_grad_weight || kind.has_grad_bias;
    let sums = has_sums.then(|| shape.pairs(args.input, shape.parts)).transpose()?;
    let slopes = has_sums.then(|| shape.pairs(args.input, 1)).transpose()?;
    let any = args.input;
    let [mean, spread] = args.statistics;
    let writes = |tensor: Option<&'_ Tensor>| {
        if tensor.is_some() { Access::Write } else { Access::Read }
    };
    let operands = KernelOperands::new([
        (args.grad_output, Access::Read),
        (args.input, Access::Read),
        (mean, Access::Read),
        (spread, Access::Read),
        (args.weight.unwrap_or(any), Access::Read),
        (sums.as_ref().unwrap_or(any), writes(sums.as_ref())),
        (slopes.as_ref().unwrap_or(any), writes(slopes.as_ref())),
        (args.grad_input.unwrap_or(any), writes(args.grad_input)),
        (args.grad_weight.unwrap_or(any), writes(args.grad_weight)),
        (args.grad_bias.unwrap_or(any), writes(args.grad_bias)),
    ]);
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let start =
        |arg: usize| operands.meta(arg).storage_offset() as usize * operands.meta(arg).itemsize();
    let stride = |arg: usize| operands.meta(arg).strides()[0];
    let mut queue = queue(args.input.device())?;
    if has_sums {
        let groups = [(shape.channels * shape.parts) as u32, 1, 1];
        let command = Command::new(&BatchNormKernel::GradientSums, groups)
            .read(memory(0)?, start(0), u32::MAX)
            .read(memory(1)?, start(1), u32::MAX)
            .read(memory(2)?, start(2), u32::MAX)
            .write(memory(5)?, start(5), u32::MAX)
            .dims(&[shape.channels, shape.length, shape.count, shape.parts, stride(2)]);
        queue.push(command)?;
        let kernel = BatchNormKernel::FinishGradient(kind);
        // The kernel does not write to buffers that nobody wants.
        let mut command = Command::new(&kernel, groups_for(shape.channels))
            .read(memory(5)?, start(5), u32::MAX)
            .read(memory(3)?, start(3), u32::MAX)
            .write(memory(6)?, start(6), u32::MAX);
        for (arg, output) in [(8, args.grad_weight), (9, args.grad_bias)] {
            command = if output.is_some() {
                command.write(memory(arg)?, start(arg), u32::MAX)
            } else {
                command.read(memory(arg)?, start(arg), u32::MAX)
            };
        }
        let command = command
            .dims(&[shape.channels, shape.count, shape.parts])
            .dims(&[3, 8, 9].map(stride))
            .f32(args.eps as f32);
        queue.push(command)?;
    }
    if args.grad_input.is_none() {
        return Ok(());
    }
    let kernel =
        BatchNormKernel::Backward { training: args.training, has_weight: args.weight.is_some() };
    let command = Command::new(&kernel, groups_for(shape.elements()))
        .read(memory(0)?, start(0), u32::MAX)
        .read(memory(1)?, start(1), u32::MAX)
        .read(memory(2)?, start(2), u32::MAX)
        .read(memory(3)?, start(3), u32::MAX)
        .read(memory(4)?, start(4), u32::MAX)
        .read(memory(6)?, start(6), u32::MAX)
        .write(memory(7)?, start(7), u32::MAX)
        .dims(&[shape.elements(), shape.channels, shape.length])
        .dims(&[2, 3, 4].map(stride))
        .f32(args.eps as f32);
    queue.push(command)
}

// === Layer norm ===

// === Group norm ===
