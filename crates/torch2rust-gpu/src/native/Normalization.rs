// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Normalization.mm (missing: batch_norm)
//   replaced aten/src/ATen/native/mps/kernels/LayerNorm.metal
//   replaced aten/src/ATen/native/cuda/layer_norm_kernel.cu
//   replaced aten/src/ATen/native/cuda/group_norm_kernel.cu
//   replaced aten/src/ATen/native/mps/operations/SoftMax.mm
//   partial aten/src/ATen/native/cuda/SoftMax.cu (missing: _masked_softmax)
//   replaced aten/src/ATen/native/cuda/PersistentSoftmax.cuh

//! Kernels that bring the elements of a line into relation with each other. Every kind has its
//! section, and later tasks fill those that are empty.

use super::dims::{Dims, offset_of};
use super::elem::{Elem, is_nan};
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::joining::{Half, PairRule};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::group_norm::{Groups, NormBackwardInputs, NormGrads, NormInputs};
use torch2rust_aten::{KernelOperands, Tensor};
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
pub(super) enum SoftmaxKind {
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

/// Computes `log_softmax` of a row without gaps from `start` on, and returns the result for one class.
#[cube]
pub(super) fn log_softmax_row(
    x: &[f32],
    out: &mut [f32],
    start: u32,
    length: u32,
    class: u32,
) -> f32 {
    let kind = comptime!(SoftmaxKind::LogSoftmax);
    let mut max = f32::NEG_INFINITY.runtime();
    for i in 0..length {
        max = larger(max, x[(start + i) as usize]);
    }
    let mut sum = 0.0f32;
    for i in 0..length {
        let x = x[(start + i) as usize];
        sum += summand(x, x, max, kind);
    }
    let scale = scale_of(sum, kind);
    let mut picked = 0.0f32;
    for i in 0..length {
        let x = x[(start + i) as usize];
        let result = softmax_result(x, x, max, scale, kind);
        out[(start + i) as usize] = result;
        if i == class {
            picked = result;
        }
    }
    picked
}

/// The number of rows and their length, if a command does this kind of softmax along rows that follow
/// each other without gaps in all operands.
pub(super) fn softmax_rows(command: Half, kind: SoftmaxKind) -> Option<(u32, u32)> {
    let softmax = command.kernel.as_any().downcast_ref::<Softmax>()?;
    let is_shared_forward = softmax.is_shared && !kind.is_backward();
    if softmax.kind != kind || softmax.rank != 1 || is_shared_forward {
        return None;
    }
    // A kernel with a thread for each line has their number first.
    let words = if softmax.is_shared { command.words } else { &command.words[1..] };
    let &[length, x, y, out, rows, x_row, y_row, out_row] = words else { return None };
    let is_dense = [x, y, out] == [1; 3] && (rows == 1 || [x_row, y_row, out_row] == [length; 3]);
    is_dense.then_some((rows, length))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Softmax {
    kind: SoftmaxKind,
    is_shared: bool,
    rank: u8,
}

impl Kernel for Softmax {
    fn pair_rule(&self) -> Option<PairRule> {
        let is_log = self.kind == SoftmaxKind::LogBackward;
        let join = super::loss_kernels::join_cross_entropy_backward;
        is_log.then_some(PairRule { input: 0, writes_between: false, join })
    }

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

// === Layer norm and group norm ===
//
// Both normalize rows of neighbouring elements ([`Groups`]). A group of threads works on one row, or, for
// the gradients of the weight and the bias, on one channel or some neighbouring ones.

/// The threads that share a row. More only pay off for long rows.
const ROW_UNITS: [u32; 2] = [32, 256];

/// From this length on, a row gets the larger number of threads.
const MIN_LONG_ROW: i64 = 512;

/// The sums of two numbers over all threads of a group.
#[cube]
fn sum_over_group(a: f32, b: f32, shared: &mut [f32], #[comptime] planes: u32) -> (f32, f32) {
    let mut a = plane_sum(a);
    let mut b = plane_sum(b);
    if comptime![planes > 1] {
        shared[PLANE_POS as usize] = a;
        shared[(planes + PLANE_POS) as usize] = b;
        sync_cube();
        a = 0.0f32;
        b = 0.0f32;
        #[unroll]
        for plane in 0..planes {
            a += shared[plane as usize];
            b += shared[(planes + plane) as usize];
        }
        sync_cube();
    }
    (a, b)
}

/// What is fixed when a kernel for rows is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RowKind {
    /// The threads of a group, and the planes that they form at most.
    units: u32,
    planes: u32,
    has_weight: bool,
    has_bias: bool,
}

/// The number of the channel of an element of a row.
#[cube]
fn channel_of(row: u32, element: u32, group: u32, channels: u32, hxw: u32) -> u32 {
    (row % group) * channels + element / hxw
}

/// Normalizes the row with the number of the group.
#[cube(launch_unchecked)]
fn normalize_row(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    y: &mut [f32],
    mean: &mut [f32],
    rstd: &mut [f32],
    length: u32,
    group: u32,
    channels: u32,
    hxw: u32,
    eps: f32,
    #[comptime] kind: RowKind,
) {
    let mut shared = Shared::<[f32]>::new_slice(comptime![(2 * kind.planes) as usize]);
    let row = CUBE_POS_X;
    let start = row * length;
    let count = f32::cast_from(length);

    let mut sum = 0.0f32;
    let mut i = UNIT_POS;
    while i < length {
        sum += x[(start + i) as usize];
        i += kind.units;
    }
    let (sum, _) = sum_over_group(sum, 0.0f32, &mut shared, kind.planes);
    let near = sum / count;
    // The distances from a number near the mean are small, so their sums are exact enough to correct it.
    let mut sum = 0.0f32;
    let mut squares = 0.0f32;
    let mut i = UNIT_POS;
    while i < length {
        let distance = x[(start + i) as usize] - near;
        sum += distance;
        squares += distance * distance;
        i += kind.units;
    }
    let (sum, squares) = sum_over_group(sum, squares, &mut shared, kind.planes);
    let rest = sum / count;
    let variance = max(squares / count - rest * rest, 0.0f32);
    let scale = (variance + eps).sqrt().recip();

    let mut i = UNIT_POS;
    while i < length {
        let mut value = (x[(start + i) as usize] - near - rest) * scale;
        let channel = channel_of(row, i, group, channels, hxw);
        if comptime![kind.has_weight] {
            value *= weight[channel as usize];
        }
        if comptime![kind.has_bias] {
            value += bias[channel as usize];
        }
        y[(start + i) as usize] = value;
        i += kind.units;
    }
    if UNIT_POS == 0 {
        mean[row as usize] = near + rest;
        rstd[row as usize] = scale;
    }
}

/// The gradient of the input in the row with the number of the group.
#[cube(launch_unchecked)]
fn normalize_row_backward(
    dy: &[f32],
    x: &[f32],
    weight: &[f32],
    mean: &[f32],
    rstd: &[f32],
    dx: &mut [f32],
    length: u32,
    group: u32,
    channels: u32,
    hxw: u32,
    #[comptime] kind: RowKind,
) {
    let mut shared = Shared::<[f32]>::new_slice(comptime![(2 * kind.planes) as usize]);
    let row = CUBE_POS_X;
    let start = row * length;
    let count = f32::cast_from(length);
    let (mean, scale) = (mean[row as usize], rstd[row as usize]);

    let mut sum = 0.0f32;
    let mut along = 0.0f32;
    let mut i = UNIT_POS;
    while i < length {
        let mut slope = dy[(start + i) as usize];
        if comptime![kind.has_weight] {
            slope *= weight[channel_of(row, i, group, channels, hxw) as usize];
        }
        sum += slope;
        along += slope * ((x[(start + i) as usize] - mean) * scale);
        i += kind.units;
    }
    let (sum, along) = sum_over_group(sum, along, &mut shared, kind.planes);
    let average = sum / count;
    let along = along / count;

    let mut i = UNIT_POS;
    while i < length {
        let mut slope = dy[(start + i) as usize];
        if comptime![kind.has_weight] {
            slope *= weight[channel_of(row, i, group, channels, hxw) as usize];
        }
        let normal = (x[(start + i) as usize] - mean) * scale;
        dx[(start + i) as usize] = (slope - average - along * normal) * scale;
        i += kind.units;
    }
}

/// What is fixed when the kernel for the gradients of the parameters is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ChannelKind {
    /// How many neighbouring channels a group computes, and how many threads share each.
    columns: u32,
    slices: u32,
    has_weight: bool,
    has_bias: bool,
}

/// The gradients of the weight and the bias, which are sums over all elements of a channel: `n` times
/// `hxw`.
///
/// Neighbouring threads should read neighbours in memory. These are different channels if each has one
/// element in a row, and elements of the same channel otherwise.
#[cube(launch_unchecked)]
fn normalize_parameters_backward(
    dy: &[f32],
    x: &[f32],
    mean: &[f32],
    rstd: &[f32],
    dweight: &mut [f32],
    dbias: &mut [f32],
    n: u32,
    c: u32,
    hxw: u32,
    group: u32,
    #[comptime] kind: ChannelKind,
) {
    let size = comptime![(kind.columns * kind.slices) as usize];
    let mut weights = Shared::<[f32]>::new_slice(size);
    let mut biases = Shared::<[f32]>::new_slice(size);
    let column = UNIT_POS % kind.columns;
    let slice = UNIT_POS / kind.columns;
    let channel = CUBE_POS_X * kind.columns + column;
    let mut weight_sum = 0.0f32;
    let mut bias_sum = 0.0f32;
    if channel < c {
        let own_group = channel / (c / group);
        let mut element = slice;
        while element < n * hxw {
            let batch = element / hxw;
            let place = ((batch * c + channel) * hxw + element % hxw) as usize;
            let slope = dy[place];
            bias_sum += slope;
            if comptime![kind.has_weight] {
                let row = (batch * group + own_group) as usize;
                weight_sum += slope * ((x[place] - mean[row]) * rstd[row]);
            }
            element += kind.slices;
        }
    }
    weights[UNIT_POS as usize] = weight_sum;
    biases[UNIT_POS as usize] = bias_sum;
    sync_cube();
    // Halves the number of sums for each channel until one is left.
    let mut left = comptime![kind.slices].runtime();
    while left > 1 {
        left /= 2;
        if slice < left {
            let other = (UNIT_POS + left * kind.columns) as usize;
            weights[UNIT_POS as usize] += weights[other];
            biases[UNIT_POS as usize] += biases[other];
        }
        sync_cube();
    }
    if slice == 0 && channel < c {
        if comptime![kind.has_weight] {
            dweight[channel as usize] = weights[UNIT_POS as usize];
        }
        if comptime![kind.has_bias] {
            dbias[channel as usize] = biases[UNIT_POS as usize];
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Normalize {
    Forward(RowKind),
    InputBackward(RowKind),
    ParametersBackward(ChannelKind),
}

impl Kernel for Normalize {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        // The smallest planes are the most.
        let rows = |kind: &RowKind| {
            let planes = kind.units.div_ceil(target.min_plane_size());
            (target.settings([kind.units, 1, 1]), RowKind { planes, ..*kind })
        };
        match self {
            Normalize::Forward(kind) => {
                let (settings, kind) = rows(kind);
                Box::new(normalize_row::NormalizeRow::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    (),
                    kind,
                ))
            }
            Normalize::InputBackward(kind) => {
                let (settings, kind) = rows(kind);
                Box::new(normalize_row_backward::NormalizeRowBackward::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    kind,
                ))
            }
            Normalize::ParametersBackward(kind) => {
                Box::new(normalize_parameters_backward::NormalizeParametersBackward::new(
                    target.settings([kind.columns * kind.slices, 1, 1]),
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    *kind,
                ))
            }
        }
    }
}

impl RowKind {
    fn new(groups: &Groups, has_weight: bool, has_bias: bool) -> RowKind {
        let units = ROW_UNITS[usize::from(groups.row_len() >= MIN_LONG_ROW)];
        RowKind { units, planes: 0, has_weight, has_bias }
    }
}

impl ChannelKind {
    fn new(groups: &Groups, has_weight: bool, has_bias: bool) -> ChannelKind {
        // So many threads share the elements of a channel that each has some.
        let slices = |most: i64| (groups.n * groups.hxw / 4).clamp(1, most) as u64;
        let (columns, slices) = if groups.hxw == 1 { (32, slices(32)) } else { (1, slices(256)) };
        let slices = if slices.is_power_of_two() { slices } else { slices.next_power_of_two() / 2 };
        ChannelKind { columns, slices: slices as u32, has_weight, has_bias }
    }
}

fn check_input(input: &Tensor) -> Result<()> {
    Elem::floating(input.dtype(), "GroupNormKernelImpl")?;
    torch_check!(
        input.numel() <= u32::MAX.into(),
        "a tensor is too large to be normalized on the GPU"
    );
    Ok(())
}

/// `native_layer_norm` and `native_group_norm`.
pub(crate) fn norm_kernel(
    inputs: &NormInputs,
    out: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
) -> Result<()> {
    let NormInputs { input, weight, bias, groups, eps } = inputs;
    check_input(input)?;
    let kernel = Normalize::Forward(RowKind::new(groups, weight.is_some(), bias.is_some()));
    // A missing operand is the input again, which the kernel does not read then.
    let read = [input, weight.unwrap_or(input), bias.unwrap_or(input)];
    let operands = read.map(|x| (x, Access::Read)).into_iter();
    let operands = operands.chain([out, mean, rstd].map(|x| (x, Access::Write)));
    let operands = KernelOperands::new(operands);
    let locked = operands.lock()?;
    let mut command = Command::new(&kernel, [groups.rows() as u32, 1, 1]);
    for arg in 0..operands.len() {
        let meta = operands.meta(arg);
        let start = meta.storage_offset() as usize * meta.itemsize();
        let memory = locked.guard().data_ptr(meta.storage()?)?;
        command = if arg < read.len() {
            command.read(memory, start, u32::MAX)
        } else {
            command.write(memory, start, u32::MAX)
        };
    }
    let command =
        command.dims(&[groups.row_len(), groups.group, groups.row_channels(), groups.hxw]);
    queue(input.device())?.push(command.f32(*eps as f32))
}

/// `native_layer_norm_backward` and `native_group_norm_backward`.
pub(crate) fn norm_backward_kernel(inputs: &NormBackwardInputs, grads: &NormGrads) -> Result<()> {
    let NormBackwardInputs { grad_out, input, mean, rstd, weight, groups } = *inputs;
    check_input(input)?;
    let NormGrads { input: dx, weight: dweight, bias: dbias } = grads;
    let mut commands = Vec::with_capacity(2);
    if let Some(dx) = dx {
        let kernel = Normalize::InputBackward(RowKind::new(&groups, weight.is_some(), false));
        let read = vec![grad_out, input, weight.unwrap_or(input), mean, rstd];
        let sizes = [groups.row_len(), groups.group, groups.row_channels(), groups.hxw];
        commands.push((kernel, groups.rows(), read, vec![dx], sizes));
    }
    if let Some(any) = dweight.as_ref().or(dbias.as_ref()) {
        let kind = ChannelKind::new(&groups, dweight.is_some(), dbias.is_some());
        let count = i64::from((groups.c as u32).div_ceil(kind.columns));
        let write = vec![dweight.as_ref().unwrap_or(any), dbias.as_ref().unwrap_or(any)];
        let sizes = [groups.n, groups.c, groups.hxw, groups.group];
        let read = vec![grad_out, input, mean, rstd];
        commands.push((Normalize::ParametersBackward(kind), count, read, write, sizes));
    }
    for (kernel, count, read, write, sizes) in &commands {
        let operands = read.iter().map(|x| (*x, Access::Read));
        let operands = operands.chain(write.iter().map(|x| (*x, Access::Write)));
        let operands = KernelOperands::new(operands);
        let locked = operands.lock()?;
        let mut command = Command::new(kernel, [*count as u32, 1, 1]);
        for arg in 0..operands.len() {
            let meta = operands.meta(arg);
            let start = meta.storage_offset() as usize * meta.itemsize();
            let memory = locked.guard().data_ptr(meta.storage()?)?;
            command = if arg < read.len() {
                command.read(memory, start, u32::MAX)
            } else {
                command.write(memory, start, u32::MAX)
            };
        }
        queue(input.device())?.push(command.dims(sizes))?;
    }
    Ok(())
}
