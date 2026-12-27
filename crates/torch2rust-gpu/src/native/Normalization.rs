// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/Normalization.mm
//   replaced aten/src/ATen/native/mps/kernels/LayerNorm.metal
//   replaced aten/src/ATen/native/cuda/Normalization.cu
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
use super::planes::{max_of_plane, sum_of_plane, sum_typed};
use super::reduce_ops::AT_ONCE;
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::joining::{Half, PairRule};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::group_norm::{Groups, NormBackwardInputs, NormGrads, NormInputs};
use torch2rust_aten::native::normalization::{BatchNorm, BatchNormBackward};
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, Result, torch_check};

// === Softmax ===
//
// A short line belongs to one thread. For a longer one, a plane or a group of threads works together, because
// neighbouring threads then read neighbouring elements.

/// From this length on, a plane shares a line.
const MIN_SHARED_LINE: i64 = 32;

/// Up to this length, the threads of a plane load their elements at once and keep them in registers. Longer
/// lines have a group each.
const MAX_KEPT_LINE: i64 = 256;

/// So many threads are in such a group.
const SHARED_UNITS: u32 = 256;

/// Who works on a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LineWay {
    Thread,
    /// Each thread has so many elements at most.
    Plane {
        kept: u32,
    },
    Group,
}

impl LineWay {
    fn new(length: i64) -> LineWay {
        if length < MIN_SHARED_LINE {
            LineWay::Thread
        } else if length <= MAX_KEPT_LINE {
            // Lengths up to the same power of two share a kernel.
            LineWay::Plane { kept: (length as u32).div_ceil(PLANE_UNITS).next_power_of_two() }
        } else {
            LineWay::Group
        }
    }

    /// The groups for so many lines.
    fn groups(self, lines: u32) -> u32 {
        match self {
            LineWay::Thread => lines.div_ceil(UNITS),
            LineWay::Plane { .. } => lines.div_ceil(UNITS / PLANE_UNITS),
            LineWay::Group => lines,
        }
    }
}

/// The threads of a plane.
const PLANE_UNITS: u32 = 32;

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
fn summand<F: Float>(x: F, y: F, max: F, #[comptime] kind: SoftmaxKind) -> F {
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
fn softmax_result<F: Float>(x: F, y: F, max: F, scale: F, #[comptime] kind: SoftmaxKind) -> F {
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
fn scale_of<F: Float>(sum: F, #[comptime] kind: SoftmaxKind) -> F {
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
fn larger<F: Float>(a: F, b: F) -> F {
    select(a > b || is_nan::<F>(a), a, b)
}

/// One thread for each line.
#[cube(launch_unchecked)]
fn softmax_line<F: Float>(
    x: &[F],
    y: &[F],
    out: &mut [F],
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
    #[define(F)] _f: ElemType,
) {
    let line = ABSOLUTE_POS_X;
    if line < lines {
        let x_start = offset_of(line, &sizes, &x_strides);
        let y_start = offset_of(line, &sizes, &y_strides);
        let out_start = offset_of(line, &sizes, &out_strides);
        let mut max = F::new(f32::NEG_INFINITY);
        if comptime![!kind.is_backward()] {
            for i in 0..length {
                max = larger::<F>(max, x[(x_start + i * x_stride) as usize]);
            }
        }
        let mut sum = F::from_int(0);
        for i in 0..length {
            let (a, b) =
                (x[(x_start + i * x_stride) as usize], y[(y_start + i * y_stride) as usize]);
            sum += summand::<F>(a, b, max, kind);
        }
        let scale = scale_of::<F>(sum, kind);
        for i in 0..length {
            let (a, b) =
                (x[(x_start + i * x_stride) as usize], y[(y_start + i * y_stride) as usize]);
            out[(out_start + i * out_stride) as usize] = softmax_result::<F>(a, b, max, scale, kind);
        }
    }
}

/// The largest number of a plane, or NaN if there is one.
#[cube]
fn largest_of_plane(value: f32) -> f32 {
    // The functions for a plane do not promise anything about NaN, so it goes separately.
    let has_nan = max_of_plane::<u32>(select(is_nan::<f32>(value), 1u32, 0u32));
    let max = max_of_plane::<f32>(select(is_nan::<f32>(value), f32::NEG_INFINITY, value));
    select(has_nan != 0u32, f32::NAN, max)
}

/// One plane for each line.
#[cube(launch_unchecked)]
fn softmax_plane(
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
    #[comptime] kept: u32,
) {
    let line = CUBE_POS_X * comptime!(UNITS / PLANE_UNITS) + UNIT_POS / PLANE_UNITS;
    let lane = UNIT_POS % PLANE_UNITS;
    if line < lines {
        let x_start = offset_of(line, &sizes, &x_strides);
        let y_start = offset_of(line, &sizes, &y_strides);
        let out_start = offset_of(line, &sizes, &out_strides);
        let mut xs = Sequence::<f32>::new();
        let mut ys = Sequence::<f32>::new();
        let mut exist = Sequence::<bool>::new();
        let mut max = f32::NEG_INFINITY.runtime();
        #[unroll]
        for i in 0..kept {
            let element = lane + i * PLANE_UNITS;
            let is_there = element < length;
            // Where there is none, the first one of the line stands in and does not count.
            let element = select(is_there, element, 0u32);
            let a = x[(x_start + element * x_stride) as usize];
            xs.push(a);
            exist.push(is_there);
            if comptime![kind.is_backward()] {
                ys.push(y[(y_start + element * y_stride) as usize]);
            } else {
                ys.push(a);
                max = larger::<f32>(max, select(is_there, a, f32::NEG_INFINITY));
            }
        }
        if comptime![!kind.is_backward()] {
            max = largest_of_plane(max);
        }
        let mut sum = 0.0f32;
        #[unroll]
        for i in 0..kept {
            let k = i as usize;
            sum += select(exist[k], summand::<f32>(xs[k], ys[k], max, kind), 0.0f32);
        }
        let scale = scale_of::<f32>(sum_of_plane(sum), kind);
        #[unroll]
        for i in 0..kept {
            let k = i as usize;
            if exist[k] {
                let place = out_start + (lane + i * PLANE_UNITS) * out_stride;
                out[place as usize] = softmax_result::<f32>(xs[k], ys[k], max, scale, kind);
            }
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
            max = larger::<f32>(max, x[(x_start + i * x_stride) as usize]);
            i += SHARED_UNITS;
        }
        max = largest_of_plane(max);
        shared[PLANE_POS as usize] = max;
        sync_cube();
        for plane in 0..planes {
            max = larger::<f32>(max, shared[plane as usize]);
        }
        sync_cube();
    }
    let mut sum = 0.0f32;
    let mut i = UNIT_POS;
    while i < length {
        let (a, b) = (x[(x_start + i * x_stride) as usize], y[(y_start + i * y_stride) as usize]);
        sum += summand::<f32>(a, b, max, kind);
        i += SHARED_UNITS;
    }
    shared[PLANE_POS as usize] = sum_of_plane(sum);
    sync_cube();
    let mut sum = 0.0f32;
    for plane in 0..planes {
        sum += shared[plane as usize];
    }
    let scale = scale_of::<f32>(sum, kind);
    let mut i = UNIT_POS;
    while i < length {
        let (a, b) = (x[(x_start + i * x_stride) as usize], y[(y_start + i * y_stride) as usize]);
        out[(out_start + i * out_stride) as usize] = softmax_result::<f32>(a, b, max, scale, kind);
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
        max = larger::<f32>(max, x[(start + i) as usize]);
    }
    let mut sum = 0.0f32;
    for i in 0..length {
        let x = x[(start + i) as usize];
        sum += summand::<f32>(x, x, max, kind);
    }
    let scale = scale_of::<f32>(sum, kind);
    let mut picked = 0.0f32;
    for i in 0..length {
        let x = x[(start + i) as usize];
        let result = softmax_result::<f32>(x, x, max, scale, kind);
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
    let is_shared_forward = softmax.way != LineWay::Thread && !kind.is_backward();
    if softmax.kind != kind || softmax.rank != 1 || is_shared_forward {
        return None;
    }
    // Only the kernel with a group for each line does not have their number first.
    let is_group = softmax.way == LineWay::Group;
    let words = if is_group { command.words } else { &command.words[1..] };
    let &[length, x, y, out, rows, x_row, y_row, out_row] = words else { return None };
    let is_dense = [x, y, out] == [1; 3] && (rows == 1 || [x_row, y_row, out_row] == [length; 3]);
    is_dense.then_some((rows, length))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Softmax {
    elem: Elem,
    kind: SoftmaxKind,
    way: LineWay,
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
        // The kernels have nearly the same arguments.
        macro_rules! build {
            ($kernel:path, $units:expr, [$($count:expr),*] $(, $more:expr)*) => {
                Box::new($kernel(
                    target.settings([$units, 1, 1]),
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    $($count,)*
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    self.kind,
                    $($more,)*
                ))
            };
        }
        match self.way {
            LineWay::Thread => {
                build!(softmax_line::SoftmaxLine::new, UNITS, [(), (), (), (), ()], self.elem.ty())
            }
            LineWay::Plane { kept } => {
                build!(softmax_plane::SoftmaxPlane::new, UNITS, [(), (), (), (), ()], kept)
            }
            LineWay::Group => {
                // The smallest planes need the most places.
                let planes = SHARED_UNITS.div_ceil(target.min_plane_size());
                let new = softmax_group::SoftmaxGroup::new;
                build!(new, SHARED_UNITS, [(), (), (), ()], planes)
            }
        }
    }
}

/// Runs a kernel on the lines along a dimension. `y` is the input again if there is only one.
fn softmax_along(x: &Tensor, y: &Tensor, dim: i64, out: &Tensor, kind: SoftmaxKind) -> Result<()> {
    if x.device().is_mps() && x.dtype().is_reduced_floating_type() && kind == SoftmaxKind::Backward {
        // The MPS reduction writes a result in the input type between the two products.
        let grad = super::opmath::input(x)?;
        let probability = super::opmath::input(y)?;
        let product = ops::mul::call(&grad, &probability)?;
        let sum = ops::sum_dim_intlist::call(&product, Some(&[dim]), true, None)?;
        let rounded = super::opmath::input(&sum.try_to(x.dtype())?)?;
        let difference = ops::sub::call(&grad, &rounded, 1.into())?;
        return ops::copy_::call(out, &ops::mul::call(&difference, &probability)?, false).map(drop);
    }
    if [x, y, out].iter().any(|t| t.dtype().is_reduced_floating_type()) {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        softmax_along(&opmath::input(x)?, &opmath::input(y)?, dim, &outputs.output(out)?, kind)?;
        return outputs.finish();
    }
    let elem = Elem::real(x.dtype(), "softmax")?;
    torch_check!(x.dtype() == y.dtype() && x.dtype() == out.dtype(), "softmax tensors must have matching dtypes");
    let operands =
        KernelOperands::new([(x, Access::Read), (y, Access::Read), (out, Access::Write)]);
    let locked = operands.lock()?;
    let metas = [0, 1, 2].map(|arg| operands.meta(arg));
    let (sizes, dim) = (metas[0].sizes(), dim as usize);
    let others: Vec<usize> = (0..sizes.len()).rev().filter(|other| *other != dim).collect();
    let lines = Dims::select(&metas, sizes, &others).simplify();
    torch_check!(lines.fits_32_bits(), "a tensor is too large for softmax on the GPU");
    let (count, length) = (lines.numel(), sizes[dim]);
    let way = if elem == Elem::F64 { LineWay::Thread } else { LineWay::new(length) };
    let kernel = Softmax { elem, kind, way, rank: lines.rank() as u8 };
    let groups = way.groups(count as u32);
    let memory = |arg: usize| locked.guard().data_ptr(metas[arg].storage()?);
    let mut command = Command::new(&kernel, [groups, 1, 1])
        .read(memory(0)?, lines.walks[0].start, u32::MAX)
        .read(memory(1)?, lines.walks[1].start, u32::MAX)
        .write(memory(2)?, lines.walks[2].start, u32::MAX);
    if way != LineWay::Group {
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
fn batch_statistics<F: Float>(
    input: &[F],
    out: &mut [F],
    channels: u32,
    length: u32,
    count: u32,
    parts: u32,
    #[comptime] planes: u32,
    #[define(F)] _f: ElemType,
) {

    let (channel, part) = (CUBE_POS_X / parts, CUBE_POS_X % parts);
    let (first, end) = part_of_channel(part, count);
    // Every thread keeps the mean of what it has seen (Welford). Large means then cost no digits.
    let mut seen = F::from_int(0);
    let mut mean = F::from_int(0);
    let mut squares = F::from_int(0);
    // After an infinity, the mean is NaN, but this is still infinite.
    let mut sum = F::from_int(0);
    let mut index = first + UNIT_POS;
    while index < end {
        let x = input[place_in_images(index, channel, channels, length) as usize];
        let distance = x - mean;
        seen += F::from_int(1);
        mean += distance / seen;
        squares += distance * (x - mean);
        sum += x;
        index += SHARED_UNITS;
    }
    let plane_seen = sum_typed::<F>(seen);
    let plane_mean = sum_typed::<F>(seen * mean) / max(plane_seen, F::from_int(1));
    let distance = mean - plane_mean;
    let mut shared = Shared::<[F]>::new_slice(comptime!((4 * planes) as usize));
    let place = 4 * PLANE_POS;
    shared[place as usize] = plane_seen;
    shared[(place + 1) as usize] = plane_mean;
    shared[(place + 2) as usize] = sum_typed::<F>(squares + seen * distance * distance);
    shared[(place + 3) as usize] = sum_typed::<F>(sum);
    sync_cube();
    if UNIT_POS == 0 {
        let count = F::cast_from(end - first);
        let mut mean = F::from_int(0);
        let mut sum = F::from_int(0);
        for plane in 0..SHARED_UNITS / PLANE_DIM {
            mean += shared[(4 * plane) as usize] * shared[(4 * plane + 1) as usize];
            sum += shared[(4 * plane + 3) as usize];
        }
        mean /= count;
        let mut squares = F::from_int(0);
        for plane in 0..SHARED_UNITS / PLANE_DIM {
            let distance = shared[(4 * plane + 1) as usize] - mean;
            squares += shared[(4 * plane + 2) as usize]
                + shared[(4 * plane) as usize] * distance * distance;
        }
        out[(2 * CUBE_POS_X) as usize] = select(is_nan::<F>(mean), sum / count, mean);
        out[(2 * CUBE_POS_X + 1) as usize] = squares;
    }
}

/// What a batch norm has besides its input, when a kernel is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BatchNormKind {
    elem: Elem,
    mean_type: Elem,
    training: bool,
    has_weight: bool,
    has_bias: bool,
    has_running_mean: bool,
    has_running_var: bool,
}

/// Puts the parts of [`batch_statistics`] together, and updates the running statistics.
#[cube(launch_unchecked)]
fn finish_statistics<F: Float>(
    from: &[F],
    mean_out: &mut [F],
    invstd_out: &mut [F],
    running_mean: &mut [F],
    running_var: &mut [F],
    channels: u32,
    count: u32,
    parts: u32,
    strides: Sequence<u32>,
    eps: InputScalar,
    momentum: InputScalar,
    rest: InputScalar,
    #[comptime] kind: BatchNormKind,
    #[define(F)] _f: ElemType,
) {
    let eps = eps.get::<F>();
    let momentum = momentum.get::<F>();
    let rest = rest.get::<F>();

    let channel = ABSOLUTE_POS_X;
    if channel < channels {
        let start = 2 * channel * parts;
        let total = F::cast_from(count);
        let mut mean = F::from_int(0);
        for part in 0..parts {
            let (first, end) = part_of_channel(part, count);
            mean += from[(start + 2 * part) as usize] * (F::cast_from(end - first) / total);
        }
        let mut squares = F::from_int(0);
        for part in 0..parts {
            let (first, end) = part_of_channel(part, count);
            let distance = from[(start + 2 * part) as usize] - mean;
            squares += from[(start + 2 * part + 1) as usize]
                + F::cast_from(end - first) * distance * distance;
        }
        let var = squares / total + eps;
        mean_out[(channel * strides[0]) as usize] = mean;
        invstd_out[(channel * strides[1]) as usize] =
            select(var == F::from_int(0), F::from_int(0), var.sqrt().recip());
        if kind.has_running_mean {
            let place = (channel * strides[2]) as usize;
            running_mean[place] = momentum * mean + rest * running_mean[place];
        }
        if kind.has_running_var {
            let place = (channel * strides[3]) as usize;
            // Without a degree of freedom, this is NaN.
            let new = squares / F::cast_from(count - 1);
            running_var[place] = momentum * new + rest * running_var[place];
        }
    }
}

/// `1 / sqrt(var + eps)` for a channel, which `spread` has in training. In evaluation it has the variance.
#[cube]
fn invstd_of<F: Float>(spread: F, eps: F, #[comptime] training: bool) -> F {
    if training { spread } else { (spread + eps).sqrt().recip() }
}

/// `out = (x - mean) * invstd * weight + bias`
#[cube(launch_unchecked)]
fn normalize<F: Float>(
    input: &[F],
    mean: &[F],
    spread: &[F],
    weight: &[F],
    bias: &[F],
    out: &mut [F],
    count: u32,
    channels: u32,
    length: u32,
    strides: Sequence<u32>,
    eps: InputScalar,
    #[comptime] kind: BatchNormKind,
    #[define(F)] _f: ElemType,
) {
    let eps = eps.get::<F>();

    let index = ABSOLUTE_POS_X;
    if index < count {
        let channel = index / length % channels;
        let spread = spread[(channel * strides[1]) as usize];
        let mut factor = invstd_of::<F>(spread, eps, kind.training);
        if kind.has_weight {
            factor *= weight[(channel * strides[2]) as usize];
        }
        // MPS normalizes with the saved mean, rounded after the reduction.
        let mut center = mean[(channel * strides[0]) as usize];
        if comptime!(kind.mean_type == Elem::F16) {
            center = F::cast_from(torch2rust_c10::f16::cast_from(center));
        }
        if comptime!(kind.mean_type == Elem::BF16) {
            center = F::cast_from(torch2rust_c10::bf16::cast_from(center));
        }
        let mut result = (input[index as usize] - center) * factor;
        if kind.has_bias {
            result += bias[(channel * strides[3]) as usize];
        }
        out[index as usize] = result;
    }
}

/// The sum of the gradient over a part of a channel, and that of its product with `x - mean`.
#[cube(launch_unchecked)]
fn gradient_sums<F: Float>(
    grad: &[F],
    input: &[F],
    mean: &[F],
    out: &mut [F],
    channels: u32,
    length: u32,
    count: u32,
    parts: u32,
    mean_stride: u32,
    #[comptime] planes: u32,
    #[define(F)] _f: ElemType,
) {

    let (channel, part) = (CUBE_POS_X / parts, CUBE_POS_X % parts);
    let (first, end) = part_of_channel(part, count);
    let mean = mean[(channel * mean_stride) as usize];
    let mut sum = F::from_int(0);
    let mut product = F::from_int(0);
    let mut index = first + UNIT_POS;
    while index < end {
        let place = place_in_images(index, channel, channels, length) as usize;
        let value = grad[place];
        sum += value;
        product += value * (input[place] - mean);
        index += SHARED_UNITS;
    }
    let mut shared = Shared::<[F]>::new_slice(comptime!((2 * planes) as usize));
    shared[(2 * PLANE_POS) as usize] = sum_typed::<F>(sum);
    shared[(2 * PLANE_POS + 1) as usize] = sum_typed::<F>(product);
    sync_cube();
    if UNIT_POS == 0 {
        let mut sum = F::from_int(0);
        let mut product = F::from_int(0);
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
    elem: Elem,
    training: bool,
    has_grad_weight: bool,
    has_grad_bias: bool,
}

/// Puts the parts of [`gradient_sums`] together. `out` gets the mean of the gradient and the slope that
/// [`batch_norm_backward`] needs, for each channel.
#[cube(launch_unchecked)]
fn finish_gradient<F: Float>(
    from: &[F],
    spread: &[F],
    out: &mut [F],
    grad_weight: &mut [F],
    grad_bias: &mut [F],
    channels: u32,
    count: u32,
    parts: u32,
    strides: Sequence<u32>,
    eps: InputScalar,
    #[comptime] kind: GradientKind,
    #[define(F)] _f: ElemType,
) {
    let eps = eps.get::<F>();

    let channel = ABSOLUTE_POS_X;
    if channel < channels {
        let mut sum = F::from_int(0);
        let mut product = F::from_int(0);
        for part in 0..parts {
            let place = 2 * (channel * parts + part);
            sum += from[place as usize];
            product += from[(place + 1) as usize];
        }
        let invstd = invstd_of::<F>(spread[(channel * strides[0]) as usize], eps, kind.training);
        let total = F::cast_from(count);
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
fn batch_norm_backward<F: Float>(
    grad: &[F],
    input: &[F],
    mean: &[F],
    spread: &[F],
    weight: &[F],
    sums: &[F],
    out: &mut [F],
    count: u32,
    channels: u32,
    length: u32,
    strides: Sequence<u32>,
    eps: InputScalar,
    #[comptime] training: bool,
    #[comptime] has_weight: bool,
    #[define(F)] _f: ElemType,
) {
    let eps = eps.get::<F>();

    let index = ABSOLUTE_POS_X;
    if index < count {
        let channel = index / length % channels;
        let mut factor = invstd_of::<F>(spread[(channel * strides[1]) as usize], eps, training);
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
    Statistics(Elem),
    FinishStatistics(BatchNormKind),
    Normalize(BatchNormKind),
    GradientSums(Elem),
    FinishGradient(GradientKind),
    Backward { elem: Elem, training: bool, has_weight: bool },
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
            BatchNormKernel::Statistics(elem) => Box::new(batch_statistics::BatchStatistics::new(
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
                    elem.ty(),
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
                    crate::command::number(kind.elem.ty()),
                    crate::command::number(kind.elem.ty()),
                    crate::command::number(kind.elem.ty()),
                    kind,
                    kind.elem.ty(),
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
                    crate::command::number(kind.elem.ty()),
                kind,
                    kind.elem.ty(),
                )),
            BatchNormKernel::GradientSums(elem) => Box::new(gradient_sums::GradientSums::new(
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
                    elem.ty(),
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
                    crate::command::number(kind.elem.ty()),
                    kind,
                    kind.elem.ty(),
                ))
            }
            BatchNormKernel::Backward { elem, training, has_weight } => {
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
                    crate::command::number(elem.ty()),
                    training,
                    has_weight,
                    elem.ty(),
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
    if args.input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        use torch2rust_aten::native::normalization::{BatchStatistics, PerChannel};
        let per = args.per_channel;
        let mut running = |t| if args.training.is_some() { outputs.updated(t) } else { opmath::optional(t) };
        let running_mean = running(per.running_mean)?;
        let running_var = running(per.running_var)?;
        let mean = outputs.optional(args.training.as_ref().map(|s| s.mean))?;
        let invstd = outputs.optional(args.training.as_ref().map(|s| s.invstd))?;
        let mean_type = if args.input.device().is_mps() {
            Elem::real(args.input.dtype(), "batch_norm")?
        } else {
            Elem::F32
        };
        batch_norm_float(&BatchNorm {
            input: &opmath::input(args.input)?,
            output: &outputs.output(args.output)?,
            per_channel: PerChannel {
                weight: opmath::optional(per.weight)?.as_ref(),
                bias: opmath::optional(per.bias)?.as_ref(),
                running_mean: running_mean.as_ref(),
                running_var: running_var.as_ref(),
            },
            training: args.training.as_ref().map(|s| BatchStatistics {
                mean: mean.as_ref().expect("training has a mean"),
                invstd: invstd.as_ref().expect("training has an inverse deviation"),
                momentum: s.momentum,
            }),
            eps: args.eps,
        }, mean_type)?;
        return outputs.finish();
    }
    batch_norm_float(args, Elem::F32)
}

fn batch_norm_float(args: &BatchNorm, mean_type: Elem) -> Result<()> {
    let elem = Elem::real(args.input.dtype(), "batch_norm")?;
    let shape = BatchShape::new(args.input)?;
    let parts = args.training.as_ref().map(|_| shape.pairs(args.input, shape.parts)).transpose()?;
    let given = args.per_channel;
    let kind = BatchNormKind {
        elem,
        mean_type,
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
        let kernel = BatchNormKernel::Statistics(elem);
        let command = Command::new(&kernel, groups)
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
            .real(elem, args.eps)
            .real(elem, statistics.momentum)
            .real(elem, 1.0 - statistics.momentum);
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
        .real(elem, args.eps);
    queue.push(command)
}

pub(crate) fn batch_norm_backward_kernel(args: &BatchNormBackward) -> Result<()> {
    if args.input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        batch_norm_backward_kernel(&BatchNormBackward {
            input: &opmath::input(args.input)?,
            grad_output: &opmath::input(args.grad_output)?,
            weight: opmath::optional(args.weight)?.as_ref(),
            statistics: [&opmath::input(args.statistics[0])?, &opmath::input(args.statistics[1])?],
            grad_input: outputs.optional(args.grad_input)?.as_ref(),
            grad_weight: outputs.optional(args.grad_weight)?.as_ref(),
            grad_bias: outputs.optional(args.grad_bias)?.as_ref(),
            training: args.training,
            eps: args.eps,
        })?;
        return outputs.finish();
    }
    let elem = Elem::real(args.input.dtype(), "batch_norm_backward")?;
    let shape = BatchShape::new(args.input)?;
    let kind = GradientKind {
        elem,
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
        let kernel = BatchNormKernel::GradientSums(elem);
        let command = Command::new(&kernel, groups)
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
            .real(elem, args.eps);
        queue.push(command)?;
    }
    if args.grad_input.is_none() {
        return Ok(());
    }
    let kernel =
        BatchNormKernel::Backward { elem, training: args.training, has_weight: args.weight.is_some() };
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
        .real(elem, args.eps);
    queue.push(command)
}

// === Layer norm and group norm ===
//
// Both normalize rows of neighbouring elements ([`Groups`]). A group of threads works on one long row or on
// several short ones, or, for the gradients of the weight and the bias, on one channel or some neighbouring
// ones.

/// The threads that share a row. More only pay off for long rows.
const ROW_UNITS: [u32; 2] = [32, 256];

/// From this length on, a row gets the larger number of threads.
const MIN_LONG_ROW: i64 = 512;

/// The rows of a group if a plane has one. The GPU starts groups at a limited rate.
const PLANE_ROWS: u32 = 32;

/// Up to this length, the threads load the elements of their row at once and keep them in registers.
const MAX_KEPT_ROW: i64 = 256;

/// The sums of two numbers over all threads of a group.
#[cube]
fn sum_over_group<F: Float>(a: F, b: F, shared: &mut [F], #[comptime] planes: u32) -> (F, F) {
    let mut a = sum_typed::<F>(a);
    let mut b = sum_typed::<F>(b);
    if comptime![planes > 1] {
        shared[PLANE_POS as usize] = a;
        shared[(planes + PLANE_POS) as usize] = b;
        sync_cube();
        a = F::from_int(0);
        b = F::from_int(0);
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
    elem: Elem,
    intermediate: Elem,
    /// The threads for a row, and the planes that they form at most.
    units: u32,
    planes: u32,
    /// The rows of a group.
    rows: u32,
    /// How many elements a thread loads at once and keeps, or 0 if it loads them each time it needs them.
    kept: u32,
    has_weight: bool,
    has_bias: bool,
}

#[cube]
fn normalized_value<F: Float>(x: F, near: F, rest: F, scale: F, #[comptime] elem: Elem) -> F {
    if comptime!(elem == Elem::F32) {
        (x - near - rest) * scale
    } else {
        (x - saved::<F>(near + rest, elem)) * saved::<F>(scale, elem)
    }
}

#[cube]
fn saved<F: Float>(value: F, #[comptime] elem: Elem) -> F {
    if comptime!(elem == Elem::F16) {
        F::cast_from(torch2rust_c10::f16::cast_from(value))
    } else if comptime!(elem == Elem::BF16) {
        F::cast_from(torch2rust_c10::bf16::cast_from(value))
    } else {
        value
    }
}

// The MPS layer norm graph stores 1/N and the two per-row gradient
// coefficients in the input type. Each sum itself is computed in float32.
#[cube]
fn row_gradient<F: Float>(slope: F, centered: F, scale: F, sum: F, along: F, count: F, #[comptime] elem: Elem) -> F {
    if comptime!(elem == Elem::F32) {
        (slope - sum / count - (along / count) * (centered * scale)) * scale
    } else {
        let reciprocal = saved::<F>(count.recip(), elem);
        let factor = saved::<F>(along * (scale * scale), elem);
        let shift = saved::<F>((reciprocal * sum) * scale, elem);
        slope * scale - (reciprocal * centered) * factor - shift
    }
}

/// The number of the channel of an element of a row.
#[cube]
fn channel_of(row: u32, element: u32, group: u32, channels: u32, hxw: u32) -> u32 {
    (row % group) * channels + element / hxw
}

/// The row of this thread, and its number among the threads for that row.
#[cube]
fn own_row(#[comptime] kind: RowKind) -> (u32, u32) {
    let mut row = CUBE_POS_X;
    let mut lane = UNIT_POS;
    if comptime![kind.rows > 1] {
        row = CUBE_POS_X * kind.rows + UNIT_POS / kind.units;
        lane = UNIT_POS % kind.units;
    }
    (row, lane)
}

/// The elements of a short row that belong to this thread, and whether they exist.
#[cube]
fn load_row<F: Float>(
    from: &[F],
    start: u32,
    lane: u32,
    length: u32,
    #[comptime] kind: RowKind,
) -> (Sequence<F>, Sequence<bool>) {
    let mut values = Sequence::<F>::new();
    let mut exist = Sequence::<bool>::new();
    #[unroll]
    for i in 0..kind.kept {
        let element = lane + i * kind.units;
        let is_there = element < length;
        // Where there is none, the first one of the row stands in and does not count.
        let place = select(is_there, start + element, start);
        values.push(from[place as usize]);
        exist.push(is_there);
    }
    (values, exist)
}

/// Normalizes a short row.
#[cube(launch_unchecked)]
fn normalize_short_row<F: Float>(
    x: &[F],
    weight: &[F],
    bias: &[F],
    y: &mut [F],
    mean: &mut [F],
    rstd: &mut [F],
    length: u32,
    group: u32,
    channels: u32,
    hxw: u32,
    rows: u32,
    eps: InputScalar,
    #[comptime] kind: RowKind,
    #[define(F)] _f: ElemType,
) {
    let eps = eps.get::<F>();

    let (row, lane) = own_row(kind);
    if row < rows {
        let start = row * length;
        let count = F::cast_from(length);
        let (values, exist) = load_row::<F>(x, start, lane, length, kind);
        let mut sum = F::from_int(0);
        #[unroll]
        for i in 0..kind.kept {
            sum += select(exist[i as usize], values[i as usize], F::from_int(0));
        }
        // The same steps as in `normalize_row`.
        let near = sum_typed::<F>(sum) / count;
        let mut sum = F::from_int(0);
        let mut squares = F::from_int(0);
        #[unroll]
        for i in 0..kind.kept {
            let distance = select(exist[i as usize], values[i as usize] - near, F::from_int(0));
            sum += distance;
            squares += distance * distance;
        }
        let rest = sum_typed::<F>(sum) / count;
        let variance = max(sum_typed::<F>(squares) / count - rest * rest, F::from_int(0));
        let scale = (variance + eps).sqrt().recip();
        #[unroll]
        for i in 0..kind.kept {
            if exist[i as usize] {
                let element = lane + i * kind.units;
                let mut value =
                    normalized_value::<F>(values[i as usize], near, rest, scale, kind.intermediate);
                let channel = channel_of(row, element, group, channels, hxw);
                if comptime![kind.has_weight] {
                    value *= weight[channel as usize];
                }
                if comptime![kind.has_bias] {
                    value += bias[channel as usize];
                }
                y[(start + element) as usize] = value;
            }
        }
        if lane == 0 {
            mean[row as usize] = near + rest;
            rstd[row as usize] = scale;
        }
    }
}

/// The gradient of the input in a short row.
#[cube(launch_unchecked)]
fn normalize_short_row_backward<F: Float>(
    dy: &[F],
    x: &[F],
    weight: &[F],
    mean: &[F],
    rstd: &[F],
    dx: &mut [F],
    length: u32,
    group: u32,
    channels: u32,
    hxw: u32,
    rows: u32,
    #[comptime] kind: RowKind,
    #[define(F)] _f: ElemType,
) {

    let (row, lane) = own_row(kind);
    if row < rows {
        let start = row * length;
        let count = F::cast_from(length);
        let (values, exist) = load_row::<F>(x, start, lane, length, kind);
        let (grads, _) = load_row::<F>(dy, start, lane, length, kind);
        let (mean, scale) = (mean[row as usize], rstd[row as usize]);
        let mut slopes = Sequence::<F>::new();
        let mut centered = Sequence::<F>::new();
        let mut sum = F::from_int(0);
        let mut along = F::from_int(0);
        #[unroll]
        for i in 0..kind.kept {
            let is_there = exist[i as usize];
            let mut slope = grads[i as usize];
            if comptime![kind.has_weight] {
                let element = select(is_there, lane + i * kind.units, 0u32);
                slope *= weight[channel_of(row, element, group, channels, hxw) as usize];
            }
            let slope = select(is_there, slope, F::from_int(0));
            let normal = select(is_there, (values[i as usize] - mean) * scale, F::from_int(0));
            sum += slope;
            along += slope * normal;
            slopes.push(slope);
            centered.push(values[i as usize] - mean);
        }
        let sum = sum_typed::<F>(sum);
        let along = sum_typed::<F>(along);
        #[unroll]
        for i in 0..kind.kept {
            if exist[i as usize] {
                let slope = slopes[i as usize];
                let place = start + lane + i * kind.units;
                dx[place as usize] = row_gradient::<F>(slope, centered[i as usize], scale, sum, along, count, kind.intermediate);
            }
        }
    }
}

/// Normalizes the row with the number of the group.
#[cube(launch_unchecked)]
fn normalize_row<F: Float>(
    x: &[F],
    weight: &[F],
    bias: &[F],
    y: &mut [F],
    mean: &mut [F],
    rstd: &mut [F],
    length: u32,
    group: u32,
    channels: u32,
    hxw: u32,
    eps: InputScalar,
    #[comptime] kind: RowKind,
    #[define(F)] _f: ElemType,
) {
    let eps = eps.get::<F>();

    let mut shared = Shared::<[F]>::new_slice(comptime![(2 * kind.planes) as usize]);
    let row = CUBE_POS_X;
    let start = row * length;
    let count = F::cast_from(length);

    let mut sum = F::from_int(0);
    let mut i = UNIT_POS;
    while i < length {
        sum += x[(start + i) as usize];
        i += kind.units;
    }
    let (sum, _) = sum_over_group::<F>(sum, F::from_int(0), &mut shared, kind.planes);
    let near = sum / count;
    // The distances from a number near the mean are small, so their sums are exact enough to correct it.
    let mut sum = F::from_int(0);
    let mut squares = F::from_int(0);
    let mut i = UNIT_POS;
    while i < length {
        let distance = x[(start + i) as usize] - near;
        sum += distance;
        squares += distance * distance;
        i += kind.units;
    }
    let (sum, squares) = sum_over_group::<F>(sum, squares, &mut shared, kind.planes);
    let rest = sum / count;
    let variance = max(squares / count - rest * rest, F::from_int(0));
    let scale = (variance + eps).sqrt().recip();

    let mut i = UNIT_POS;
    while i < length {
        let mut value =
            normalized_value::<F>(x[(start + i) as usize], near, rest, scale, kind.intermediate);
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
fn normalize_row_backward<F: Float>(
    dy: &[F],
    x: &[F],
    weight: &[F],
    mean: &[F],
    rstd: &[F],
    dx: &mut [F],
    length: u32,
    group: u32,
    channels: u32,
    hxw: u32,
    #[comptime] kind: RowKind,
    #[define(F)] _f: ElemType,
) {

    let mut shared = Shared::<[F]>::new_slice(comptime![(2 * kind.planes) as usize]);
    let row = CUBE_POS_X;
    let start = row * length;
    let count = F::cast_from(length);
    let (mean, scale) = (mean[row as usize], rstd[row as usize]);

    let mut sum = F::from_int(0);
    let mut along = F::from_int(0);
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
    let (sum, along) = sum_over_group::<F>(sum, along, &mut shared, kind.planes);

    let mut i = UNIT_POS;
    while i < length {
        let mut slope = dy[(start + i) as usize];
        if comptime![kind.has_weight] {
            slope *= weight[channel_of(row, i, group, channels, hxw) as usize];
        }
        let centered = x[(start + i) as usize] - mean;
        dx[(start + i) as usize] = row_gradient::<F>(slope, centered, scale, sum, along, count, kind.intermediate);
        i += kind.units;
    }
}

/// What is fixed when the kernel for the gradients of the parameters is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ChannelKind {
    elem: Elem,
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
fn normalize_parameters_backward<F: Float>(
    dy: &[F],
    x: &[F],
    mean: &[F],
    rstd: &[F],
    dweight: &mut [F],
    dbias: &mut [F],
    n: u32,
    c: u32,
    hxw: u32,
    group: u32,
    #[comptime] kind: ChannelKind,
    #[define(F)] _f: ElemType,
) {

    let size = comptime![(kind.columns * kind.slices) as usize];
    let mut weights = Shared::<[F]>::new_slice(size);
    let mut biases = Shared::<[F]>::new_slice(size);
    let column = UNIT_POS % kind.columns;
    let slice = UNIT_POS / kind.columns;
    let channel = CUBE_POS_X * kind.columns + column;
    let mut weight_sum = F::from_int(0);
    let mut bias_sum = F::from_int(0);
    if channel < c {
        let own_group = channel / (c / group);
        let mut element = slice;
        if comptime![kind.columns > 1] {
            // Each row has one element of the channel. The loads for several rows start at once, because a
            // thread waits long for each.
            while element + (AT_ONCE - 1) * kind.slices < n {
                let mut slopes = Sequence::<F>::new();
                let mut factors = Sequence::<F>::new();
                #[unroll]
                for i in 0..AT_ONCE {
                    let batch = element + i * kind.slices;
                    let place = (batch * c + channel) as usize;
                    slopes.push(dy[place]);
                    if comptime![kind.has_weight] {
                        let row = (batch * group + own_group) as usize;
                        factors.push((x[place] - mean[row]) * rstd[row]);
                    }
                }
                #[unroll]
                for i in 0..AT_ONCE {
                    let slope = slopes[i as usize];
                    bias_sum += slope;
                    if comptime![kind.has_weight] {
                        weight_sum += slope * factors[i as usize];
                    }
                }
                element += AT_ONCE * kind.slices;
            }
        }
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
            let part = weights[other];
            weights[UNIT_POS as usize] += part;
            let part = biases[other];
            biases[UNIT_POS as usize] += part;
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
            (target.settings([kind.units * kind.rows, 1, 1]), RowKind { planes, ..*kind })
        };
        match self {
            Normalize::Forward(kind) if kind.kept > 0 => {
                let (settings, kind) = rows(kind);
                Box::new(normalize_short_row::NormalizeShortRow::new(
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
                    crate::command::number(kind.elem.ty()),
                    kind,
                    kind.elem.ty(),
                ))
            }
            Normalize::InputBackward(kind) if kind.kept > 0 => {
                let (settings, kind) = rows(kind);
                Box::new(normalize_short_row_backward::NormalizeShortRowBackward::new(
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
                    kind.elem.ty(),
                ))
            }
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
                    crate::command::number(kind.elem.ty()),
                    kind,
                    kind.elem.ty(),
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
                    kind.elem.ty(),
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
                    kind.elem.ty(),
                ))
            }
        }
    }
}

impl RowKind {
    fn new(elem: Elem, groups: &Groups, has_weight: bool, has_bias: bool) -> RowKind {
        let length = groups.row_len();
        let units = ROW_UNITS[usize::from(length >= MIN_LONG_ROW)];
        let (rows, kept) = if length <= MAX_KEPT_ROW {
            // Lengths up to the same power of two share a kernel.
            (PLANE_ROWS, (length as u32).div_ceil(units).next_power_of_two())
        } else {
            (1, 0)
        };
        RowKind { elem, units, planes: 0, rows, kept, has_weight, has_bias, intermediate: Elem::F32 }
    }

    /// The groups for so many rows, and the numbers that the kernels need for the sizes.
    fn numbers(&self, groups: &Groups) -> (i64, Vec<i64>) {
        let rows = groups.rows();
        let mut numbers = vec![groups.row_len(), groups.group, groups.row_channels(), groups.hxw];
        if self.kept > 0 {
            numbers.push(rows);
        }
        ((rows as u64).div_ceil(self.rows.into()) as i64, numbers)
    }
}

impl ChannelKind {
    fn new(elem: Elem, groups: &Groups, has_weight: bool, has_bias: bool) -> ChannelKind {
        // So many threads share the elements of a channel that each has some.
        let slices = |most: i64| (groups.n * groups.hxw / 4).clamp(1, most) as u64;
        let (columns, slices) = if groups.hxw == 1 { (32, slices(32)) } else { (1, slices(256)) };
        let slices = if slices.is_power_of_two() { slices } else { slices.next_power_of_two() / 2 };
        ChannelKind { elem, columns, slices: slices as u32, has_weight, has_bias }
    }
}

fn check_input(input: &Tensor) -> Result<Elem> {
    let elem = Elem::real(input.dtype(), "GroupNormKernelImpl")?;
    torch_check!(
        input.numel() <= u32::MAX.into(),
        "a tensor is too large to be normalized on the GPU"
    );
    Ok(elem)
}

/// `native_layer_norm` and `native_group_norm`.
pub(crate) fn norm_kernel<const GROUP: bool>(
    inputs: &NormInputs,
    out: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
) -> Result<()> {
    if inputs.input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        // CUDA group norm reads statistics back from the saved tensors.
        // Layer norm instead keeps its full-precision reduction in registers.
        let intermediate = if GROUP && inputs.input.device().is_cuda() {
            Elem::real(mean.dtype(), "native_group_norm")?
        } else {
            Elem::F32
        };
        norm_forward_float(
            &NormInputs {
                input: &opmath::input(inputs.input)?,
                weight: opmath::optional(inputs.weight)?.as_ref(),
                bias: opmath::optional(inputs.bias)?.as_ref(),
                ..*inputs
            },
            &outputs.output(out)?,
            &outputs.output(mean)?,
            &outputs.output(rstd)?,
            intermediate,
        )?;
        return outputs.finish();
    }
    norm_forward_float(inputs, out, mean, rstd, Elem::F32)
}

fn norm_forward_float(
    inputs: &NormInputs,
    out: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
    intermediate: Elem,
) -> Result<()> {
    let NormInputs { input, weight, bias, groups, eps } = inputs;
    let elem = check_input(input)?;
    let mut kind = RowKind::new(elem, groups, weight.is_some(), bias.is_some());
    kind.intermediate = intermediate;
    let kernel = Normalize::Forward(kind);
    // A missing operand is the input again, which the kernel does not read then.
    let read = [input, weight.unwrap_or(input), bias.unwrap_or(input)];
    let operands = read.map(|x| (x, Access::Read)).into_iter();
    let operands = operands.chain([out, mean, rstd].map(|x| (x, Access::Write)));
    let operands = KernelOperands::new(operands);
    let locked = operands.lock()?;
    let (count, numbers) = kind.numbers(groups);
    let mut command = Command::new(&kernel, [count as u32, 1, 1]);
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
    queue(input.device())?.push(command.dims(&numbers).real(elem, *eps))
}

/// `native_layer_norm_backward` and `native_group_norm_backward`.
pub(crate) fn norm_backward_kernel(inputs: &NormBackwardInputs, grads: &NormGrads, layer: bool) -> Result<()> {
    if inputs.input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        let intermediate = if layer && inputs.input.device().is_mps() {
            Elem::real(inputs.input.dtype(), "native_layer_norm_backward")?
        } else { Elem::F32 };
        norm_backward_float(&NormBackwardInputs {
            input: &opmath::input(inputs.input)?,
            weight: opmath::optional(inputs.weight)?.as_ref(),
            grad_out: &opmath::input(inputs.grad_out)?,
            mean: &opmath::input(inputs.mean)?,
            rstd: &opmath::input(inputs.rstd)?,
            ..*inputs
        }, &NormGrads {
            input: outputs.optional(grads.input.as_ref())?,
            weight: outputs.optional(grads.weight.as_ref())?,
            bias: outputs.optional(grads.bias.as_ref())?,
        }, intermediate)?;
        return outputs.finish();
    }
    norm_backward_float(inputs, grads, Elem::F32)
}

fn norm_backward_float(inputs: &NormBackwardInputs, grads: &NormGrads, intermediate: Elem) -> Result<()> {
    let NormBackwardInputs { grad_out, input, mean, rstd, weight, groups } = *inputs;
    let elem = check_input(input)?;
    let NormGrads { input: dx, weight: dweight, bias: dbias } = grads;
    let mut commands = Vec::with_capacity(2);
    if let Some(dx) = dx {
        let mut kind = RowKind::new(elem, &groups, weight.is_some(), false);
        kind.intermediate = intermediate;
        let read = vec![grad_out, input, weight.unwrap_or(input), mean, rstd];
        let (count, sizes) = kind.numbers(&groups);
        commands.push((Normalize::InputBackward(kind), count, read, vec![dx], sizes));
    }
    if let Some(any) = dweight.as_ref().or(dbias.as_ref()) {
        let kind = ChannelKind::new(elem, &groups, dweight.is_some(), dbias.is_some());
        let count = i64::from((groups.c as u32).div_ceil(kind.columns));
        let write = vec![dweight.as_ref().unwrap_or(any), dbias.as_ref().unwrap_or(any)];
        let sizes = vec![groups.n, groups.c, groups.hxw, groups.group];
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
