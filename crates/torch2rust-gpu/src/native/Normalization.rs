// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Normalization.mm (missing: batch_norm, layer_norm)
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

// === Layer norm ===

// === Group norm ===
