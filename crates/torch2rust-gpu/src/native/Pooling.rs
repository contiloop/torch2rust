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
//! The gradient of a mean gives each pixel its share from all windows that cover it. That of a maximum is a
//! sum at the places that the indices name, which `scatter_add` computes and checks. Usually the indices come
//! from the kernel for the maximum, and then each lies in its window. In that case a pixel only has to look at
//! the windows that cover it ([`max_pool_backward`]), which takes one command instead of two.
//! [`KnownIndices`] tells whether it is so.
//!
//! Small windows have programs of their own, in which all loads of a thread start at once.

use super::elem::{Elem, is_nan};
use super::indexing_kernels::{Update, scatter_kernel};
use super::last_step::{Last, LastStep, finish};
use super::loops::UNITS;
use crate::command::{AnyKernel as _, Command, Kernel, Target, buffer, numbers};
use crate::joining::{Half, Pair, Part, Side};
use crate::memory::Mark;
use crate::stream::queue;
use cubecl::prelude::*;
use parking_lot::Mutex;
use smallvec::{SmallVec, smallvec};
use std::collections::VecDeque;
use torch2rust_aten::native::pool::{Averages, Pool2dParams};
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, DataPtr, Result, ScalarType, TensorMeta, torch_check};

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

/// Compares an element with the largest so far, and returns the new largest and its place.
#[cube]
fn larger<E: Numeric>(value: E, candidate: u32, largest: E, place: u32) -> (E, u32) {
    // NaN stays, and a later one wins.
    let is_larger = value > largest || is_nan::<E>(value);
    (select(is_larger, value, largest), select(is_larger, candidate, place))
}

/// `kernel` is the height and the width of small windows that lie on the image with all their elements, or 0.
#[cube(launch_unchecked)]
fn max_pool<E: Numeric>(
    input: &[E],
    out: &mut [E],
    indices: &mut [i64],
    count: u32,
    shape: Sequence<u32>,
    #[comptime] kernel: [u8; 2],
    #[define(E)] _e: ElemType,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let (x, rest) = (index % shape[OUTPUT + 1], index / shape[OUTPUT + 1]);
        let (y, image) = (rest % shape[OUTPUT], rest / shape[OUTPUT]);
        let width = shape[INPUT + 1];
        let start = image * shape[INPUT] * width;
        if comptime!(kernel[0] > 0) {
            let first = y * shape[STRIDE] * width + x * shape[STRIDE + 1];
            let mut elements = Sequence::<E>::new();
            let mut places = Sequence::<u32>::new();
            #[unroll]
            for i in 0..comptime!(u32::from(kernel[0])) {
                let row = first + i * shape[DILATION] * width;
                #[unroll]
                for j in 0..comptime!(u32::from(kernel[1])) {
                    let place = row + j * shape[DILATION + 1];
                    places.push(place);
                    elements.push(input[(start + place) as usize]);
                }
            }
            let (mut largest, mut place) = (elements[0], first);
            #[unroll]
            for i in 1..comptime!(usize::from(kernel[0]) * usize::from(kernel[1])) {
                let (new, new_place) = larger::<E>(elements[i], places[i], largest, place);
                largest = new;
                place = new_place;
            }
            out[index as usize] = largest;
            indices[index as usize] = i64::cast_from(place);
        } else {
            let (row, rows) = covered(y, &shape, 0usize);
            let (column, columns) = covered(x, &shape, 1usize);
            let mut place = row * width + column;
            let mut largest = input[(start + place) as usize];
            for i in 0..rows {
                for j in 0..columns {
                    let candidate =
                        (row + i * shape[DILATION]) * width + column + j * shape[DILATION + 1];
                    let value = input[(start + candidate) as usize];
                    let (new, new_place) = larger::<E>(value, candidate, largest, place);
                    largest = new;
                    place = new_place;
                }
            }
            out[index as usize] = largest;
            indices[index as usize] = i64::cast_from(place);
        }
    }
}

/// What is fixed when the kernel for the gradient of a maximum is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MaxBackwardKind {
    kernel: [u8; 2],
    stride: [u8; 2],
    last: Last,
}

/// Gives each pixel the elements of `grad` for the windows whose indices name it. A thread has a *cell* of
/// pixels, as large as the stride: those from the start of a window up to that of the next one. The windows
/// that begin there or in the cell before can cover them. The cells begin with the padding.
#[cube(launch_unchecked)]
fn max_pool_backward(
    grad: &[f32],
    indices: &[i64],
    old: &[f32],
    out: &mut [f32],
    count: u32,
    down: u32,
    across: u32,
    shape: Sequence<u32>,
    limit: f32,
    #[comptime] kind: MaxBackwardKind,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let (height, width) = (shape[INPUT], shape[INPUT + 1]);
        let (out_height, out_width) = (shape[OUTPUT], shape[OUTPUT + 1]);
        let (cell_x, rest) = (index % across, index / across);
        let (cell_y, image) = (rest % down, rest / down);
        let kernel_height = comptime!(u32::from(kind.kernel[0]));
        let kernel_width = comptime!(u32::from(kind.kernel[1]));
        let stride_y = comptime!(u32::from(kind.stride[0]));
        let stride_x = comptime!(u32::from(kind.stride[1]));
        let rows = comptime!(kernel_height.div_ceil(stride_y));
        let columns = comptime!(kernel_width.div_ceil(stride_x));
        // Negative in the padding, which makes them larger than any image here.
        let first_y = cell_y * stride_y - shape[PADDING];
        let first_x = cell_x * stride_x - shape[PADDING + 1];

        let mut values = Sequence::<f32>::new();
        let mut places = Sequence::<u32>::new();
        #[unroll]
        for i in 0..rows {
            let y = cell_y - i;
            #[unroll]
            for j in 0..columns {
                let x = cell_x - j;
                let is_window = y < out_height && x < out_width;
                let window = (image * out_height + y) * out_width + x;
                let window = select(is_window, window, 0u32) as usize;
                // No pixel has the largest number.
                places.push(select(is_window, u32::cast_from(indices[window]), u32::MAX));
                values.push(select(is_window, grad[window], 0.0f32));
            }
        }
        #[unroll]
        for r in 0..stride_y {
            let row = first_y + r;
            #[unroll]
            for c in 0..stride_x {
                let column = first_x + c;
                if row < height && column < width {
                    let pixel = row * width + column;
                    let mut sum = 0.0f32;
                    #[unroll]
                    for i in 0..rows {
                        #[unroll]
                        for j in 0..columns {
                            let is_covered = comptime!(
                                r + i * stride_y < kernel_height && c + j * stride_x < kernel_width
                            );
                            if is_covered {
                                let k = comptime!((i * columns + j) as usize);
                                sum += select(places[k] == pixel, values[k], 0.0f32);
                            }
                        }
                    }
                    let place = image * height * width + pixel;
                    out[place as usize] = finish::<f32>(sum, old, place, limit, kind.last);
                }
            }
        }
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
fn mean_pool<F: Float>(
    input: &[F],
    out: &mut [F],
    count: u32,
    shape: Sequence<u32>,
    divisor: InputScalar,
    #[comptime] kind: MeanKind,
    #[define(F)] _f: ElemType,
) {
    let divisor = divisor.get::<F>();
    let index = ABSOLUTE_POS_X;
    if index < count {
        let (x, rest) = (index % shape[OUTPUT + 1], index / shape[OUTPUT + 1]);
        let (y, image) = (rest % shape[OUTPUT], rest / shape[OUTPUT]);
        let width = shape[INPUT + 1];
        let start = image * shape[INPUT] * width;
        let (top, bottom, height) = window(y, &shape, 0usize, kind);
        let (left, right, length) = window(x, &shape, 1usize, kind);
        let mut sum = F::from_int(0);
        for row in top..bottom {
            for column in left..right {
                sum += input[(start + row * width + column) as usize];
            }
        }
        let mut mean = F::from_int(0);
        if top < bottom && left < right {
            if kind.has_divisor {
                mean = sum / divisor;
            } else {
                mean = sum / F::cast_from(height * length);
            }
        }
        out[index as usize] = mean;
    }
}

#[cube(launch_unchecked)]
fn mean_pool_backward<F: Float>(
    grad: &[F],
    out: &mut [F],
    count: u32,
    shape: Sequence<u32>,
    divisor: InputScalar,
    #[comptime] kind: MeanKind,
    #[define(F)] _f: ElemType,
) {
    let divisor = divisor.get::<F>();
    let index = ABSOLUTE_POS_X;
    if index < count {
        let (column, rest) = (index % shape[INPUT + 1], index / shape[INPUT + 1]);
        let (row, image) = (rest % shape[INPUT], rest / shape[INPUT]);
        let width = shape[OUTPUT + 1];
        let start = image * shape[OUTPUT] * width;
        let (top, bottom) = windows_over(row, &shape, 0usize, kind);
        let (left, right) = windows_over(column, &shape, 1usize, kind);
        let mut sum = F::from_int(0);
        for y in top..bottom {
            let (_, _, height) = window(y, &shape, 0usize, kind);
            for x in left..right {
                let value = grad[(start + y * width + x) as usize];
                if kind.has_divisor {
                    sum += value / divisor;
                } else {
                    let (_, _, length) = window(x, &shape, 1usize, kind);
                    sum += value / F::cast_from(height * length);
                }
            }
        }
        out[index as usize] = sum;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MaxPool {
    elem: Elem,
    kernel: [u8; 2],
}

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
            self.kernel,
            self.elem.ty(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MaxPoolBackward(MaxBackwardKind);

impl Kernel for MaxPoolBackward {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(max_pool_backward::MaxPoolBackward::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            buffer(),
            (),
            (),
            (),
            numbers(COUNT),
            (),
            self.0,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MeanPool {
    elem: Elem,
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
                crate::command::number(self.elem.ty()),
                self.kind,
                self.elem.ty(),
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
                crate::command::number(self.elem.ty()),
                self.kind,
                self.elem.ty(),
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
    // Whether the last window ends on the image. Then all do.
    let is_inside = |dim: usize| {
        let reach = (params.kernel[dim] - 1) * params.dilation[dim];
        params.padding[dim] == 0 && (to[dim] - 1) * params.stride[dim] + reach < from[dim]
    };
    let is_small = params.kernel[0] * params.kernel[1] <= MAX_UNROLLED;
    let is_simple = is_small && is_inside(0) && is_inside(1);
    let kernel = if is_simple { params.kernel.map(|size| size as u8) } else { [0, 0] };
    let kernel = MaxPool { elem, kernel };
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(memory(0)?, start(0), u32::MAX)
        .write(memory(1)?, start(1), u32::MAX)
        .write(memory(2)?, start(2), u32::MAX)
        .u32(count);
    queue(input.device())?.push(add_shape(command, from, to, params))?;
    KnownIndices::add(params, from, metas[2].storage_offset(), memory(2)?)
}

/// Indices that the kernel for the maximum has computed, so that each of them lies in its window.
struct KnownIndices {
    memory: Mark,
    /// Where they start in it.
    start: i64,
    /// The settings of the pooling, and the height and the width of the images.
    params: Pool2dParams,
    input: [i64; 2],
}

/// The last ones. If there are more poolings between a forward and a backward pass, the gradient of the
/// first ones is only slower.
static KNOWN: Mutex<VecDeque<KnownIndices>> = Mutex::new(VecDeque::new());
const MAX_KNOWN: usize = 64;

impl KnownIndices {
    /// Call it after the command that writes them.
    fn add(params: &Pool2dParams, input: [i64; 2], start: i64, memory: &DataPtr) -> Result<()> {
        let mut all = KNOWN.lock();
        if all.len() == MAX_KNOWN {
            all.retain(|known| known.memory.is_current());
        }
        if all.len() == MAX_KNOWN {
            all.pop_front();
        }
        all.push_back(KnownIndices { memory: Mark::new(memory)?, start, params: *params, input });
        Ok(())
    }

    /// Whether these are the indices of a pooling with the same settings, and nobody has changed them.
    fn contain(params: &Pool2dParams, input: [i64; 2], indices: &Tensor) -> Result<bool> {
        let operands = KernelOperands::new([(indices, Access::Read)]);
        let locked = operands.lock()?;
        let memory = locked.guard().data_ptr(operands.meta(0).storage()?)?;
        let start = indices.storage_offset();
        Ok(KNOWN.lock().iter().any(|known| {
            (known.start, known.params, known.input) == (start, *params, input)
                && known.memory.is_on(memory)
        }))
    }
}

/// Windows with so many elements have programs of their own.
const MAX_UNROLLED: i64 = 16;
/// The largest stride for which a thread computes the gradient of all pixels up to the next window.
const MAX_STRIDE: i64 = 4;

pub(crate) fn max_pool2d_backward_kernel(
    params: &Pool2dParams,
    grad_output: &Tensor,
    indices: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    if grad_input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        max_pool2d_backward_kernel(
            params,
            &opmath::input(grad_output)?,
            indices,
            &outputs.output(grad_input)?,
        )?;
        return outputs.finish();
    }
    let Pool2dParams { kernel, stride, dilation, .. } = *params;
    let is_small = |dim: usize| kernel[dim] <= 2 * stride[dim] && stride[dim] <= MAX_STRIDE;
    let is_float = grad_input.dtype() == ScalarType::Float;
    let is_simple = is_float && dilation == [1, 1] && is_small(0) && is_small(1);
    if is_simple && KnownIndices::contain(params, image(&grad_input.meta()), indices)? {
        return max_pool2d_backward_in_cells(params, grad_output, indices, grad_input);
    }
    ops::zero_::call(grad_input)?;
    // Every image is a line, in which the indices count.
    let lines = |tensor: &Tensor| {
        let [height, width] = image(&tensor.meta());
        ops::view::call(tensor, &[tensor.numel() / (height * width), height * width])
    };
    let source = lines(grad_output)?;
    scatter_kernel(&lines(grad_input)?, 1, &lines(indices)?, Ok(&source), Update::Add)
}

fn max_pool2d_backward_in_cells(
    params: &Pool2dParams,
    grad_output: &Tensor,
    indices: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    let operands = KernelOperands::new([
        (grad_output, Access::Read),
        (indices, Access::Read),
        (grad_input, Access::Write),
    ]);
    let locked = operands.lock()?;
    let metas = [0, 1, 2].map(|arg| operands.meta(arg));
    let (input, output) = (image(metas[2]), image(metas[0]));
    check(&metas, input, output, params)?;
    let memory = |arg: usize| locked.guard().data_ptr(metas[arg].storage()?);
    let start = |arg: usize| metas[arg].storage_offset() as usize * metas[arg].itemsize();
    let cells = |dim: usize| (input[dim] + params.padding[dim] - 1) / params.stride[dim] + 1;
    let [height, width] = input;
    let count = (metas[2].numel() / (height * width) * cells(0) * cells(1)) as u32;
    let [kernel, stride] = [params.kernel, params.stride].map(|pair| pair.map(|size| size as u8));
    let kernel = MaxPoolBackward(MaxBackwardKind { kernel, stride, last: Last::Nothing });
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(memory(0)?, start(0), u32::MAX)
        .read(memory(1)?, start(1), u32::MAX)
        // The kernel does not look at this one.
        .read(memory(0)?, start(0), u32::MAX)
        .write(memory(2)?, start(2), u32::MAX)
        .f32(0.0)
        .u32(count)
        .dims(&[cells(0), cells(1)]);
    queue(grad_input.device())?.push(add_shape(command, input, output, params))
}

/// See [`super::last_step`].
pub(super) fn add_last_step(pooling: Half, step: LastStep) -> Option<Pair> {
    let MaxPoolBackward(mut kind) =
        pooling.kernel.as_any().downcast_ref::<MaxPoolBackward>()?.clone();
    kind.last = step.last;
    let &[count, down, across, height, width, ..] = pooling.words else { return None };
    if step.count != count / (down * across) * height * width {
        return None;
    }
    use Access::{Read, Write};
    use Side::{After, Before};
    Some(Pair {
        kernel: MaxPoolBackward(kind).to_shared(),
        groups: pooling.groups,
        buffers: smallvec![(Before, 0, Read), (Before, 1, Read), step.old(2), (After, 0, Write),],
        floats: smallvec![step.limit],
        longs: SmallVec::new(),
        words: SmallVec::from_slice(pooling.words),
        part: Part::ALL,
    })
}

/// Runs a kernel for means. `images` and `means` have the sizes of the input and the output of the pooling,
/// and the command writes one of them.
fn mean(averages: &Averages, images: &Tensor, means: &Tensor, is_backward: bool) -> Result<()> {
    if images.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        if is_backward {
            mean(averages, &outputs.output(images)?, &opmath::input(means)?, true)?;
        } else {
            mean(averages, &opmath::input(images)?, &outputs.output(means)?, false)?;
        }
        return outputs.finish();
    }
    let name = if is_backward { "avg_pool2d_backward" } else { "avg_pool2d" };
    let elem = Elem::real(images.dtype(), name)?;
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
    let kernel = MeanPool { elem, kind, is_backward };
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(memory(0)?, start(0), u32::MAX)
        .write(memory(1)?, start(1), u32::MAX)
        .u32(count);
    let command = add_shape(command, input, output, &params);
    let divisor = divisor.unwrap_or(1);
    let command =
        if elem == Elem::F64 { command.f64(divisor as f64) } else { command.f32(divisor as f32) };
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

/// Reduce the depth of each slab on the device and use the image kernel on
/// its remaining axes. Keep reduced precision intermediates in opmath.
pub(crate) fn average_volume(
    avg: &Averages<3>,
    src: &Tensor,
    dest: &Tensor,
    ceil: bool,
    backward: bool,
) -> Result<()> {
    use super::opmath::{self, Outputs};
    let Averages::Fixed { params, count_include_pad, divisor } = *avg else { unreachable!() };
    let mut outputs = Outputs::default();
    if !src.is_floating_point() {
        return Err(torch2rust_c10::torch_error!(
            NotImplemented,
            "avg_pool3d requires floating point input on GPU"
        ));
    }
    let (src, dest) = if src.dtype().is_reduced_floating_type() {
        (opmath::input(src)?, outputs.output(dest)?)
    } else {
        (src.shallow_clone(), dest.shallow_clone())
    };
    let (images, means) = if backward { (&dest, &src) } else { (&src, &dest) };
    let windows = avg.windows(0, images.try_size(-3)?, means.try_size(-3)?);
    let (k, s, p) = (&params.kernel[1..], &params.stride[1..], &params.padding[1..]);
    if backward {
        ops::zero_::call(images)?;
    }
    for (z, w) in windows.iter().enumerate() {
        let slab = ops::narrow::call(images, -3, w.start, w.end - w.start)?;
        let plane = ops::select::call(means, -3, z as i64)?;
        let scale = |x: Tensor| if divisor.is_none() { x.try_div_scalar(w.count) } else { Ok(x) };
        if backward {
            let shape = ops::select::call(&slab, -3, 0)?;
            let grad = ops::avg_pool2d_backward::call(
                &plane,
                &shape,
                k,
                s,
                p,
                ceil,
                count_include_pad,
                divisor,
            )?;
            ops::add_::call(&slab, &ops::unsqueeze::call(&scale(grad)?, -3)?, 1.into())?;
        } else {
            let sum = ops::sum_dim_intlist::call(&slab, Some(&[-3]), false, None)?;
            let mean = ops::avg_pool2d::call(&sum, k, s, p, ceil, count_include_pad, divisor)?;
            ops::copy_::call(&plane, &scale(mean)?, false)?;
        }
    }
    outputs.finish()
}
