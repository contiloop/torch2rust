// SPDX-License-Identifier: BSD-3-Clause

//! Convolutions with a small kernel and few channels: depthwise ones, and those of images with one channel.
//!
//! Blocks of 8 channels would be nearly empty here, so threads compute single numbers. What takes the time
//! is not the products but finding and loading the elements for them. So a thread does several things with
//! each element that it has loaded: [`convolve_runs`] computes neighbouring positions, whose pixels are
//! mostly the same, and [`weight_gradient_positions`] all elements of a kernel. The size of the kernel is
//! fixed when they are compiled, and then all loads start at once.

use super::{Shape, add_parts, before, count_of, count_parts, empty_like, push_all};
use crate::command::{AnyKernel as _, Kernel, Target, buffer};
use crate::joining::{Half, Pair, Part, Side};
use crate::native::last_step::{Last, LastStep, finish};
use crate::native::linear_algebra::{BLOCK, TILE_UNITS};
use crate::native::loops::UNITS;
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Access, Result};

/// So many neighbours in a row of the output belong to a thread.
const RUN: u32 = 4;

/// Larger kernels would need too many registers.
const MAX_PLACES: i64 = 25;

/// What is fixed when the kernel for the output is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RunsKind {
    height: u8,
    width: u8,
    /// Whether the kernel lies the other way round on the image, as for the gradient of the input.
    is_reversed: bool,
    /// Whether some elements of the kernel lie outside the image at some positions.
    has_border: bool,
    has_bias: bool,
    last: Last,
}

/// Computes channels of the output from one input channel each. `top` and `left` are the row and the column
/// of the first pixel under the kernel. With a padding they are negative, which makes them larger than any
/// image here.
#[cube(launch_unchecked)]
fn convolve_runs(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    old: &[f32],
    out: &mut [f32],
    first: u32,
    count: u32,
    groups: u32,
    outputs: u32,
    height: u32,
    width: u32,
    out_height: u32,
    out_width: u32,
    top: u32,
    left: u32,
    limit: f32,
    #[comptime] kind: RunsKind,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let kernel_height = comptime!(u32::from(kind.height));
        let kernel_width = comptime!(u32::from(kind.width));
        let places = comptime!(kernel_height * kernel_width);
        let columns = comptime!(kernel_width + RUN - 1);
        let runs = out_width.div_ceil(RUN);
        let (first_x, rest) = (index % runs * RUN, index / runs);
        let (y, channel) = (rest % out_height, first + rest / out_height);
        let (output, image) = (channel % outputs, channel / outputs);
        let output = image % groups * outputs + output;

        let mut pixels = Sequence::<f32>::new();
        #[unroll]
        for i in 0..kernel_height {
            let row = y + i + top;
            let start = (image * height + row) * width;
            #[unroll]
            for j in 0..columns {
                let column = first_x + j + left;
                // The last run of a row can be longer than the row.
                let mut is_inside = column < width;
                if kind.has_border {
                    is_inside = is_inside && row < height;
                }
                let place = select(is_inside, start + column, 0u32);
                pixels.push(select(is_inside, input[place as usize], 0.0f32));
            }
        }
        let mut factors = Sequence::<f32>::new();
        #[unroll]
        for i in 0..places {
            let place = comptime!(if kind.is_reversed { places - 1 - i } else { i });
            factors.push(weight[(output * places + place) as usize]);
        }
        let mut shift = 0.0f32;
        if kind.has_bias {
            shift = bias[output as usize];
        }
        let start = (channel * out_height + y) * out_width;
        #[unroll]
        for run in 0..RUN {
            let x = first_x + run;
            if x < out_width {
                let mut sum = shift;
                #[unroll]
                for i in 0..kernel_height {
                    #[unroll]
                    for j in 0..kernel_width {
                        let factor = factors[comptime!((i * kernel_width + j) as usize)];
                        let pixel = pixels[comptime!((i * columns + j + run) as usize)];
                        sum = fma(factor, pixel, sum);
                    }
                }
                let place = start + x;
                out[place as usize] = finish(sum, old, place, limit, kind.last);
            }
        }
    }
}

/// What is fixed when the kernel for the gradient of the weight is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PositionsKind {
    height: u8,
    width: u8,
    /// Whether some elements of the kernel lie outside the image at some positions.
    has_border: bool,
    /// Whether the groups for the first input also add up the gradient itself, which gives the gradient of
    /// the bias.
    has_bias: bool,
}

/// Adds up the products of the gradient and the pixels for all elements of a kernel. A group has a pair of an
/// output and an input, and one of the parts of the positions, which are counted through all images. Each
/// part writes a weight of its own, and after it a bias if there is one.
#[cube(launch_unchecked)]
fn weight_gradient_positions(
    grad: &[f32],
    input: &[f32],
    out: &mut [f32],
    images: u32,
    parts: u32,
    part_size: u32,
    weights: u32,
    groups: u32,
    outputs: u32,
    inputs: u32,
    height: u32,
    width: u32,
    out_height: u32,
    out_width: u32,
    stride_y: u32,
    stride_x: u32,
    dilation_y: u32,
    dilation_x: u32,
    top: u32,
    left: u32,
    #[comptime] kind: PositionsKind,
) {
    let kernel_height = comptime!(u32::from(kind.height));
    let kernel_width = comptime!(u32::from(kind.width));
    let places = comptime!(kernel_height * kernel_width);
    let (channel, rest) = (CUBE_POS_X % inputs, CUBE_POS_X / inputs);
    let (output, group) = (rest % outputs, rest / outputs);

    // The threads of a group have neighbouring positions, and then the next ones.
    let count = images * out_height * out_width;
    let steps = count.div_ceil(TILE_UNITS);
    let part = CUBE_POS_Y;
    let first = steps / parts * part + clamp_max(steps % parts, part);
    let mut own_steps = steps / parts;
    if part < steps % parts {
        own_steps += 1u32;
    }
    let mut position = first * TILE_UNITS + UNIT_POS_PLANE;
    let mut x = position % out_width;
    let mut y = position / out_width % out_height;
    let mut image = position / out_width / out_height;
    // How far the next position is, so that no more divisions are necessary.
    let step_x = TILE_UNITS % out_width;
    let step_y = TILE_UNITS / out_width % out_height;
    let step_image = TILE_UNITS / out_width / out_height;

    let mut sums = Array::<f32>::new(places as usize);
    #[unroll]
    for i in 0..places {
        sums[i as usize] = 0.0f32;
    }
    let mut total = 0.0f32;
    for _ in 0..own_steps {
        if position < count {
            let own_image = image * groups + group;
            let grad_start = (own_image * outputs + output) * out_height;
            let value = grad[((grad_start + y) * out_width + x) as usize];
            total += value;
            #[unroll]
            for i in 0..kernel_height {
                let row = y * stride_y + i * dilation_y + top;
                let start = ((own_image * inputs + channel) * height + row) * width;
                #[unroll]
                for j in 0..kernel_width {
                    let column = x * stride_x + j * dilation_x + left;
                    let k = comptime!((i * kernel_width + j) as usize);
                    if kind.has_border {
                        let is_inside = row < height && column < width;
                        let place = select(is_inside, start + column, 0u32);
                        let pixel = select(is_inside, input[place as usize], 0.0f32);
                        sums[k] = fma(value, pixel, sums[k]);
                    } else {
                        sums[k] = fma(value, input[(start + column) as usize], sums[k]);
                    }
                }
            }
        }
        position += TILE_UNITS;
        x += step_x;
        y += step_y;
        image += step_image;
        if x >= out_width {
            x -= out_width;
            y += 1u32;
        }
        if y >= out_height {
            y -= out_height;
            image += 1u32;
        }
    }
    let start = part * part_size + CUBE_POS_X * places;
    #[unroll]
    for i in 0..places {
        let sum = plane_sum(sums[i as usize]);
        if UNIT_POS_PLANE == i {
            out[(start + i) as usize] = sum;
        }
    }
    if kind.has_bias && channel == 0 {
        let total = plane_sum(total);
        if UNIT_POS_PLANE == 0 {
            out[(part * part_size + weights + group * outputs + output) as usize] = total;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Runs(RunsKind);

impl Kernel for Runs {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(convolve_runs::ConvolveRuns::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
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
            (),
            (),
            (),
            (),
            (),
            (),
            self.0,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Positions(PositionsKind);

impl Kernel for Positions {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(weight_gradient_positions::WeightGradientPositions::new(
            target.settings([TILE_UNITS, 1, 1]),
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
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            self.0,
        ))
    }
}

/// Whether [`convolve`] can compute a convolution.
pub(super) fn fits(shape: &Shape) -> bool {
    let is_plain = shape.stride == [1, 1] && shape.dilation == [1, 1];
    is_plain && shape.inputs == 1 && shape.places() <= MAX_PLACES
}

/// `out = weight * input + bias`, or its gradient if the shape is transposed.
pub(super) fn convolve(
    shape: &Shape,
    is_transposed: bool,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    let ([height, width], [out_height, out_width]) = (shape.input, shape.output);
    let [kernel_height, kernel_width] = shape.kernel;
    // The kernel of a gradient reaches over the borders by what the padding leaves of it.
    let padding = [0, 1].map(|dim| {
        let padding = shape.padding[dim];
        if is_transposed { shape.kernel[dim] - 1 - padding } else { padding }
    });
    let kernel = Runs(RunsKind {
        height: kernel_height as u8,
        width: kernel_width as u8,
        is_reversed: is_transposed,
        has_border: padding != [0, 0],
        has_bias: bias.is_some(),
        last: Last::Nothing,
    });
    let channels = shape.images * shape.outputs;
    let threads = count_of(out_width, RUN.into()) * out_height;
    // So many commands that the screen can be drawn in between.
    let most = (MAX_THREADS / threads).max(1);
    for first in (0..channels).step_by(most as usize) {
        let count = most.min(channels - first) * threads;
        let numbers = [
            first,
            count,
            shape.groups,
            shape.outputs,
            height,
            width,
            out_height,
            out_width,
            before(padding[0]),
            before(padding[1]),
        ];
        // Without a bias, the kernel does not look at the buffer, nor at the one after it.
        let inputs = [input, weight, bias.unwrap_or(weight), weight];
        let groups = [count_of(count, UNITS.into()), 1, 1];
        push_all(&kernel, groups, &inputs, &[out], Some(0.0), &numbers)?;
    }
    Ok(())
}

/// The threads of a command.
const MAX_THREADS: i64 = 1 << 28;

/// See [`crate::native::last_step`].
pub(super) fn add_last_step(convolution: Half, step: LastStep) -> Option<Pair> {
    let Runs(mut kind) = convolution.kernel.as_any().downcast_ref::<Runs>()?.clone();
    kind.last = step.last;
    let &[first, count, _, _, _, _, out_height, out_width, ..] = convolution.words else {
        return None;
    };
    let (area, threads) = (out_height * out_width, out_width.div_ceil(RUN) * out_height);
    if !step.count.is_multiple_of(area) {
        return None;
    }
    use Access::{Read, Write};
    use Side::{After, Before};
    let is_old = step.last == Last::ThresholdBackward;
    Some(Pair {
        kernel: Runs(kind).to_shared(),
        groups: convolution.groups,
        buffers: smallvec![
            (Before, 0, Read),
            (Before, 1, Read),
            (Before, 2, Read),
            if is_old { (After, 1, Read) } else { (Before, 3, Read) },
            (After, 0, Write),
        ],
        floats: smallvec![step.limit],
        longs: SmallVec::new(),
        words: SmallVec::from_slice(convolution.words),
        part: Part { first, end: first + count / threads, all: step.count / area },
    })
}

/// With more pairs of an input and an output, products of blocks are faster if the outputs fill one.
const MAX_PAIRS: i64 = 96;

/// Whether [`weight_gradient`] can compute the gradient of a weight, and is the fastest way to do so.
pub(super) fn fits_weight(shape: &Shape) -> bool {
    let has_few = shape.outputs < BLOCK.into() || shape.inputs * shape.outputs <= MAX_PAIRS;
    shape.places() <= MAX_PLACES && has_few
}

/// The gradients of the weight and the bias.
pub(super) fn weight_gradient(
    shape: &Shape,
    grad: &Tensor,
    input: &Tensor,
    out: &Tensor,
    bias: Option<&Tensor>,
) -> Result<()> {
    let Shape { inputs, outputs, groups, .. } = *shape;
    let ([height, width], [out_height, out_width]) = (shape.input, shape.output);
    let ([stride_y, stride_x], [dilation_y, dilation_x]) = (shape.stride, shape.dilation);
    let pairs = groups * outputs * inputs;
    let images = shape.images / groups;
    let steps = count_of(images * shape.positions(), TILE_UNITS.into());
    let parts = count_parts(shape, pairs, BUSY_GROUPS, steps);
    let (weights, has_bias) = (shape.weights(), bias.is_some());
    let part_size = weights + if has_bias { groups * outputs } else { 0 };
    let is_direct = parts == 1 && !has_bias;
    let sums = if is_direct { out.shallow_clone() } else { empty_like(out, &[parts, part_size])? };

    let [kernel_height, kernel_width] = shape.kernel.map(|size| size as u8);
    let kernel = Positions(PositionsKind {
        height: kernel_height,
        width: kernel_width,
        has_border: shape.padding != [0, 0],
        has_bias,
    });
    let numbers = [
        images,
        parts,
        part_size,
        weights,
        groups,
        outputs,
        inputs,
        height,
        width,
        out_height,
        out_width,
        stride_y,
        stride_x,
        dilation_y,
        dilation_x,
        before(shape.padding[0]),
        before(shape.padding[1]),
    ];
    push_all(&kernel, [pairs, parts, 1], &[grad, input], &[&sums], None, &numbers)?;
    if is_direct {
        return Ok(());
    }
    add_parts(&ops::narrow::call(&sums, 1, 0, weights)?, out)?;
    match bias {
        Some(bias) => add_parts(&ops::narrow::call(&sums, 1, weights, part_size - weights)?, bias),
        None => Ok(()),
    }
}

/// The groups that keep a GPU busy.
const BUSY_GROUPS: i64 = 512;
