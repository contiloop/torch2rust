// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Convolution.mm (missing: 3d and transposed convolutions)
//   replaced aten/src/ATen/native/cuda/ConvolutionMM2d.cu
//   replaced aten/src/ATen/native/cuda/DepthwiseConv2d.cu
//   partial aten/src/ATen/native/cuda/NaiveDilatedConvolution.cu (missing: 3d convolutions)

//! Convolutions of images and their gradients.
//!
//! For one image, a convolution is a product of matrices. The weight has a row for each output channel and
//! a column for each place under the kernel (an input channel, a row and a column of the kernel). The other
//! matrix has these places as its rows, and a column for each position of the kernel on the image. It would
//! need much memory, so the kernels here find each pixel in the image instead.
//!
//! The gradient of the input is a convolution of the gradient of the output, in which the channels of the
//! weight trade places ([`Shape::transpose`]). The gradient of the weight is the product of the gradient
//! and the pixels, summed over all positions and images.
//!
//! Each has several kernels:
//!
//! - [`winograd`] has the fastest for kernels of 3x3, which need a quarter of the multiplications there.
//! - [`few_channels`] has those for a small kernel and one input for each output, as in depthwise
//!   convolutions.
//! - [`Tile`] and [`GradTile`] multiply blocks of 8x8 elements at once (*cooperative matrices*). A plane of
//!   32 threads computes up to 4x4 blocks. A block has 8 neighbouring positions in a row of the image on one
//!   side and 8 channels on the other, so blocks go from the memory of the image straight to registers.
//! - [`Each`] and [`GradEach`] compute single elements. They are for everything else, and for devices without
//!   such blocks.
//!
//! For [`Tile`] there has to be a pixel for every element of a block. Unless that is so already, another
//! kernel first writes images that have zeros where pixels are missing ([`Prepare`]).
//!
//! With groups, every group of an image is an image of its own.

#[path = "FewChannels.rs"]
mod few_channels;
#[path = "Winograd.rs"]
mod winograd;

use super::elem::Elem;
use super::last_step::{Last, LastStep, finish};
use super::linear_algebra::{BLOCK, Block, TILE_UNITS, load_block};
use super::loops::UNITS;
use crate::command::{AnyKernel as _, Command, Kernel, MAX_GROUPS, Target, buffer, numbers};
use crate::joining::{Half, Pair, Part, Side};
use crate::stream::queue;
use cubecl::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::native::convolution::{Conv2dParams, ConvolutionGrads};
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::cpu_caching_allocator::size_class;
use torch2rust_c10::{Access, Result, TensorMeta, torch_check};

/// The sizes of a convolution, all of which are at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shape {
    /// Images times groups.
    images: i64,
    groups: i64,
    /// Channels of a group, before and after.
    inputs: i64,
    outputs: i64,
    input: [i64; 2],
    output: [i64; 2],
    kernel: [i64; 2],
    stride: [i64; 2],
    padding: [i64; 2],
    dilation: [i64; 2],
    /// The distances in the weight to the next output and input.
    output_step: i64,
    input_step: i64,
}

impl Shape {
    fn new(params: &Conv2dParams, input: &Tensor, weight: &Tensor, output: &Tensor) -> Shape {
        let (input, weight, output) = (input.sizes(), weight.sizes(), output.sizes());
        let places = weight[2] * weight[3];
        Shape {
            images: input[0] * params.groups,
            groups: params.groups,
            inputs: weight[1],
            outputs: weight[0] / params.groups,
            input: [input[2], input[3]],
            output: [output[2], output[3]],
            kernel: [weight[2], weight[3]],
            stride: params.stride,
            padding: params.padding,
            dilation: params.dilation,
            output_step: weight[1] * places,
            input_step: places,
        }
    }

    /// The convolution that computes the gradient of the input from that of the output. Its kernel moves
    /// the other way round.
    fn transpose(self) -> Shape {
        Shape {
            inputs: self.outputs,
            outputs: self.inputs,
            input: self.output,
            output: self.input,
            output_step: self.input_step,
            input_step: self.output_step,
            ..self
        }
    }

    fn places(&self) -> i64 {
        self.kernel[0] * self.kernel[1]
    }

    fn pixels(&self) -> i64 {
        self.input[0] * self.input[1]
    }

    fn positions(&self) -> i64 {
        self.output[0] * self.output[1]
    }

    /// The numbers of the weight.
    fn weights(&self) -> i64 {
        self.groups * self.outputs * self.inputs * self.places()
    }

    /// The multiplications for one image.
    fn work(&self) -> i64 {
        self.outputs * self.positions() * self.inputs * self.places()
    }

    /// Checks that the places of all elements fit the 32 bits that the kernels use for them, those next to
    /// the image included.
    fn check(&self) -> Result<()> {
        let elements = [
            self.images * self.inputs * self.pixels(),
            self.images * self.outputs * self.positions(),
            self.weights(),
        ];
        let reach = |dim: usize| {
            self.input[dim].max(self.output[dim]) * self.stride[dim]
                + self.kernel[dim] * self.dilation[dim]
                + self.padding[dim]
        };
        torch_check!(
            elements.into_iter().all(|count| count <= u32::MAX.into())
                && reach(0).max(reach(1)) <= i32::MAX.into(),
            "a convolution is too large for the GPU"
        );
        Ok(())
    }

    /// The numbers in the order of [`geometry`].
    fn numbers(&self) -> [i64; COUNT] {
        let [height, width] = self.input;
        let [out_height, out_width] = self.output;
        let ([kernel_height, kernel_width], [stride_y, stride_x]) = (self.kernel, self.stride);
        let ([padding_y, padding_x], [dilation_y, dilation_x]) = (self.padding, self.dilation);
        [
            self.groups,
            self.inputs,
            self.outputs,
            height,
            width,
            out_height,
            out_width,
            kernel_height,
            kernel_width,
            stride_y,
            stride_x,
            padding_y,
            padding_x,
            dilation_y,
            dilation_x,
        ]
    }
}

/// The order of the numbers of a [`Shape`].
mod geometry {
    pub const GROUPS: usize = 0;
    pub const INPUTS: usize = 1;
    pub const OUTPUTS: usize = 2;
    pub const INPUT_HEIGHT: usize = 3;
    pub const INPUT_WIDTH: usize = 4;
    pub const OUTPUT_HEIGHT: usize = 5;
    pub const OUTPUT_WIDTH: usize = 6;
    pub const KERNEL_HEIGHT: usize = 7;
    pub const KERNEL_WIDTH: usize = 8;
    pub const STRIDE: usize = 9;
    pub const PADDING: usize = 11;
    pub const DILATION: usize = 13;
    pub const COUNT: usize = 15;
}
use geometry::*;

/// The pixel under an element of the kernel at a position, along the height (`dim` 0) or the width (1),
/// and whether there is one. With `is_transposed`, positions are pixels of the original input, and pixels
/// are positions of its output, of which only every `stride`-th exists.
#[cube]
fn pixel_under(
    position: u32,
    element: u32,
    shape: &Sequence<u32>,
    #[comptime] dim: usize,
    #[comptime] is_transposed: bool,
    #[comptime] has_stride: bool,
) -> (bool, u32) {
    let shift = element * shape[DILATION + dim];
    if is_transposed {
        pixel_before(position + shape[PADDING + dim], shift, shape, dim, has_stride)
    } else {
        let place = position * shape[STRIDE + dim] + shift;
        let pixel = place - shape[PADDING + dim];
        (place >= shape[PADDING + dim] && pixel < shape[INPUT_HEIGHT + dim], pixel)
    }
}

/// The pixel whose number times `stride` is `place - shift`, and whether there is one. Divisions are slow,
/// so `has_stride` says whether one is necessary.
#[cube]
fn pixel_before(
    place: u32,
    shift: u32,
    shape: &Sequence<u32>,
    #[comptime] dim: usize,
    #[comptime] has_stride: bool,
) -> (bool, u32) {
    let distance = place - shift;
    if has_stride {
        let pixel = distance / shape[STRIDE + dim];
        let is_one = pixel * shape[STRIDE + dim] == distance;
        (place >= shift && is_one && pixel < shape[INPUT_HEIGHT + dim], pixel)
    } else {
        (place >= shift && distance < shape[INPUT_HEIGHT + dim], distance)
    }
}

/// What is fixed when the kernel for tiles is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TileKind {
    /// The blocks of a tile: of outputs, and of positions.
    rows: u8,
    columns: u8,
    has_bias: bool,
    /// Whether neighbouring positions are more than one pixel apart in a row.
    has_stride: bool,
    last: Last,
}

/// The order of the numbers that the kernel for tiles gets ([`Tiling`]).
mod tiling {
    pub const GROUPS: usize = 0;
    pub const INPUT_BLOCKS: usize = 1;
    pub const OUTPUTS: usize = 2;
    pub const OUTPUT_HEIGHT: usize = 3;
    pub const OUTPUT_WIDTH: usize = 4;
    pub const KERNEL_HEIGHT: usize = 5;
    pub const KERNEL_WIDTH: usize = 6;
    /// The height and the width of the images.
    pub const HEIGHT: usize = 7;
    pub const WIDTH: usize = 8;
    /// The elements between the pixels for neighbours in a column of the output, and of the kernel.
    pub const POSITION_ROW: usize = 9;
    pub const KERNEL_ROW: usize = 10;
    pub const STRIDE: usize = 11;
    pub const DILATION: usize = 12;
    pub const PHASE: usize = 13;
    pub const COUNT: usize = 14;
}

/// `weight` was made by [`pack`]. Each channel of `input` has a row for each row of the image, and in it the
/// pixels at the columns `0, stride, 2 * stride, ...`, then those at `1, stride + 1, ...` and so on, each of
/// these phases with `PHASE` elements. So neighbouring positions always have neighbouring pixels.
#[cube(launch_unchecked)]
fn convolve_tile(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    old: &[f32],
    out: &mut [f32],
    first_image: u32,
    shape: Sequence<u32>,
    limit: f32,
    #[comptime] kind: TileKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let lanes = comptime!(kind.rows as u32 * BLOCK);
    let (input_blocks, outputs) = (shape[tiling::INPUT_BLOCKS], shape[tiling::OUTPUTS]);
    let (out_height, out_width) = (shape[tiling::OUTPUT_HEIGHT], shape[tiling::OUTPUT_WIDTH]);
    let in_area = shape[tiling::HEIGHT] * shape[tiling::WIDTH];
    let out_area = out_height * out_width;

    let image = first_image + CUBE_POS_Z;
    let group = image % shape[tiling::GROUPS];
    let first_output = CUBE_POS_Y * lanes;
    let tile = group * outputs.div_ceil(lanes) + CUBE_POS_Y;
    let step = BLOCK * lanes;
    let places = shape[tiling::KERNEL_HEIGHT] * shape[tiling::KERNEL_WIDTH];
    let mut weight_start = tile * places * input_blocks * step;
    let out_start = (image * outputs + first_output) * out_area;

    // The first position of each block. The last block of a row starts earlier, so that it ends with the
    // row, and leaves out what its neighbour writes from `own` on. A tile without enough blocks computes the
    // last one again.
    let width_blocks = out_width.div_ceil(BLOCK);
    let mut starts = Sequence::<u32>::new();
    let mut owns = Sequence::<u32>::new();
    let mut xs = Sequence::<u32>::new();
    let mut outs = Sequence::<u32>::new();
    #[unroll]
    for j in 0..columns {
        let block = CUBE_POS_X * comptime!(kind.columns as u32) + comptime!(j as u32);
        let block = clamp_max(block, out_height * width_blocks - 1);
        let (y, own) = (block / width_blocks, (block % width_blocks) * BLOCK);
        let x = clamp_max(own, clamp_min(out_width, BLOCK) - BLOCK);
        starts.push(image * input_blocks * BLOCK * in_area + y * shape[tiling::POSITION_ROW] + x);
        owns.push(own);
        xs.push(x);
        outs.push(out_start + y * out_width + x);
    }

    let mut collected = Shared::<[f32]>::new_slice(comptime!((BLOCK * BLOCK) as usize));
    let mut sums = Sequence::<Block>::new();
    #[unroll]
    for i in 0..rows {
        if kind.has_bias {
            sync_plane();
            #[unroll]
            for part in 0..comptime!(BLOCK * BLOCK / TILE_UNITS) {
                let place = UNIT_POS_PLANE + part * TILE_UNITS;
                let output = first_output + comptime!(i as u32 * BLOCK) + place / BLOCK;
                let mut value = 0.0f32;
                if output < outputs {
                    value = bias[(group * outputs + output) as usize];
                }
                collected[place as usize] = value;
            }
            sync_plane();
        }
        #[unroll]
        for _ in 0..columns {
            if kind.has_bias {
                sums.push(load_block(&collected, 0u32, BLOCK, MatrixIdent::Accumulator, false));
            } else {
                sums.push(Block::from_value(
                    MatrixIdent::Accumulator,
                    8usize,
                    8usize,
                    8usize,
                    MatrixLayout::RowMajor,
                    0.0f32,
                ));
            }
        }
    }

    // Neighbours in a row of the kernel come one after the other, because they read the same cache lines.
    for block in 0..input_blocks {
        for kernel_y in 0..shape[tiling::KERNEL_HEIGHT] {
            let row = block * BLOCK * in_area + kernel_y * shape[tiling::KERNEL_ROW];
            for kernel_x in 0..shape[tiling::KERNEL_WIDTH] {
                let mut weights = Sequence::<Block>::new();
                #[unroll]
                for i in 0..rows {
                    let start = weight_start + comptime!(i as u32 * BLOCK * BLOCK);
                    weights.push(load_block(weight, start, BLOCK, MatrixIdent::A, false));
                }
                weight_start += step;
                let mut place = kernel_x * shape[tiling::DILATION];
                if kind.has_stride {
                    let stride = shape[tiling::STRIDE];
                    place = (place % stride) * shape[tiling::PHASE] + place / stride;
                }
                place += row;
                #[unroll]
                for j in 0..columns {
                    let start = starts[j] + place;
                    let pixels = load_block(input, start, in_area, MatrixIdent::B, false);
                    #[unroll]
                    for i in 0..rows {
                        let sum = &sums[comptime!(i * columns + j)];
                        cmma::execute(&weights[i], &pixels, sum, sum);
                    }
                }
            }
        }
    }

    #[unroll]
    for i in 0..rows {
        let first = comptime!(i as u32 * BLOCK);
        #[unroll]
        for j in 0..columns {
            let sum = &sums[comptime!(i * columns + j)];
            let start = outs[j] + first * out_area;
            let is_whole = owns[j] + BLOCK <= out_width && first_output + first + BLOCK <= outputs;
            if comptime!(kind.last == Last::Nothing) && is_whole {
                let end = out.len();
                cmma::store(&mut out[start as usize..end], sum, out_area, MatrixLayout::RowMajor);
            } else {
                sync_plane();
                cmma::store(&mut collected[..], sum, BLOCK, MatrixLayout::RowMajor);
                sync_plane();
                #[unroll]
                for part in 0..comptime!(BLOCK * BLOCK / TILE_UNITS) {
                    let place = UNIT_POS_PLANE + part * TILE_UNITS;
                    let (output, lane) = (place / BLOCK, place % BLOCK);
                    let x = xs[j] + lane;
                    let is_own = x >= owns[j] && x < out_width;
                    if is_own && first_output + first + output < outputs {
                        let value = collected[place as usize];
                        let place = start + output * out_area + lane;
                        out[place as usize] = finish::<f32>(value, old, place, limit, kind.last);
                    }
                }
            }
        }
    }
}

/// Copies a weight so that a tile reads neighbours. For each tile of outputs, each block of inputs and each
/// element of the kernel, there are the outputs of the tile, and for each of them the 8 inputs. What the
/// weight does not have is 0.
#[cube(launch_unchecked)]
fn pack(
    weight: &[f32],
    out: &mut [f32],
    count: u32,
    lanes: u32,
    group_step: u32,
    inputs: u32,
    outputs: u32,
    places: u32,
    output_step: u32,
    input_step: u32,
    #[comptime] is_reversed: bool,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let blocks = inputs.div_ceil(BLOCK);
        let tiles = outputs.div_ceil(lanes);
        let (lane, rest) = (index % BLOCK, index / BLOCK);
        let (row, rest) = (rest % lanes, rest / lanes);
        let (place, rest) = (rest % places, rest / places);
        let input = (rest % blocks) * BLOCK + lane;
        let rest = rest / blocks;
        let (tile, group) = (rest % tiles, rest / tiles);
        let output = tile * lanes + row;
        let place = if is_reversed { places - 1 - place } else { place };
        let mut value = 0.0f32;
        if input < inputs && output < outputs {
            let start = group * group_step + place;
            value = weight[(start + output * output_step + input * input_step) as usize];
        }
        out[index as usize] = value;
    }
}

/// How [`prepare`] fills an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Preparation {
    /// The pixels with the padding around them, in the phases that [`convolve_tile`] describes.
    Pad,
    /// The gradient of an output with zeros between its elements and around them, on which the reversed
    /// kernel moves by one pixel at a time.
    Spread,
    /// A channel for each input and each element of the kernel, with a pixel for each position (`im2col`).
    /// Few inputs then fill whole blocks.
    Unfold,
}

/// The channel, the row and the column of the pixel for an element of an image that [`prepare`] writes, and
/// whether there is one.
#[cube]
fn pixel_for(
    channel: u32,
    row: u32,
    column: u32,
    phase: u32,
    shape: &Sequence<u32>,
    #[comptime] preparation: Preparation,
    #[comptime] has_stride: bool,
) -> (bool, u32, u32, u32) {
    let (kernel_height, kernel_width) = (shape[KERNEL_HEIGHT], shape[KERNEL_WIDTH]);
    if comptime!(preparation == Preparation::Unfold) {
        let places = kernel_height * kernel_width;
        let place = channel % places;
        let (is_row, y) = pixel_under(row, place / kernel_width, shape, 0usize, false, true);
        let (is_column, x) = pixel_under(column, place % kernel_width, shape, 1usize, false, true);
        (is_row && is_column && column < shape[OUTPUT_WIDTH], channel / places, y, x)
    } else if comptime!(preparation == Preparation::Spread) {
        // For the first position, the last element of the kernel lies over the first one of this image.
        let up = (kernel_height - 1) * shape[DILATION];
        let left = (kernel_width - 1) * shape[DILATION + 1];
        let (is_row, y) = pixel_before(row + shape[PADDING], up, shape, 0usize, has_stride);
        let (is_column, x) =
            pixel_before(column + shape[PADDING + 1], left, shape, 1usize, has_stride);
        (is_row && is_column, channel, y, x)
    } else {
        let mut column = column;
        if has_stride {
            column = (column % phase) * shape[STRIDE + 1] + column / phase;
        }
        let (y, x) = (row - shape[PADDING], column - shape[PADDING + 1]);
        let is_row = row >= shape[PADDING] && y < shape[INPUT_HEIGHT];
        let is_column = column >= shape[PADDING + 1] && x < shape[INPUT_WIDTH];
        (is_row && is_column, channel, y, x)
    }
}

/// The columns and the rows of an image that belong to a group of threads.
const IMAGE_UNITS: [u32; 2] = [32, 8];

/// Writes images with the sizes `channels`, `height` and `width`. A group has some columns and rows of a
/// channel, so that few divisions are necessary.
#[cube(launch_unchecked)]
fn prepare(
    input: &[f32],
    out: &mut [f32],
    channels: u32,
    height: u32,
    width: u32,
    phase: u32,
    shape: Sequence<u32>,
    #[comptime] preparation: Preparation,
    #[comptime] has_stride: bool,
) {
    let column = CUBE_POS_X * comptime!(IMAGE_UNITS[0]) + UNIT_POS_X;
    let row = CUBE_POS_Y * comptime!(IMAGE_UNITS[1]) + UNIT_POS_Y;
    if column < width && row < height {
        let (channel, image) = (CUBE_POS_Z % channels, CUBE_POS_Z / channels);
        let (is_inside, channel, y, x) =
            pixel_for(channel, row, column, phase, &shape, preparation, has_stride);
        let mut value = 0.0f32;
        if is_inside && channel < shape[INPUTS] {
            let row = (image * shape[INPUTS] + channel) * shape[INPUT_HEIGHT] + y;
            value = input[(row * shape[INPUT_WIDTH] + x) as usize];
        }
        out[((CUBE_POS_Z * height + row) * width + column) as usize] = value;
    }
}

/// Computes one element of the output with each thread. A group has some columns and rows of a channel.
#[cube(launch_unchecked)]
fn convolve_each<F: Float>(
    input: &[F],
    weight: &[F],
    bias: &[F],
    old: &[F],
    out: &mut [F],
    first: u32,
    output_step: u32,
    input_step: u32,
    shape: Sequence<u32>,
    limit: f32,
    #[comptime] kind: EachKind,
    #[define(F)] _f: ElemType,
) {
    let x = CUBE_POS_X * comptime!(IMAGE_UNITS[0]) + UNIT_POS_X;
    let y = CUBE_POS_Y * comptime!(IMAGE_UNITS[1]) + UNIT_POS_Y;
    let (out_height, out_width) = (shape[OUTPUT_HEIGHT], shape[OUTPUT_WIDTH]);
    if x < out_width && y < out_height {
        let (inputs, outputs) = (shape[INPUTS], shape[OUTPUTS]);
        let (in_height, in_width) = (shape[INPUT_HEIGHT], shape[INPUT_WIDTH]);
        let channel = first + CUBE_POS_Z;
        let (output, image) = (channel % outputs, channel / outputs);
        let group = image % shape[GROUPS];
        let places = shape[KERNEL_HEIGHT] * shape[KERNEL_WIDTH];
        let weight_start = group * inputs * outputs * places + output * output_step;
        let input_start = image * inputs * in_height * in_width;

        let mut sum = F::from_int(0);
        if kind.has_bias {
            sum = bias[(group * outputs + output) as usize];
        }
        if comptime!(kind.kernel[0] > 0) {
            // Every load is known in advance, so the GPU does not wait for one after the other. Where there
            // is no pixel, any other element stands in and does not count.
            #[unroll]
            for kernel_y in 0..comptime!(u32::from(kind.kernel[0])) {
                let (is_row, row) =
                    pixel_under(y, kernel_y, &shape, 0usize, kind.is_transposed, kind.has_stride);
                #[unroll]
                for kernel_x in 0..comptime!(u32::from(kind.kernel[1])) {
                    let (is_inside, column) = pixel_under(
                        x,
                        kernel_x,
                        &shape,
                        1usize,
                        kind.is_transposed,
                        kind.has_stride,
                    );
                    let place = select(is_row && is_inside, row * in_width + column, 0u32);
                    let pixel = input[(input_start + place) as usize];
                    let factor =
                        weight_start + comptime!(kernel_y * u32::from(kind.kernel[1]) + kernel_x);
                    let factor = weight[factor as usize];
                    sum = select(is_row && is_inside, fma(factor, pixel, sum), sum);
                }
            }
        } else {
            for kernel_y in 0..shape[KERNEL_HEIGHT] {
                let (is_row, row) =
                    pixel_under(y, kernel_y, &shape, 0usize, kind.is_transposed, kind.has_stride);
                if is_row {
                    for kernel_x in 0..shape[KERNEL_WIDTH] {
                        let (is_inside, column) = pixel_under(
                            x,
                            kernel_x,
                            &shape,
                            1usize,
                            kind.is_transposed,
                            kind.has_stride,
                        );
                        if is_inside {
                            let mut from = input_start + row * in_width + column;
                            let mut factor =
                                weight_start + kernel_y * shape[KERNEL_WIDTH] + kernel_x;
                            for _ in 0..inputs {
                                sum = fma(weight[factor as usize], input[from as usize], sum);
                                from += in_height * in_width;
                                factor += input_step;
                            }
                        }
                    }
                }
            }
        }
        let place = (channel * out_height + y) * out_width + x;
        out[place as usize] = finish::<F>(sum, old, place, limit, kind.last);
    }
}

/// What is fixed when the kernel for elements is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct EachKind {
    /// The kernel, if it is small and there is a single input for each output. Otherwise 0.
    kernel: [u8; 2],
    is_transposed: bool,
    has_bias: bool,
    has_stride: bool,
    last: Last,
}

/// What is fixed when the kernel for tiles of the gradient is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GradTileKind {
    /// The blocks of a tile: of outputs, and of inputs.
    rows: u8,
    columns: u8,
    has_stride: bool,
    /// Whether the first tiles also add up the gradient itself, which gives the gradient of the bias.
    has_bias: bool,
}

/// Adds the products of all pairs of a block of the gradient and a block of pixels to the tile. Both have 8
/// neighbouring positions in a line, and `grad_line` and `pixel_line` lead to the next channel.
#[cube]
fn add_products(
    grad: &[f32],
    grad_start: u32,
    grad_line: u32,
    pixels: &[f32],
    pixel_start: u32,
    pixel_line: u32,
    sums: &Sequence<Block>,
    totals: &Sequence<Block>,
    is_first: bool,
    #[comptime] kind: GradTileKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let mut grads = Sequence::<Block>::new();
    #[unroll]
    for i in 0..rows {
        let start = grad_start + comptime!(i as u32 * BLOCK) * grad_line;
        grads.push(load_block(grad, start, grad_line, MatrixIdent::A, false));
    }
    #[unroll]
    for j in 0..columns {
        let start = pixel_start + comptime!(j as u32 * BLOCK) * pixel_line;
        let pixels = load_block(pixels, start, pixel_line, MatrixIdent::B, true);
        #[unroll]
        for i in 0..rows {
            let sum = &sums[comptime!(i * columns + j)];
            cmma::execute(&grads[i], &pixels, sum, sum);
        }
    }
    if comptime!(kind.has_bias) && is_first {
        let ones = Block::from_value(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
            1.0f32,
        );
        #[unroll]
        for i in 0..rows {
            cmma::execute(&grads[i], &ones, &totals[i], &totals[i]);
        }
    }
}

/// Adds up the products of the gradient of the output and the pixels for a tile of the weight: some outputs
/// and inputs for one element of the kernel. `input` and `shape` are those of [`convolve_tile`]. A step has 8
/// positions of the output that are neighbours in memory. If they are in two rows, or behind the last one,
/// the threads collect the block in threadgroup memory.
///
/// Several groups can share a tile. Each has some of the steps, and writes a weight of its own. With a bias, an
/// element for each output of all groups comes after it.
#[cube(launch_unchecked)]
fn weight_gradient_tile(
    grad: &[f32],
    input: &[f32],
    out: &mut [f32],
    images: u32,
    parts: u32,
    part_size: u32,
    weights: u32,
    inputs: u32,
    shape: Sequence<u32>,
    #[comptime] kind: GradTileKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let tile_rows = comptime!(kind.rows as u32 * BLOCK);
    let tile_columns = comptime!(kind.columns as u32 * BLOCK);
    let (groups, outputs) = (shape[tiling::GROUPS], shape[tiling::OUTPUTS]);
    let out_width = shape[tiling::OUTPUT_WIDTH];
    let in_area = shape[tiling::HEIGHT] * shape[tiling::WIDTH];
    let out_area = shape[tiling::OUTPUT_HEIGHT] * out_width;
    let places = shape[tiling::KERNEL_HEIGHT] * shape[tiling::KERNEL_WIDTH];

    let place = CUBE_POS_X % places;
    let rest = CUBE_POS_X / places;
    let input_blocks = shape[tiling::INPUT_BLOCKS];
    let column_tiles = input_blocks.div_ceil(comptime!(kind.columns as u32));
    let own_input = (rest % column_tiles) * tile_columns;
    let rest = rest / column_tiles;
    let row_tiles = outputs.div_ceil(tile_rows);
    let own_output = (rest % row_tiles) * tile_rows;
    let group = rest / row_tiles;
    // The last tile starts earlier, so that it ends with the weight.
    let first_input = clamp_max(own_input, input_blocks * BLOCK - tile_columns);
    let first_output = clamp_max(own_output, outputs - tile_rows);
    let kernel_y = place / shape[tiling::KERNEL_WIDTH];
    let mut kernel_place = (place % shape[tiling::KERNEL_WIDTH]) * shape[tiling::DILATION];
    if kind.has_stride {
        let stride = shape[tiling::STRIDE];
        kernel_place = (kernel_place % stride) * shape[tiling::PHASE] + kernel_place / stride;
    }
    kernel_place += kernel_y * shape[tiling::KERNEL_ROW];

    let mut sums = Sequence::<Block>::new();
    #[unroll]
    for _ in 0..rows * columns {
        sums.push(Block::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
            0.0f32,
        ));
    }
    let mut totals = Sequence::<Block>::new();
    if kind.has_bias {
        #[unroll]
        for _ in 0..rows {
            totals.push(Block::from_value(
                MatrixIdent::Accumulator,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
                0.0f32,
            ));
        }
    }
    let is_first = place == 0 && own_input == 0;
    let mut grad_collected = Shared::<[f32]>::new_slice(comptime!((tile_rows * BLOCK) as usize));
    let mut collected = Shared::<[f32]>::new_slice(comptime!((tile_columns * BLOCK) as usize));

    let blocks = out_area.div_ceil(BLOCK);
    let steps = images / groups * blocks;
    let part = CUBE_POS_Y;
    let first = (steps / parts) * part + clamp_max(steps % parts, part);
    let mut count = steps / parts;
    if part < steps % parts {
        count += 1u32;
    }
    // Where the first step is. After it, additions lead to the next one, because divisions are slow.
    let mut position = (first % blocks) * BLOCK;
    let mut row = position / out_width * shape[tiling::POSITION_ROW];
    let mut x = position % out_width;
    let image = first / blocks * groups + group;
    let grad_image = outputs * out_area;
    let input_image = input_blocks * BLOCK * in_area;
    let mut grad_start = image * grad_image + first_output * out_area;
    let mut input_start = image * input_image + first_input * in_area + kernel_place;
    for _ in 0..count {
        if x + BLOCK <= out_width {
            add_products(
                grad,
                grad_start + position,
                out_area,
                input,
                input_start + row + x,
                in_area,
                &sums,
                &totals,
                is_first,
                kind,
            );
        } else {
            sync_plane();
            #[unroll]
            for i in 0..comptime!(tile_columns * BLOCK / TILE_UNITS) {
                let place = UNIT_POS_PLANE + i * TILE_UNITS;
                let (channel, position) = (place / BLOCK, position + place % BLOCK);
                let mut value = 0.0f32;
                if position < out_area {
                    let y = position / out_width;
                    let start = input_start + channel * in_area + y * shape[tiling::POSITION_ROW];
                    value = input[(start + position - y * out_width) as usize];
                }
                collected[place as usize] = value;
            }
            #[unroll]
            for i in 0..comptime!(tile_rows * BLOCK / TILE_UNITS) {
                let place = UNIT_POS_PLANE + i * TILE_UNITS;
                let (output, position) = (place / BLOCK, position + place % BLOCK);
                let mut value = 0.0f32;
                if position < out_area {
                    value = grad[(grad_start + output * out_area + position) as usize];
                }
                grad_collected[place as usize] = value;
            }
            sync_plane();
            add_products(
                &grad_collected,
                0u32,
                BLOCK,
                &collected,
                0u32,
                BLOCK,
                &sums,
                &totals,
                is_first,
                kind,
            );
        }
        position += BLOCK;
        x += BLOCK;
        while x >= out_width {
            x -= out_width;
            row += shape[tiling::POSITION_ROW];
        }
        if position >= out_area {
            position = 0u32;
            x = 0u32;
            row = 0u32;
            grad_start += groups * grad_image;
            input_start += groups * input_image;
        }
    }

    // The elements of a block are far from each other in the weight.
    let size = comptime!(tile_rows * tile_columns);
    let mut tile = Shared::<[f32]>::new_slice(comptime!(size as usize));
    #[unroll]
    for i in 0..rows {
        #[unroll]
        for j in 0..columns {
            let place = comptime!(i as u32 * BLOCK * tile_columns + j as u32 * BLOCK);
            let end = tile.len();
            let to = &mut tile[place as usize..end];
            let sum = &sums[comptime!(i * columns + j)];
            cmma::store(to, sum, tile_columns, MatrixLayout::RowMajor);
        }
    }
    sync_plane();
    let start = part * part_size + group * outputs * inputs * places + place;
    #[unroll]
    for i in 0..comptime!(size / TILE_UNITS) {
        let place = UNIT_POS_PLANE + i * TILE_UNITS;
        let output = first_output + place / tile_columns;
        let input = first_input + place % tile_columns;
        if output >= own_output && input >= own_input && input < inputs {
            out[(start + (output * inputs + input) * places) as usize] = tile[place as usize];
        }
    }
    if comptime!(kind.has_bias) && is_first {
        sync_plane();
        #[unroll]
        for i in 0..rows {
            let place = comptime!(i as u32 * BLOCK * BLOCK);
            let end = tile.len();
            let to = &mut tile[place as usize..end];
            cmma::store(to, &totals[i], BLOCK, MatrixLayout::RowMajor);
        }
        sync_plane();
        // All columns of a block are equal.
        let output = first_output + UNIT_POS_PLANE;
        if UNIT_POS_PLANE < tile_rows && output >= own_output {
            let place = part * part_size + weights + group * outputs + output;
            out[place as usize] = tile[(UNIT_POS_PLANE * BLOCK) as usize];
        }
    }
}

/// Adds up the products for one element of the weight and some rows of the output with each thread.
#[cube(launch_unchecked)]
fn weight_gradient_each<F: Float>(
    grad: &[F],
    input: &[F],
    out: &mut [F],
    images: u32,
    parts: u32,
    weights: u32,
    shape: Sequence<u32>,
    #[define(F)] _f: ElemType,
) {
    let index = ABSOLUTE_POS_X;
    if index < parts * weights {
        let (inputs, outputs) = (shape[INPUTS], shape[OUTPUTS]);
        let (in_width, out_width) = (shape[INPUT_WIDTH], shape[OUTPUT_WIDTH]);
        let in_area = shape[INPUT_HEIGHT] * in_width;
        let out_area = shape[OUTPUT_HEIGHT] * out_width;
        let (part, rest) = (index / weights, index % weights);
        let (kernel_x, rest) = (rest % shape[KERNEL_WIDTH], rest / shape[KERNEL_WIDTH]);
        let (kernel_y, rest) = (rest % shape[KERNEL_HEIGHT], rest / shape[KERNEL_HEIGHT]);
        let (channel, rest) = (rest % inputs, rest / inputs);
        let (output, group) = (rest % outputs, rest / outputs);

        let rows = images / shape[GROUPS] * shape[OUTPUT_HEIGHT];
        let first = (rows / parts) * part + clamp_max(rows % parts, part);
        let mut end = first + rows / parts;
        if part < rows % parts {
            end += 1u32;
        }
        // A part can contain hundreds of rows. Keep the low bits across rows, especially
        // when gradients of different images nearly cancel.
        let mut sum = F::from_int(0);
        let mut lost = F::from_int(0);
        for row in first..end {
            let y = row % shape[OUTPUT_HEIGHT];
            let image = row / shape[OUTPUT_HEIGHT] * shape[GROUPS] + group;
            let (is_row, pixel_row) = pixel_under(y, kernel_y, &shape, 0usize, false, true);
            if is_row {
                let grad_start = (image * outputs + output) * out_area + y * out_width;
                let input_start = (image * inputs + channel) * in_area + pixel_row * in_width;
                let mut row_sum = F::from_int(0);
                for x in 0..out_width {
                    let (is_inside, column) = pixel_under(x, kernel_x, &shape, 1usize, false, true);
                    if is_inside {
                        row_sum = fma(
                            grad[(grad_start + x) as usize],
                            input[(input_start + column) as usize],
                            row_sum,
                        );
                    }
                }
                let next = winograd::add_exactly::<F>((sum, lost), (row_sum, F::from_int(0)));
                sum = next.0;
                lost = next.1;
            }
        }
        if parts == 1u32 {
            out[index as usize] = winograd::round_sum::<F>((sum, lost));
        } else {
            out[index as usize] = sum;
            out[(index + parts * weights) as usize] = lost;
        }
    }
}

/// Parts of opposite signs can cancel. Round only after combining their residuals.
#[cube(launch_unchecked)]
fn finish_gradient<F: Float>(sums: &[F], out: &mut [F], parts: u32, weights: u32, #[define(F)] _f: ElemType) {
    let index = ABSOLUTE_POS_X;
    if index < weights {
        let mut sum = F::from_int(0);
        let mut lost = F::from_int(0);
        for part in 0..parts {
            let i = index + part * weights;
            let pair = (sums[i as usize], sums[(i + parts * weights) as usize]);
            let next = winograd::add_exactly::<F>((sum, lost), pair);
            sum = next.0;
            lost = next.1;
        }
        out[index as usize] = winograd::round_sum::<F>((sum, lost));
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Tile(TileKind);

impl Kernel for Tile {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(convolve_tile::ConvolveTile::new(
            target.settings([TILE_UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            buffer(),
            buffer(),
            (),
            numbers(tiling::COUNT),
            (),
            self.0,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Pack {
    is_reversed: bool,
}

impl Kernel for Pack {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        let (from, to, reversed) = (buffer(), buffer(), self.is_reversed);
        Box::new(pack::Pack::new(
            settings,
            device,
            properties,
            from,
            to,
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            reversed,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Prepare {
    preparation: Preparation,
    has_stride: bool,
}

impl Kernel for Prepare {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let [columns, rows] = IMAGE_UNITS;
        Box::new(prepare::Prepare::new(
            target.settings([columns, rows, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            (),
            (),
            (),
            (),
            numbers(COUNT),
            self.preparation,
            self.has_stride,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Each(EachKind, Elem);

impl Kernel for Each {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let [columns, rows] = IMAGE_UNITS;
        Box::new(convolve_each::ConvolveEach::new(
            target.settings([columns, rows, 1]),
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
            numbers(COUNT),
            (),
            self.0, self.1.ty(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GradTile(GradTileKind);

impl Kernel for GradTile {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(weight_gradient_tile::WeightGradientTile::new(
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
            numbers(tiling::COUNT),
            self.0,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GradEach(Elem);

impl Kernel for GradEach {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(weight_gradient_each::WeightGradientEach::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            (),
            (),
            (),
            numbers(COUNT), self.0.ty(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FinishGrad(Elem);

impl Kernel for FinishGrad {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(finish_gradient::FinishGradient::new(
            target.settings([UNITS, 1, 1]), device, properties, buffer(), buffer(), (), (), self.0.ty(),
        ))
    }
}

/// How many products of two numbers a command computes at most, so that the screen can be drawn in
/// between. The first number is for tiles, the second for elements.
const MAX_WORK: [i64; 2] = [1 << 37, 1 << 33];

const BLOCK_SIZE: i64 = BLOCK as i64;

/// Kernels with so many elements have programs of their own.
const MAX_UNROLLED: i64 = 25;

/// So many blocks next to each other, up to 4, cover a number of elements.
fn blocks_for(count: i64) -> u8 {
    match count_of(count, BLOCK_SIZE) {
        1 => 1,
        2 => 2,
        _ => 4,
    }
}

/// So many blocks next to each other, up to 4, fit into a number of elements, which is at least 8.
fn blocks_within(count: i64) -> u8 {
    match count / BLOCK_SIZE {
        1 => 1,
        2 | 3 => 2,
        _ => 4,
    }
}

/// The first row or column under the kernel, for kernels that count without a sign.
fn before(padding: i64) -> i64 {
    i64::from((padding as i32).wrapping_neg() as u32)
}

/// How many parts of a size cover some elements.
fn count_of(elements: i64, size: i64) -> i64 {
    (elements as u64).div_ceil(size as u64) as i64
}

/// The groups for a thread for each pixel of some channels.
fn image_groups([height, width]: [i64; 2], channels: i64) -> [i64; 3] {
    let [columns, rows] = IMAGE_UNITS.map(i64::from);
    [count_of(width, columns), count_of(height, rows), channels]
}

/// New memory for as many elements as the product of the sizes.
fn empty_like(tensor: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    let numel: i64 = sizes.iter().product();
    torch_check!(numel <= u32::MAX.into(), "a convolution is too large for the GPU");
    ops::empty::call(sizes, Some(tensor.dtype()), None, Some(tensor.device()), None, None)
}

/// New memory for so many numbers that a convolution needs until its last command. `relu` often comes next,
/// and could not be joined with that command if its result got the same memory ([`crate::joining`]). So this
/// block has another size than those for tensors like `out`.
fn scratch(out: &Tensor, count: i64) -> Result<Tensor> {
    let class = |count: i64| size_class(count as usize * out.itemsize());
    let is_same = class(count) == class(out.numel());
    let count = if is_same { (class(count) / out.itemsize()) as i64 + 1 } else { count };
    empty_like(out, &[count])
}

/// The first element in bytes.
fn start(meta: &TensorMeta) -> usize {
    meta.storage_offset() as usize * meta.itemsize()
}

/// Pushes a command for a kernel with the memory of some tensors, the last of which it writes, and some
/// numbers.
fn push<const N: usize>(
    kernel: &(impl Kernel + std::hash::Hash + Eq + Clone),
    groups: [i64; 3],
    tensors: [&Tensor; N],
    numbers: &[&[i64]],
) -> Result<()> {
    let (inputs, output) = tensors.split_at(N - 1);
    push_all(kernel, groups, inputs, output, None, &numbers.concat())
}

/// Pushes a command that reads some tensors and writes others, which come after them in the arguments of the
/// kernel. `limit` is for a kernel that takes a number of `f32`.
fn push_all(
    kernel: &(impl Kernel + std::hash::Hash + Eq + Clone),
    groups: [i64; 3],
    inputs: &[&Tensor],
    outputs: &[&Tensor],
    limit: Option<f32>,
    numbers: &[i64],
) -> Result<()> {
    let reads = inputs.iter().map(|tensor| (*tensor, Access::Read));
    let writes = outputs.iter().map(|tensor| (*tensor, Access::Write));
    let operands = KernelOperands::new(reads.chain(writes));
    let locked = operands.lock()?;
    let mut command = Command::new(kernel, groups.map(|count| count as u32));
    for arg in 0..inputs.len() + outputs.len() {
        let meta = operands.meta(arg);
        let memory = locked.guard().data_ptr(meta.storage()?)?;
        command = if arg < inputs.len() {
            command.read(memory, start(meta), u32::MAX)
        } else {
            command.write(memory, start(meta), u32::MAX)
        };
    }
    command = limit.into_iter().fold(command, Command::f32).dims(numbers);
    queue(outputs[0].device())?.push(command)
}

/// What the kernels for tiles see: images that have a pixel for every element of the kernel at each position.
struct Tiling {
    /// How the images are made from the input, if they are not the input itself.
    preparation: Option<Preparation>,
    /// The height and the width of the images when they are made.
    prepared: [i64; 2],
    /// The channels of an image that have a weight.
    inputs: i64,
    outputs: i64,
    /// The positions, and the pixels.
    output: [i64; 2],
    input: [i64; 2],
    kernel: [i64; 2],
    stride: [i64; 2],
    dilation: [i64; 2],
    /// The elements of a row for each phase of the stride.
    phase: i64,
}

impl Tiling {
    fn new(shape: &Shape, is_transposed: bool) -> Tiling {
        let Shape { inputs, outputs, input, output, kernel, stride, dilation, .. } = *shape;
        let area = shape.positions();
        let extent = |dim: usize| (kernel[dim] - 1) * dilation[dim];
        let whole_channels = inputs % BLOCK_SIZE == 0;

        // If a pixel is all there is under a position, the rows of the image can be one long row.
        let flat = Tiling {
            preparation: (!whole_channels).then_some(Preparation::Pad),
            prepared: output,
            inputs,
            outputs,
            output: [1, area],
            input: [1, area],
            kernel: [1, 1],
            stride: [1, 1],
            dilation: [1, 1],
            phase: area,
        };
        let is_pointwise = shape.places() == 1 && stride == [1, 1] && shape.padding == [0, 0];
        if is_pointwise && area >= BLOCK_SIZE {
            return flat;
        }
        let unfolded = inputs * shape.places();
        let is_small = inputs < BLOCK_SIZE && unfolded <= outputs.max(2 * BLOCK_SIZE);
        if is_small && !is_transposed && area >= BLOCK_SIZE {
            return Tiling { preparation: Some(Preparation::Unfold), inputs: unfolded, ..flat };
        }

        let plain = Tiling { output, input, kernel, stride, dilation, phase: input[1], ..flat };
        // Every block has 8 positions, even if the output is not so wide.
        let positions = output[1].max(BLOCK_SIZE);
        if is_transposed {
            let prepared = [output[0] + extent(0), positions + extent(1)];
            return Tiling {
                preparation: Some(Preparation::Spread),
                prepared,
                input: prepared,
                stride: [1, 1],
                phase: prepared[1],
                ..plain
            };
        }
        let is_whole = shape.padding == [0, 0] && stride[1] == 1 && output[1] >= BLOCK_SIZE;
        if is_whole && whole_channels {
            return Tiling { preparation: None, ..plain };
        }
        let phase = positions + extent(1) / stride[1];
        let height = (output[0] - 1) * stride[0] + extent(0) + 1;
        let prepared = [height, phase * stride[1].min(extent(1) + 1)];
        Tiling { preparation: Some(Preparation::Pad), prepared, input: prepared, phase, ..plain }
    }

    /// The channels of an image, which fill whole blocks.
    fn channels(&self) -> i64 {
        count_of(self.inputs, BLOCK_SIZE) * BLOCK_SIZE
    }

    fn places(&self) -> i64 {
        self.kernel[0] * self.kernel[1]
    }

    /// The numbers in the order of [`tiling`].
    fn numbers(&self, groups: i64) -> [i64; tiling::COUNT] {
        let [height, width] = self.input;
        [
            groups,
            self.channels() / BLOCK_SIZE,
            self.outputs,
            self.output[0],
            self.output[1],
            self.kernel[0],
            self.kernel[1],
            height,
            width,
            self.stride[0] * width,
            self.dilation[0] * width,
            self.stride[1],
            self.dilation[1],
            self.phase,
        ]
    }

    /// The images for the kernels, which compute `out` from them.
    fn prepare(&self, shape: &Shape, input: &Tensor, out: &Tensor) -> Result<Tensor> {
        let Some(preparation) = self.preparation else { return Ok(input.shallow_clone()) };
        let ([height, width], channels) = (self.prepared, self.channels());
        let images = scratch(out, shape.images * channels * height * width)?;
        let groups = image_groups(self.prepared, shape.images * channels);
        let kernel = Prepare { preparation, has_stride: shape.stride != [1, 1] };
        // A flat image has no phases.
        let sizes = [channels, height, width, self.phase.min(width)];
        push(&kernel, groups, [input, &images], &[&sizes, &shape.numbers()])?;
        Ok(images)
    }
}

/// `out = weight * input + bias` in blocks, or its gradient if the shape is transposed.
fn convolve_tiles(
    shape: &Shape,
    is_transposed: bool,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    let tiling = Tiling::new(shape, is_transposed);
    let images = tiling.prepare(shape, input, out)?;

    let rows = blocks_for(shape.outputs);
    let lanes = i64::from(rows) * BLOCK_SIZE;
    let output_tiles = count_of(shape.outputs, lanes);
    let count = shape.groups * output_tiles * tiling.channels() * tiling.places() * lanes;
    let packed = scratch(out, count)?;
    // The unfolded channels are neighbours in the weight.
    let is_unfolded = tiling.preparation == Some(Preparation::Unfold);
    let input_step = if is_unfolded { 1 } else { shape.input_step };
    let numbers = [
        count,
        lanes,
        shape.weights() / shape.groups,
        tiling.inputs,
        shape.outputs,
        tiling.places(),
        shape.output_step,
        input_step,
    ];
    let groups = [count_of(count, UNITS.into()), 1, 1];
    push(&Pack { is_reversed: is_transposed }, groups, [weight, &packed], &[&numbers])?;

    let position_blocks = tiling.output[0] * count_of(tiling.output[1], BLOCK_SIZE);
    let columns = blocks_for(position_blocks * BLOCK_SIZE);
    let has_stride = tiling.stride[1] > 1;
    let last = Last::Nothing;
    let kernel = Tile(TileKind { rows, columns, has_bias: bias.is_some(), has_stride, last });
    let work = shape.outputs * shape.positions() * tiling.channels() * tiling.places();
    let max_images = (MAX_WORK[0] / work).max(1);
    for first in (0..shape.images).step_by(max_images as usize) {
        let count = max_images.min(shape.images - first);
        let groups = [count_of(position_blocks, columns.into()), output_tiles, count];
        // Without a bias, the kernel does not look at the buffer, nor at the one after it.
        let inputs = [&images, &packed, bias.unwrap_or(weight), weight];
        let numbers = [&[first][..], &tiling.numbers(shape.groups)].concat();
        push_all(&kernel, groups, &inputs, &[out], Some(0.0), &numbers)?;
    }
    Ok(())
}

/// `out = weight * input + bias`, or its gradient if the shape is transposed.
fn convolve(
    shape: &Shape,
    is_transposed: bool,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    shape.check()?;
    // Depthwise convolutions would leave most of a block empty.
    let elem = Elem::real(input.dtype(), "convolution")?;
    if elem == Elem::F32 && few_channels::fits(shape) {
        return few_channels::convolve(shape, is_transposed, input, weight, bias, out);
    }
    let is_dense = shape.inputs * shape.outputs >= BLOCK_SIZE;
    if elem == Elem::F32 && is_dense && queue(input.device())?.has_matrix_blocks() {
        if winograd::fits(shape) {
            return winograd::convolve(shape, is_transposed, input, weight, bias, out);
        }
        return convolve_tiles(shape, is_transposed, input, weight, bias, out);
    }
    let has_stride = shape.stride != [1, 1];
    let is_small = shape.inputs == 1 && shape.places() <= MAX_UNROLLED;
    let kernel = if is_small { shape.kernel.map(|size| size as u8) } else { [0, 0] };
    let (has_bias, last) = (bias.is_some(), Last::Nothing);
    let kernel = Each(EachKind { kernel, is_transposed, has_bias, has_stride, last }, elem);
    // A group has a part of one channel of one image.
    let channels = shape.images * shape.outputs;
    let max_images = (MAX_WORK[1] / shape.work()).max(1);
    let max_channels = max_images.saturating_mul(shape.outputs).min(MAX_GROUPS.into());
    for first in (0..channels).step_by(max_channels as usize) {
        let groups = image_groups(shape.output, max_channels.min(channels - first));
        let inputs = [input, weight, bias.unwrap_or(weight), weight];
        let steps = [first, shape.output_step, shape.input_step];
        let numbers = [&steps[..], &shape.numbers()].concat();
        push_all(&kernel, groups, &inputs, &[out], Some(0.0), &numbers)?;
    }
    Ok(())
}

/// How many parts a gradient of the weight has. Several threads or groups share each element, because there
/// are far fewer elements than threads. Each writes the sum of its part, and then these are added up.
///
/// `tiles` and `busy` are the threads or groups for one part, and those that keep a GPU busy.
fn count_parts(shape: &Shape, tiles: i64, busy: i64, steps: i64) -> i64 {
    // All parts together should not need much more memory than the images.
    let elements =
        shape.images * (shape.inputs * shape.pixels()).max(shape.outputs * shape.positions());
    let room = (elements / shape.weights()).max(MIN_PARTS);
    count_of(busy, tiles).min(room).min(steps)
}

/// The gradients of the weight and the bias in blocks.
fn weight_gradient_tiles(
    shape: &Shape,
    grad: &Tensor,
    input: &Tensor,
    out: &Tensor,
    bias: Option<&Tensor>,
) -> Result<()> {
    let tiling = Tiling::new(shape, false);
    let images = tiling.prepare(shape, input, out)?;
    let (rows, columns) = (blocks_within(shape.outputs), blocks_within(tiling.channels()));
    let tiles = count_of(shape.outputs, i64::from(rows) * BLOCK_SIZE)
        * count_of(tiling.channels(), i64::from(columns) * BLOCK_SIZE)
        * tiling.places()
        * shape.groups;
    let steps = shape.images / shape.groups * count_of(shape.positions(), BLOCK_SIZE);
    let parts = count_parts(shape, tiles, BUSY_GROUPS, steps);
    let (weights, has_bias) = (shape.weights(), bias.is_some());
    let part_size = weights + if has_bias { shape.groups * shape.outputs } else { 0 };
    let is_direct = parts == 1 && !has_bias;
    let sums = if is_direct { out.shallow_clone() } else { empty_like(out, &[parts, part_size])? };

    let has_stride = tiling.stride[1] > 1;
    let kernel = GradTile(GradTileKind { rows, columns, has_stride, has_bias });
    let numbers = [shape.images, parts, part_size, weights, tiling.inputs];
    let numbers: [&[i64]; 2] = [&numbers, &tiling.numbers(shape.groups)];
    push(&kernel, [tiles, parts, 1], [grad, &images, &sums], &numbers)?;
    if is_direct {
        return Ok(());
    }
    add_parts(&ops::narrow::call(&sums, 1, 0, weights)?, out)?;
    match bias {
        Some(bias) => add_parts(&ops::narrow::call(&sums, 1, weights, part_size - weights)?, bias),
        None => Ok(()),
    }
}

/// Adds up the lines of a matrix.
fn add_parts(sums: &Tensor, out: &Tensor) -> Result<()> {
    let out = ops::view::call(out, &[-1])?;
    ops::sum_intlist_out::call(sums, Some(&[0]), false, None, &out).map(|_| ())
}

/// The gradient of the weight, element by element.
fn weight_gradient(shape: &Shape, grad: &Tensor, input: &Tensor, out: &Tensor) -> Result<()> {
    let weights = shape.weights();
    let steps = shape.images / shape.groups * shape.output[0];
    let parts = count_parts(shape, weights, BUSY_THREADS, steps);
    let sums = if parts == 1 { out.shallow_clone() } else { empty_like(out, &[2, parts, weights])? };
    let groups = [count_of(parts * weights, UNITS.into()), 1, 1];
    let numbers = [shape.images, parts, weights];
    let elem = Elem::real(input.dtype(), "convolution_backward")?;
    push(&GradEach(elem), groups, [grad, input, &sums], &[&numbers, &shape.numbers()])?;
    if parts > 1 {
        let groups = [count_of(weights, UNITS.into()), 1, 1];
        push(&FinishGrad(elem), groups, [&sums, out], &[&[parts, weights]])?;
    }
    Ok(())
}

/// The groups of 32 threads, and the single threads, that keep a GPU busy.
const BUSY_GROUPS: i64 = 512;
const BUSY_THREADS: i64 = 1 << 16;

/// Even a small image can be divided into so many parts.
const MIN_PARTS: i64 = 4;

/// See [`super::last_step`].
pub(super) fn add_last_step(convolution: Half, step: LastStep) -> Option<Pair> {
    let kernels = [winograd::add_last_step, few_channels::add_last_step, add_to_images];
    kernels.iter().find_map(|add| add(convolution, step))
}

/// The same for the kernels in this file, whose groups have an image, or a channel of one, in their last
/// direction.
fn add_to_images(convolution: Half, step: LastStep) -> Option<Pair> {
    let words = convolution.words;
    let (kernel, elements) = if let Some(Tile(kind)) = convolution.kernel.as_any().downcast_ref() {
        let shape = &words[1..];
        let area = shape[tiling::OUTPUT_HEIGHT] * shape[tiling::OUTPUT_WIDTH];
        (Tile(TileKind { last: step.last, ..*kind }).to_shared(), area * shape[tiling::OUTPUTS])
    } else if let Some(Each(kind, elem)) = convolution.kernel.as_any().downcast_ref() {
        let shape = &words[3..];
        let kernel = Each(EachKind { last: step.last, ..*kind }, *elem);
        (kernel.to_shared(), shape[OUTPUT_HEIGHT] * shape[OUTPUT_WIDTH])
    } else {
        return None;
    };
    if !step.count.is_multiple_of(elements) {
        return None;
    }
    let (first, count) = (words[0], convolution.groups[2]);
    use Access::{Read, Write};
    use Side::{After, Before};
    Some(Pair {
        kernel,
        groups: convolution.groups,
        buffers: smallvec![
            (Before, 0, Read),
            (Before, 1, Read),
            (Before, 2, Read),
            step.old(3),
            (After, 0, Write),
        ],
        floats: smallvec![step.limit],
        longs: SmallVec::new(),
        words: SmallVec::from_slice(words),
        part: Part { first, end: first + count, all: step.count / elements },
    })
}

pub(crate) fn convolution_kernel(
    params: &Conv2dParams,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    if input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        convolution_kernel(params, &opmath::input(input)?, &opmath::input(weight)?,
        opmath::optional(bias)?.as_ref(), &outputs.output(out)?)?;
        return outputs.finish();
    }
    convolve(&Shape::new(params, input, weight, out), false, input, weight, bias, out)
}

pub(crate) fn convolution_backward_kernel(
    params: &Conv2dParams,
    grad_output: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    grads: &ConvolutionGrads,
) -> Result<()> {
    if input.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        convolution_backward_kernel(params, &opmath::input(grad_output)?, &opmath::input(input)?, &opmath::input(weight)?,
            &ConvolutionGrads {
                input: outputs.optional(grads.input)?.as_ref(),
                weight: outputs.optional(grads.weight)?.as_ref(),
                bias: outputs.optional(grads.bias)?.as_ref(),
            })?;
        return outputs.finish();
    }
    let elem = Elem::real(input.dtype(), "convolution_backward")?;
    let shape = Shape::new(params, input, weight, grad_output);
    let mut bias = grads.bias;
    if let Some(out) = grads.weight {
        shape.check()?;
        let has_blocks = elem == Elem::F32 && queue(input.device())?.has_matrix_blocks();
        if has_blocks && winograd::fits_weight(&shape) {
            winograd::weight_gradient(&shape, grad_output, input, out, bias.take())?;
        } else if elem == Elem::F32 && few_channels::fits_weight(&shape) {
            few_channels::weight_gradient(&shape, grad_output, input, out, bias.take())?;
        } else if shape.outputs >= BLOCK_SIZE && has_blocks {
            weight_gradient_tiles(&shape, grad_output, input, out, bias.take())?;
        } else {
            weight_gradient(&shape, grad_output, input, out)?;
        }
    }
    if let Some(out) = bias {
        ops::sum_intlist_out::call(grad_output, Some(&[0, 2, 3]), false, None, out)?;
    }
    // The last, because the gradient of `relu` that often comes next can be joined with it.
    if let Some(out) = grads.input {
        convolve(&shape.transpose(), true, grad_output, weight, None, out)?;
    }
    Ok(())
}
