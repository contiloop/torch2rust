// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Convolution.mm (missing: 3d and transposed convolutions)

//! Convolutions of images and their gradients.
//!
//! For one image, a convolution is a product of matrices. The weight has a row for each output channel and
//! a column for each place under the kernel (an input channel, a row and a column of the kernel). The other
//! matrix has these places as its rows, and a column for each position of the kernel on the image. It is
//! never written to memory: the kernels here find each pixel in the image.
//!
//! The gradient of the input is a convolution of the gradient of the output, in which the channels of the
//! weight trade places ([`Shape::transpose`]). The gradient of the weight is the product of the gradient
//! and the pixels, summed over all positions and images.
//!
//! Each has two kernels:
//!
//! - [`Tile`] and [`GradTile`] multiply blocks of 8x8 elements at once (*cooperative matrices*). A plane of
//!   32 threads computes up to 4x4 blocks. A block has 8 neighbouring positions in a row of the image on one
//!   side and 8 channels on the other, so most blocks go from the memory of the image straight to
//!   registers. Where pixels are missing or are no neighbours, the threads collect the block in threadgroup
//!   memory.
//! - [`Each`] and [`GradEach`] compute single elements. They are for few channels, such as depthwise
//!   convolutions, and for devices without such blocks.
//!
//! With groups, every group of an image is an image of its own.

use super::elem::Elem;
use super::linear_algebra::{BLOCK, Block, TILE_UNITS, load_block};
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer};
use crate::stream::queue;
use cubecl::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use torch2rust_aten::native::convolution::{Conv2dParams, ConvolutionGrads};
use torch2rust_aten::{KernelOperands, Tensor, ops};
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

    /// Whether the places of all elements fit the 32 bits that the kernels use for them, and whether
    /// those next to the image fit their signed numbers.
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

    /// The numbers that [`Geometry`] stands for.
    fn add_to<'a>(&self, command: Command<'a>) -> Command<'a> {
        command
            .dims(&[self.groups, self.inputs, self.outputs])
            .dims(&self.input)
            .dims(&self.output)
            .dims(&self.kernel)
            .dims(&self.stride)
            .dims(&self.padding)
            .dims(&self.dilation)
    }
}

/// The order of the numbers that all kernels here get ([`Shape::add_to`]).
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
) -> (bool, u32) {
    let stride = shape[STRIDE + dim];
    let padding = shape[PADDING + dim];
    let shift = element * shape[DILATION + dim];
    let size = shape[INPUT_HEIGHT + dim];
    if is_transposed {
        let place = position + padding;
        let pixel = (place - shift) / stride;
        let is_inside = place >= shift && pixel * stride == place - shift && pixel < size;
        (is_inside, pixel)
    } else {
        let place = position * stride + shift;
        let pixel = place - padding;
        (place >= padding && pixel < size, pixel)
    }
}

/// What is fixed when the kernel for tiles is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TileKind {
    /// The blocks of a tile: of outputs, and of positions.
    rows: u8,
    columns: u8,
    is_transposed: bool,
    has_bias: bool,
    /// Whether neighbouring positions have neighbouring pixels.
    is_dense: bool,
    /// Whether besides there is a pixel for every element of a block.
    is_simple: bool,
}

/// `weight` was made by [`pack`].
#[cube(launch_unchecked)]
fn convolve_tile(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    first_image: u32,
    shape: Sequence<u32>,
    #[comptime] kind: TileKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let lanes = comptime!(kind.rows as u32 * BLOCK);
    let (inputs, outputs) = (shape[INPUTS], shape[OUTPUTS]);
    let (in_width, out_width) = (shape[INPUT_WIDTH], shape[OUTPUT_WIDTH]);
    let in_area = shape[INPUT_HEIGHT] * in_width;
    let out_area = shape[OUTPUT_HEIGHT] * out_width;
    let places = shape[KERNEL_HEIGHT] * shape[KERNEL_WIDTH];
    let input_blocks = inputs.div_ceil(BLOCK);

    let image = first_image + CUBE_POS_Z;
    let group = image % shape[GROUPS];
    let first_output = CUBE_POS_Y * lanes;
    let tile = group * outputs.div_ceil(lanes) + CUBE_POS_Y;
    let step = BLOCK * lanes;
    let weight_start = tile * places * input_blocks * step;
    let input_start = image * inputs * in_area;
    let out_start = image * outputs * out_area + first_output * out_area;

    // The first position of each block. The last block of a row starts earlier, so that it ends with the
    // row, and leaves out what its neighbour writes from `own` on. After the last row there is nothing.
    let width_blocks = out_width.div_ceil(BLOCK);
    let mut ys = Sequence::<u32>::new();
    let mut owns = Sequence::<u32>::new();
    let mut xs = Sequence::<u32>::new();
    #[unroll]
    for j in 0..columns {
        let block = CUBE_POS_X * comptime!(kind.columns as u32) + comptime!(j as u32);
        let own = (block % width_blocks) * BLOCK;
        ys.push(block / width_blocks);
        owns.push(own);
        xs.push(clamp_max(own, clamp_min(out_width, BLOCK) - BLOCK));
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

    for place in 0..places {
        let kernel_y = place / shape[KERNEL_WIDTH];
        let kernel_x = place % shape[KERNEL_WIDTH];
        for block in 0..input_blocks {
            let mut weights = Sequence::<Block>::new();
            let start = weight_start + (place * input_blocks + block) * step;
            #[unroll]
            for i in 0..rows {
                let start = start + comptime!(i as u32 * BLOCK);
                weights.push(load_block(weight, start, lanes, MatrixIdent::A, true));
            }
            let first_input = block * BLOCK;
            #[unroll]
            for j in 0..columns {
                let (is_row, y) = pixel_under(ys[j], kernel_y, &shape, 0usize, kind.is_transposed);
                if ys[j] < shape[OUTPUT_HEIGHT] && is_row {
                    let start = input_start + first_input * in_area + y * in_width;
                    let (is_first, x) =
                        pixel_under(xs[j], kernel_x, &shape, 1usize, kind.is_transposed);
                    let is_whole = comptime!(kind.is_simple)
                        || (comptime!(kind.is_dense)
                            && is_first
                            && x + BLOCK <= in_width
                            && first_input + BLOCK <= inputs);
                    if is_whole {
                        let pixels = load_block(input, start + x, in_area, MatrixIdent::B, false);
                        #[unroll]
                        for i in 0..rows {
                            let sum = &sums[comptime!(i * columns + j)];
                            cmma::execute(&weights[i], &pixels, sum, sum);
                        }
                    } else if comptime!(!kind.is_simple) {
                        sync_plane();
                        #[unroll]
                        for part in 0..comptime!(BLOCK * BLOCK / TILE_UNITS) {
                            let place = UNIT_POS_PLANE + part * TILE_UNITS;
                            let (channel, lane) = (place / BLOCK, place % BLOCK);
                            let position = xs[j] + lane;
                            let (is_inside, x) =
                                pixel_under(position, kernel_x, &shape, 1usize, kind.is_transposed);
                            let mut value = 0.0f32;
                            if is_inside && position < out_width && first_input + channel < inputs {
                                value = input[(start + channel * in_area + x) as usize];
                            }
                            collected[place as usize] = value;
                        }
                        sync_plane();
                        let pixels = load_block(&collected, 0u32, BLOCK, MatrixIdent::B, false);
                        #[unroll]
                        for i in 0..rows {
                            let sum = &sums[comptime!(i * columns + j)];
                            cmma::execute(&weights[i], &pixels, sum, sum);
                        }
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
            let start = out_start + first * out_area + ys[j] * out_width + xs[j];
            if ys[j] < shape[OUTPUT_HEIGHT] {
                if owns[j] + BLOCK <= out_width && first_output + first + BLOCK <= outputs {
                    let end = out.len();
                    let to = &mut out[start as usize..end];
                    cmma::store(to, sum, out_area, MatrixLayout::RowMajor);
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
                            out[(start + output * out_area + lane) as usize] =
                                collected[place as usize];
                        }
                    }
                }
            }
        }
    }
}

/// Copies a weight so that a tile reads neighbours. For each tile of outputs and each element of the
/// kernel, there are the inputs, up to a multiple of a block, and for each of them the outputs of the tile.
/// What the weight does not have is 0.
#[cube(launch_unchecked)]
fn pack(
    weight: &[f32],
    out: &mut [f32],
    count: u32,
    lanes: u32,
    inputs: u32,
    outputs: u32,
    places: u32,
    output_step: u32,
    input_step: u32,
) {
    let index = ABSOLUTE_POS_X;
    if index < count {
        let padded = inputs.div_ceil(BLOCK) * BLOCK;
        let tiles = outputs.div_ceil(lanes);
        let rest = index / lanes;
        let (input, rest) = (rest % padded, rest / padded);
        let (place, rest) = (rest % places, rest / places);
        let (tile, group) = (rest % tiles, rest / tiles);
        let output = tile * lanes + index % lanes;
        let mut value = 0.0f32;
        if input < inputs && output < outputs {
            let start = group * inputs * outputs * places + place;
            value = weight[(start + output * output_step + input * input_step) as usize];
        }
        out[index as usize] = value;
    }
}

/// Computes one element of the output with each thread.
#[cube(launch_unchecked)]
fn convolve_each(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
    first: u32,
    count: u32,
    output_step: u32,
    input_step: u32,
    shape: Sequence<u32>,
    #[comptime] is_transposed: bool,
    #[comptime] has_bias: bool,
) {
    if ABSOLUTE_POS_X < count {
        let index = first + ABSOLUTE_POS_X;
        let (inputs, outputs) = (shape[INPUTS], shape[OUTPUTS]);
        let (in_height, in_width) = (shape[INPUT_HEIGHT], shape[INPUT_WIDTH]);
        let (x, rest) = (index % shape[OUTPUT_WIDTH], index / shape[OUTPUT_WIDTH]);
        let (y, rest) = (rest % shape[OUTPUT_HEIGHT], rest / shape[OUTPUT_HEIGHT]);
        let (output, image) = (rest % outputs, rest / outputs);
        let group = image % shape[GROUPS];
        let places = shape[KERNEL_HEIGHT] * shape[KERNEL_WIDTH];
        let weight_start = group * inputs * outputs * places + output * output_step;
        let input_start = image * inputs * in_height * in_width;

        let mut sum = 0.0f32;
        if has_bias {
            sum = bias[(group * outputs + output) as usize];
        }
        for kernel_y in 0..shape[KERNEL_HEIGHT] {
            let (is_row, row) = pixel_under(y, kernel_y, &shape, 0usize, is_transposed);
            if is_row {
                for kernel_x in 0..shape[KERNEL_WIDTH] {
                    let (is_inside, column) =
                        pixel_under(x, kernel_x, &shape, 1usize, is_transposed);
                    if is_inside {
                        let mut from = input_start + row * in_width + column;
                        let mut factor = weight_start + kernel_y * shape[KERNEL_WIDTH] + kernel_x;
                        for _ in 0..inputs {
                            sum = fma(weight[factor as usize], input[from as usize], sum);
                            from += in_height * in_width;
                            factor += input_step;
                        }
                    }
                }
            }
        }
        out[index as usize] = sum;
    }
}

/// What is fixed when the kernel for tiles of the gradient is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GradTileKind {
    /// The blocks of a tile: of outputs, and of inputs.
    rows: u8,
    columns: u8,
    is_dense: bool,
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
}

/// Adds up the products of the gradient of the output and the pixels for a tile of the weight: some outputs
/// and inputs for one element of the kernel. A step has 8 neighbouring positions, which can be in two rows.
///
/// Several groups can share a tile. Each has some of the steps, and writes a weight of its own.
#[cube(launch_unchecked)]
fn weight_gradient_tile(
    grad: &[f32],
    input: &[f32],
    out: &mut [f32],
    images: u32,
    parts: u32,
    weights: u32,
    shape: Sequence<u32>,
    #[comptime] kind: GradTileKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let tile_rows = comptime!(kind.rows as u32 * BLOCK);
    let tile_columns = comptime!(kind.columns as u32 * BLOCK);
    let (inputs, outputs) = (shape[INPUTS], shape[OUTPUTS]);
    let (in_width, out_width) = (shape[INPUT_WIDTH], shape[OUTPUT_WIDTH]);
    let in_area = shape[INPUT_HEIGHT] * in_width;
    let out_area = shape[OUTPUT_HEIGHT] * out_width;
    let places = shape[KERNEL_HEIGHT] * shape[KERNEL_WIDTH];

    let place = CUBE_POS_X % places;
    let rest = CUBE_POS_X / places;
    let column_tiles = inputs.div_ceil(tile_columns);
    let own_input = (rest % column_tiles) * tile_columns;
    let rest = rest / column_tiles;
    let row_tiles = outputs.div_ceil(tile_rows);
    let own_output = (rest % row_tiles) * tile_rows;
    let group = rest / row_tiles;
    // The last tile starts earlier, so that it ends with the weight.
    let first_input = clamp_max(own_input, inputs - tile_columns);
    let first_output = clamp_max(own_output, outputs - tile_rows);
    let kernel_y = place / shape[KERNEL_WIDTH];
    let kernel_x = place % shape[KERNEL_WIDTH];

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
    let mut grad_collected = Shared::<[f32]>::new_slice(comptime!((tile_rows * BLOCK) as usize));
    let mut collected = Shared::<[f32]>::new_slice(comptime!((tile_columns * BLOCK) as usize));

    let blocks = out_area.div_ceil(BLOCK);
    let batch = images / shape[GROUPS];
    let part = CUBE_POS_Y;
    let mut step = (batch * blocks / parts) * part + clamp_max(batch * blocks % parts, part);
    let mut end = step + batch * blocks / parts;
    if part < batch * blocks % parts {
        end += 1u32;
    }
    while step < end {
        let image = (step / blocks) * shape[GROUPS] + group;
        let position = (step % blocks) * BLOCK;
        let grad_start = (image * outputs + first_output) * out_area + position;
        let input_start = (image * inputs + first_input) * in_area;

        let is_whole = position + BLOCK <= out_area;
        let (y, x) = (position / out_width, position % out_width);
        let (is_row, row) = pixel_under(y, kernel_y, &shape, 0usize, false);
        let (is_first, column) = pixel_under(x, kernel_x, &shape, 1usize, false);
        let is_direct = comptime!(kind.is_dense)
            && is_whole
            && x + BLOCK <= out_width
            && is_row
            && is_first
            && column + BLOCK <= in_width;
        if is_direct {
            let start = input_start + row * in_width + column;
            add_products(grad, grad_start, out_area, input, start, in_area, &sums, kind);
        } else {
            sync_plane();
            #[unroll]
            for i in 0..comptime!(tile_columns * BLOCK / TILE_UNITS) {
                let place = UNIT_POS_PLANE + i * TILE_UNITS;
                let (channel, lane) = (place / BLOCK, place % BLOCK);
                let position = position + lane;
                let (is_row, row) =
                    pixel_under(position / out_width, kernel_y, &shape, 0usize, false);
                let (is_inside, column) =
                    pixel_under(position % out_width, kernel_x, &shape, 1usize, false);
                let mut value = 0.0f32;
                if position < out_area && is_row && is_inside {
                    let start = input_start + channel * in_area;
                    value = input[(start + row * in_width + column) as usize];
                }
                collected[place as usize] = value;
            }
            if is_whole {
                sync_plane();
                add_products(grad, grad_start, out_area, &collected, 0u32, BLOCK, &sums, kind);
            } else {
                #[unroll]
                for i in 0..comptime!(tile_rows * BLOCK / TILE_UNITS) {
                    let place = UNIT_POS_PLANE + i * TILE_UNITS;
                    let (output, lane) = (place / BLOCK, place % BLOCK);
                    let mut value = 0.0f32;
                    if position + lane < out_area {
                        value = grad[(grad_start + output * out_area + lane) as usize];
                    }
                    grad_collected[place as usize] = value;
                }
                sync_plane();
                add_products(&grad_collected, 0u32, BLOCK, &collected, 0u32, BLOCK, &sums, kind);
            }
        }
        step += 1u32;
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
    let start = part * weights + group * outputs * inputs * places + place;
    #[unroll]
    for i in 0..comptime!(size / TILE_UNITS) {
        let place = UNIT_POS_PLANE + i * TILE_UNITS;
        let output = first_output + place / tile_columns;
        let input = first_input + place % tile_columns;
        if output >= own_output && input >= own_input {
            out[(start + (output * inputs + input) * places) as usize] = tile[place as usize];
        }
    }
}

/// Adds up the products for one element of the weight and some rows of the output with each thread.
#[cube(launch_unchecked)]
fn weight_gradient_each(
    grad: &[f32],
    input: &[f32],
    out: &mut [f32],
    images: u32,
    parts: u32,
    weights: u32,
    shape: Sequence<u32>,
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
        let mut sum = 0.0f32;
        for row in first..end {
            let y = row % shape[OUTPUT_HEIGHT];
            let image = row / shape[OUTPUT_HEIGHT] * shape[GROUPS] + group;
            let (is_row, pixel_row) = pixel_under(y, kernel_y, &shape, 0usize, false);
            if is_row {
                let grad_start = (image * outputs + output) * out_area + y * out_width;
                let input_start = (image * inputs + channel) * in_area + pixel_row * in_width;
                let mut row_sum = 0.0f32;
                for x in 0..out_width {
                    let (is_inside, column) = pixel_under(x, kernel_x, &shape, 1usize, false);
                    if is_inside {
                        row_sum = fma(
                            grad[(grad_start + x) as usize],
                            input[(input_start + column) as usize],
                            row_sum,
                        );
                    }
                }
                sum += row_sum;
            }
        }
        out[index as usize] = sum;
    }
}

/// Makes a kernel with some buffers, some numbers and the [`Shape`].
macro_rules! build {
    ($target:ident, $units:expr, $kernel:path, [$($buffer:tt)*], [$($number:tt)*] $(, $more:expr)*) => {{
        let (device, properties) = $target.properties();
        Box::new($kernel(
            $target.settings([$units, 1, 1]),
            device,
            properties,
            $(build!(@buffer $buffer),)*
            $(build!(@number $number),)*
            crate::command::numbers(COUNT),
            $($more,)*
        ))
    }};
    (@buffer $name:tt) => { buffer() };
    (@number $name:tt) => { () };
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Tile(TileKind);

impl Kernel for Tile {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let new = convolve_tile::ConvolveTile::new;
        build!(target, TILE_UNITS, new, [input weight bias out], [first_image], self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Pack;

impl Kernel for Pack {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        let (from, to) = (buffer(), buffer());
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
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Each {
    is_transposed: bool,
    has_bias: bool,
}

impl Kernel for Each {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        build!(
            target,
            UNITS,
            convolve_each::ConvolveEach::new,
            [input weight bias out],
            [first count output_step input_step],
            self.is_transposed,
            self.has_bias
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GradTile(GradTileKind);

impl Kernel for GradTile {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let new = weight_gradient_tile::WeightGradientTile::new;
        build!(target, TILE_UNITS, new, [grad input out], [images parts weights], self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GradEach;

impl Kernel for GradEach {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let new = weight_gradient_each::WeightGradientEach::new;
        build!(target, UNITS, new, [grad input out], [images parts weights])
    }
}

/// How many products of two numbers a command computes at most, so that the screen can be drawn in
/// between. The first number is for tiles, the second for elements.
const MAX_WORK: [i64; 2] = [1 << 37, 1 << 33];

/// With fewer channels than this, a block would have more zeros than elements.
const MIN_BLOCK_CHANNELS: i64 = 8;

/// So many blocks next to each other, up to 4, cover a number of elements.
fn blocks_for(count: i64) -> u8 {
    match (count as u64).div_ceil(BLOCK.into()) {
        1 => 1,
        2 => 2,
        _ => 4,
    }
}

/// So many blocks next to each other, up to 4, fit into a number of elements, which is at least 8.
fn blocks_within(count: i64) -> u8 {
    match count / i64::from(BLOCK) {
        1 => 1,
        2 | 3 => 2,
        _ => 4,
    }
}

fn empty_like(tensor: &Tensor, sizes: &[i64]) -> Result<Tensor> {
    ops::empty::call(sizes, Some(tensor.dtype()), None, Some(tensor.device()), None, None)
}

/// The first element in bytes.
fn start(meta: &TensorMeta) -> usize {
    meta.storage_offset() as usize * meta.itemsize()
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
    let device = input.device();
    let is_tiled = shape.inputs >= MIN_BLOCK_CHANNELS && queue(device)?.has_matrix_blocks();
    let rows = blocks_for(shape.outputs);
    let lanes = i64::from(rows) * i64::from(BLOCK);
    let block = i64::from(BLOCK);
    let count = |size: i64, step: i64| (size as u64).div_ceil(step as u64) as i64;
    let packed_len = shape.groups
        * count(shape.outputs, lanes)
        * lanes
        * count(shape.inputs, block)
        * block
        * shape.places();
    let packed = if is_tiled {
        torch_check!(packed_len <= u32::MAX.into(), "a weight is too large for the GPU");
        Some(empty_like(weight, &[packed_len])?)
    } else {
        None
    };

    let mut tensors = vec![
        (input, Access::Read),
        (weight, Access::Read),
        // The kernels without a bias do not look at the buffer.
        (bias.unwrap_or(weight), Access::Read),
        (out, Access::Write),
    ];
    tensors.extend(packed.as_ref().map(|packed| (packed, Access::Write)));
    let operands = KernelOperands::new(tensors);
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let starts: Vec<usize> = (0..operands.len()).map(|arg| start(operands.meta(arg))).collect();
    let mut queue = queue(device)?;
    let max_work = MAX_WORK[usize::from(!is_tiled)];
    let max_images = (max_work / shape.work()).max(1);

    if is_tiled {
        let command = Command::new(&Pack, [count(packed_len, UNITS.into()) as u32, 1, 1])
            .read(memory(1)?, starts[1], u32::MAX)
            .write(memory(4)?, starts[4], u32::MAX)
            .dims(&[packed_len, lanes, shape.inputs, shape.outputs, shape.places()])
            .dims(&[shape.output_step, shape.input_step]);
        queue.push(command)?;
        let position_blocks = shape.output[0] * count(shape.output[1], block);
        let columns = blocks_for(position_blocks * block);
        let is_dense = shape.stride[1] == 1;
        let kernel = Tile(TileKind {
            rows,
            columns,
            is_transposed,
            has_bias: bias.is_some(),
            is_dense,
            is_simple: is_dense
                && !is_transposed
                && shape.padding == [0, 0]
                && shape.inputs % block == 0
                && shape.output[1] >= block,
        });
        for first in (0..shape.images).step_by(max_images as usize) {
            let groups = [
                count(position_blocks, columns.into()),
                count(shape.outputs, lanes),
                max_images.min(shape.images - first),
            ];
            let command = Command::new(&kernel, groups.map(|count| count as u32))
                .read(memory(0)?, starts[0], u32::MAX)
                .read(memory(4)?, starts[4], u32::MAX)
                .read(memory(2)?, starts[2], u32::MAX)
                .write(memory(3)?, starts[3], u32::MAX)
                .u32(first as u32);
            queue.push(shape.add_to(command))?;
        }
        return Ok(());
    }
    let kernel = Each { is_transposed, has_bias: bias.is_some() };
    let elements = shape.outputs * shape.positions();
    for first in (0..shape.images).step_by(max_images as usize) {
        let numel = max_images.min(shape.images - first) * elements;
        let command = Command::new(&kernel, [count(numel, UNITS.into()) as u32, 1, 1])
            .read(memory(0)?, starts[0], u32::MAX)
            .read(memory(1)?, starts[1], u32::MAX)
            .read(memory(2)?, starts[2], u32::MAX)
            .write(memory(3)?, starts[3], u32::MAX)
            .dims(&[first * elements, numel, shape.output_step, shape.input_step]);
        queue.push(shape.add_to(command))?;
    }
    Ok(())
}

/// The gradient of the weight. Several threads or groups share each element, because there are far fewer
/// elements than threads. Each writes the sum of its part, and then these are added up.
fn weight_gradient(shape: &Shape, grad: &Tensor, input: &Tensor, out: &Tensor) -> Result<()> {
    shape.check()?;
    let device = input.device();
    let has_blocks = shape.inputs.min(shape.outputs) >= MIN_BLOCK_CHANNELS;
    let is_tiled = has_blocks && queue(device)?.has_matrix_blocks();
    let (rows, columns) =
        if is_tiled { (blocks_within(shape.outputs), blocks_within(shape.inputs)) } else { (1, 1) };
    let block = i64::from(BLOCK);
    let count = |size: i64, step: i64| (size as u64).div_ceil(step as u64) as i64;
    let tiles = count(shape.outputs, i64::from(rows) * block)
        * count(shape.inputs, i64::from(columns) * block)
        * shape.places()
        * shape.groups;
    let batch = shape.images / shape.groups;
    let weights = shape.weights();
    // So many groups or threads keep a GPU busy. All parts together should not need much more memory than
    // the images.
    let (wanted, steps) = if is_tiled {
        (count(BUSY_GROUPS, tiles), batch * count(shape.positions(), block))
    } else {
        (count(BUSY_THREADS, weights), batch * shape.output[0])
    };
    let elements =
        shape.images * (shape.inputs * shape.pixels()).max(shape.outputs * shape.positions());
    let room = (elements / weights).max(MIN_PARTS);
    let parts = wanted.min(room).min(steps).min(u32::MAX as i64 / weights).max(1);
    let sums = if parts == 1 {
        out.shallow_clone()
    } else {
        let sizes = out.sizes();
        empty_like(out, &[&[parts], &sizes[..]].concat())?
    };
    {
        let operands = KernelOperands::new([
            (grad, Access::Read),
            (input, Access::Read),
            (&sums, Access::Write),
        ]);
        let locked = operands.lock()?;
        let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
        let tile = GradTile(GradTileKind { rows, columns, is_dense: shape.stride[1] == 1 });
        let command = if is_tiled {
            Command::new(&tile, [tiles as u32, parts as u32, 1])
        } else {
            Command::new(&GradEach, [count(parts * weights, UNITS.into()) as u32, 1, 1])
        };
        let command = command
            .read(memory(0)?, start(operands.meta(0)), u32::MAX)
            .read(memory(1)?, start(operands.meta(1)), u32::MAX)
            .write(memory(2)?, start(operands.meta(2)), u32::MAX)
            .dims(&[shape.images, parts, weights]);
        queue(device)?.push(shape.add_to(command))?;
    }
    if parts > 1 {
        ops::sum_intlist_out::call(&sums, Some(&[0]), false, None, out)?;
    }
    Ok(())
}

/// The groups of 32 threads, and the single threads, that keep a GPU busy.
const BUSY_GROUPS: i64 = 1024;
const BUSY_THREADS: i64 = 1 << 16;

/// Even a small image can be divided into so many parts.
const MIN_PARTS: i64 = 4;

pub(crate) fn convolution_kernel(
    params: &Conv2dParams,
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<()> {
    Elem::floating(input.dtype(), "convolution")?;
    convolve(&Shape::new(params, input, weight, out), false, input, weight, bias, out)
}

pub(crate) fn convolution_backward_kernel(
    params: &Conv2dParams,
    grad_output: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    grads: &ConvolutionGrads,
) -> Result<()> {
    Elem::floating(input.dtype(), "convolution_backward")?;
    let shape = Shape::new(params, input, weight, grad_output);
    if let Some(out) = grads.input {
        convolve(&shape.transpose(), true, grad_output, weight, None, out)?;
    }
    if let Some(out) = grads.weight {
        weight_gradient(&shape, grad_output, input, out)?;
    }
    if let Some(out) = grads.bias {
        ops::sum_intlist_out::call(grad_output, Some(&[0, 2, 3]), false, None, out)?;
    }
    Ok(())
}
