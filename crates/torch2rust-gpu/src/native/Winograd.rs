// SPDX-License-Identifier: BSD-3-Clause

//! Convolutions with a kernel of 3x3 and their gradients by the method of Winograd.
//!
//! The output is divided into tiles of 4x4 positions. Such a tile needs 6x6 pixels and, computed directly,
//! 144 products for each pair of an input and an output channel. Here it needs 36: tiles and kernels are
//! seen as polynomials, whose product is known when it is known at 6x6 *points*. So there are four steps:
//!
//! 1. [`Transform`] evaluates each kernel at the points, once for all tiles ([`transform_weight`]).
//! 2. The same for the pixels of each tile and channel ([`transform_tiles`]).
//! 3. For each point, a product of matrices adds up the input channels. Its blocks have 8 output channels, 8
//!    input channels and 8 tiles.
//! 4. The points of the sums lead back to the positions. [`multiply_points`] does this and the step before,
//!    so the sums never get to the memory of the device.
//!
//! The gradient of the input is a convolution as well ([`super::Shape::transpose`]). That of the weight takes
//! the steps the other way round, with tiles of 2x2 positions: the gradient of each tile is evaluated at the
//! points, a product of matrices adds up the tiles, and its points lead back to 3x3 elements. With few pairs
//! of channels, a group does all of that by itself ([`correlate_small_tiles`]). With more, the points are
//! written once for all groups ([`transform_tiles`], [`correlate_points`], [`finish_weight`]).
//!
//! # Memory
//!
//! At the points, the pixels need 9/4 of their memory, and 4 times as much with tiles of 2x2. Reading and writing that costs more time than the
//! products, unless it stays in the cache of the GPU. So the tiles are computed in parts ([`PART`]).
//!
//! # Exactness
//!
//! The points are 0, ±√2/2, ±√2 and infinity, where a polynomial counts as its highest coefficient. No others
//! give a noticeably smaller error, and 0, ±1 and ±2 twice as much. Most of it comes from adding up the
//! channels, because the sums at the points are larger than the results. Tiles of 2x2 positions with the 4x4
//! points 0, ±1 and infinity have a fifth of the error and need 64 products instead of 36 for 4x4 positions.
//! They are used from [`MAX_CHANNELS`] on, where larger tiles would miss the tolerance of the tests.
//!
//! A convolution adds up its input channels, and the gradient of the weight all tiles of all images, often
//! thousands. So its tiles always have 2x2 positions: with larger ones, rounding on the way to the points and
//! back would cost 1e-4 even if the sums were exact. The hardware rounds after each product that it adds to a
//! block, so blocks only hold short sums ([`SHORT`]). These are added up in two numbers, the sum and what it
//! lost by rounding ([`Exact`]), until the elements of the weight are known.
//!
//! A pixel that is not finite reaches all positions of its tiles, not only those whose kernel covers it.

use super::{
    MAX_WORK, Shape, add_parts, before, blocks_for, blocks_within, count_of, count_parts,
    empty_like, push_all, scratch,
};
use crate::command::{AnyKernel as _, Kernel, Target, buffer};
use crate::joining::{Half, MAX_EXPECTED, Pair, Part, Side};
use crate::native::last_step::{Last, LastStep, finish};
use crate::native::linear_algebra::{BLOCK, Block, TILE_UNITS, load_block};
use crate::stream::queue;
use cubecl::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Access, Result};

/// The elements of a block, each of which has a thread.
const BLOCK_UNITS: u32 = BLOCK * BLOCK;

/// How many positions a tile has along the height and the width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Size {
    Two,
    Four,
}

impl Size {
    const fn positions(self) -> u32 {
        match self {
            Size::Two => 2,
            Size::Four => 4,
        }
    }

    /// The points of a tile.
    const fn points(self) -> u32 {
        let points = self.positions() + 2;
        points * points
    }

    /// The elements of a block of tiles and a block of channels at all points.
    const fn step(self) -> u32 {
        self.points() * BLOCK_UNITS
    }

    /// How many points a plane has in [`multiply_points`]. A group has all.
    const fn plane_points(self) -> u32 {
        match self {
            Size::Two => 1,
            Size::Four => 3,
        }
    }
}

/// What leads from some numbers in a line to others. Applied to the rows and the columns of a square.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Transform {
    /// From the pixels of a tile to the points.
    Pixels,
    /// From the elements of a kernel to the points.
    Weight,
    /// From the points to the positions of the output.
    ToOutput,
    /// The transposed way of [`Transform::ToOutput`], for tiles of 2 positions. [`to_weight`] is that of
    /// [`Transform::Weight`].
    Gradient,
}

impl Transform {
    /// The length of the lines before and after.
    const fn lengths(self, size: Size) -> (usize, usize) {
        let positions = size.positions() as usize;
        let points = positions + 2;
        match self {
            Transform::Pixels => (points, points),
            Transform::Weight => (3, points),
            Transform::ToOutput => (points, positions),
            Transform::Gradient => (positions, points),
        }
    }
}

/// For tiles of 4 positions. The points are in the order 0, √2/2, -√2/2, √2, -√2, infinity.
#[cube]
fn transform_long_line(x: &Sequence<f32>, #[comptime] kind: Transform) -> Sequence<f32> {
    let mut y = Sequence::<f32>::new();
    let near = FRAC_1_SQRT_2;
    let far = SQRT_2;
    if comptime!(kind == Transform::Pixels) {
        let even = fma(-2.0f32, x[2], x[4]);
        let odd = fma(near, x[3], -far * x[1]);
        let far_even = fma(-0.5f32, x[2], x[4]);
        let far_odd = fma(far, x[3], -near * x[1]);
        y.push(fma(-2.5f32, x[2], x[0] + x[4]));
        y.push(-even - odd);
        y.push(odd - even);
        y.push(far_even + far_odd);
        y.push(far_even - far_odd);
        y.push(fma(-2.5f32, x[3], x[1] + x[5]));
    } else if comptime!(kind == Transform::Weight) {
        let even = fma(2.0f32 / 3.0, x[0], (1.0f32 / 3.0) * x[2]);
        let odd = (SQRT_2 / 3.0) * x[1];
        let far_even = fma(1.0f32 / 6.0, x[0], (1.0f32 / 3.0) * x[2]);
        let far_odd = (SQRT_2 / 6.0) * x[1];
        y.push(x[0]);
        y.push(even + odd);
        y.push(even - odd);
        y.push(far_even + far_odd);
        y.push(far_even - far_odd);
        y.push(x[2]);
    } else {
        comptime!(assert!(kind == Transform::ToOutput, "gradients have tiles of 2 positions"));
        let (sum, difference) = (x[1] + x[2], x[1] - x[2]);
        let (far_sum, far_difference) = (x[3] + x[4], x[3] - x[4]);
        y.push(x[0] + sum + far_sum);
        y.push(fma(near, difference, far * far_difference));
        y.push(fma(0.5f32, sum, 2.0f32 * far_sum));
        y.push(fma(0.5 * FRAC_1_SQRT_2, difference, fma(2.0 * SQRT_2, far_difference, x[5])));
    }
    y
}

/// For tiles of 2 positions. The points are in the order 0, 1, -1, infinity.
#[cube]
fn transform_short_line(x: &Sequence<f32>, #[comptime] kind: Transform) -> Sequence<f32> {
    let mut y = Sequence::<f32>::new();
    if comptime!(kind == Transform::Pixels) {
        y.push(x[0] - x[2]);
        y.push(x[1] + x[2]);
        y.push(x[2] - x[1]);
        y.push(x[3] - x[1]);
    } else if comptime!(kind == Transform::Weight) {
        let (even, odd) = (0.5f32 * (x[0] + x[2]), 0.5f32 * x[1]);
        y.push(x[0]);
        y.push(even + odd);
        y.push(even - odd);
        y.push(x[2]);
    } else if comptime!(kind == Transform::ToOutput) {
        y.push(x[0] + x[1] + x[2]);
        y.push(x[1] - x[2] + x[3]);
    } else {
        y.push(x[0]);
        y.push(x[0] + x[1]);
        y.push(x[0] - x[1]);
        y.push(x[1]);
    }
    y
}

#[cube]
fn transform_line(
    x: &Sequence<f32>,
    #[comptime] kind: Transform,
    #[comptime] size: Size,
) -> Sequence<f32> {
    if comptime!(size == Size::Four) {
        transform_long_line(x, kind)
    } else {
        transform_short_line(x, kind)
    }
}

/// Transforms the columns of a square, and then its rows.
#[cube]
fn transform_square(
    x: &Sequence<f32>,
    #[comptime] kind: Transform,
    #[comptime] size: Size,
) -> Sequence<f32> {
    let (before, after) = comptime!(kind.lengths(size));
    let mut columns = Sequence::<f32>::new();
    #[unroll]
    for column in 0..before {
        let mut line = Sequence::<f32>::new();
        #[unroll]
        for row in 0..before {
            line.push(x[comptime!(row * before + column)]);
        }
        let line = transform_line(&line, kind, size);
        #[unroll]
        for row in 0..after {
            columns.push(line[row]);
        }
    }
    let mut y = Sequence::<f32>::new();
    #[unroll]
    for row in 0..after {
        let mut line = Sequence::<f32>::new();
        #[unroll]
        for column in 0..before {
            line.push(columns[comptime!(column * after + row)]);
        }
        let line = transform_line(&line, kind, size);
        #[unroll]
        for column in 0..after {
            y.push(line[column]);
        }
    }
    y
}

/// Evaluates a weight at the points. A group has a block of outputs and inputs. For each tile of `rows`
/// blocks of outputs, each block of inputs and each point, the result has the blocks of the tile.
#[cube(launch_unchecked)]
fn transform_weight(
    weight: &[f32],
    out: &mut [f32],
    inputs: u32,
    outputs: u32,
    input_blocks: u32,
    output_step: u32,
    input_step: u32,
    #[comptime] rows: u32,
    #[comptime] is_reversed: bool,
    #[comptime] size: Size,
) {
    let output = CUBE_POS_Y * BLOCK + UNIT_POS / BLOCK;
    let input = CUBE_POS_X * BLOCK + UNIT_POS % BLOCK;
    let is_there = output < outputs && input < inputs;
    let start = select(is_there, output * output_step + input * input_step, 0u32);
    let mut elements = Sequence::<f32>::new();
    #[unroll]
    for i in 0..9 {
        let place = comptime!((if is_reversed { 8 - i } else { i }) as u32);
        elements.push(select(is_there, weight[(start + place) as usize], 0.0f32));
    }
    let points = transform_square(&elements, Transform::Weight, size);
    let (tile, row) = (CUBE_POS_Y / rows, CUBE_POS_Y % rows);
    let first = (tile * input_blocks + CUBE_POS_X) * comptime!(size.step() * rows)
        + row * BLOCK_UNITS
        + UNIT_POS;
    #[unroll]
    for point in 0..comptime!(size.points()) {
        out[(first + comptime!(point * rows * BLOCK_UNITS)) as usize] = points[point as usize];
    }
}

/// What is fixed when the kernel that transforms tiles is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TilesKind {
    size: Size,
    /// Whether these are tiles of the gradient of the output and not of the pixels.
    is_gradient: bool,
    /// Whether the elements of the tiles are added up as well, which gives the gradient of the bias.
    has_totals: bool,
}

/// Loads a square of pixels from a channel that begins at `start`. What lies outside the image is 0. `y` and `x`
/// can be negative, which makes them larger than any image here.
#[cube]
fn load_square(
    images: &[f32],
    start: u32,
    height: u32,
    width: u32,
    y: u32,
    x: u32,
    is_there: bool,
    #[comptime] size: u32,
) -> Sequence<f32> {
    let mut pixels = Array::<f32>::new(comptime!((size * size) as usize));
    // Most tiles lie inside, and need no check for each pixel.
    let is_inside = y < height && y + (size - 1) < height && x < width && x + (size - 1) < width;
    if is_there && is_inside {
        let first = start + y * width + x;
        #[unroll]
        for i in 0..size {
            #[unroll]
            for j in 0..size {
                pixels[comptime!((i * size + j) as usize)] =
                    images[(first + i * width + j) as usize];
            }
        }
    } else {
        #[unroll]
        for i in 0..size {
            let is_row = is_there && y + i < height;
            #[unroll]
            for j in 0..size {
                let is_pixel = is_row && x + j < width;
                let place = select(is_pixel, start + (y + i) * width + x + j, 0u32);
                pixels[comptime!((i * size + j) as usize)] =
                    select(is_pixel, images[place as usize], 0.0f32);
            }
        }
    }
    let mut all = Sequence::<f32>::new();
    #[unroll]
    for i in 0..comptime!((size * size) as usize) {
        all.push(pixels[i]);
    }
    all
}

/// Evaluates the tiles of images at the points. A group has a block of channels and a block of tiles, which
/// are counted through all images. For each block of tiles, each block of channels and each point, the result
/// has 8 tiles for each of 8 channels.
///
/// `top` and `left` are the row and the column of the first pixel. They are negative with a padding, which
/// makes them larger than any image here.
#[cube(launch_unchecked)]
fn transform_tiles(
    images: &[f32],
    totals: &mut [f32],
    out: &mut [f32],
    first_block: u32,
    tiles: u32,
    down: u32,
    across: u32,
    channels: u32,
    channel_blocks: u32,
    height: u32,
    width: u32,
    top: u32,
    left: u32,
    #[comptime] kind: TilesKind,
) {
    let (row, lane) = (UNIT_POS / BLOCK, UNIT_POS % BLOCK);
    let channel = CUBE_POS_X * BLOCK + row;
    let block = first_block + CUBE_POS_Y;
    let tile = block * BLOCK + lane;
    let (image, place) = (tile / (down * across), tile % (down * across));
    let positions = comptime!(kind.size.positions());
    let first_y = place / across * positions + top;
    let first_x = place % across * positions + left;
    let is_there = tile < tiles && channel < channels;
    let start = (image * channels + channel) * height * width;

    let size = comptime!(if kind.is_gradient { positions } else { positions + 2 });
    let pixels = load_square(images, start, height, width, first_y, first_x, is_there, size);
    let transform =
        comptime!(if kind.is_gradient { Transform::Gradient } else { Transform::Pixels });
    let points = transform_square(&pixels, transform, kind.size);
    let first = (CUBE_POS_Y * channel_blocks + CUBE_POS_X) * comptime!(kind.size.step()) + UNIT_POS;
    #[unroll]
    for point in 0..comptime!(kind.size.points()) {
        out[(first + comptime!(point * BLOCK_UNITS)) as usize] = points[point as usize];
    }

    if kind.has_totals {
        let mut sums = Shared::<[f32]>::new_slice(BLOCK_UNITS as usize);
        let mut total = 0.0f32;
        #[unroll]
        for i in 0..comptime!((size * size) as usize) {
            total += pixels[i];
        }
        sums[UNIT_POS as usize] = total;
        sync_cube();
        if lane == 0 && channel < channels {
            #[unroll]
            for i in 1..BLOCK {
                total += sums[(UNIT_POS + i) as usize];
            }
            totals[(block * channels + channel) as usize] = total;
        }
    }
}

/// What is fixed when the kernels for the products are compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PointsKind {
    size: Size,
    /// The blocks of outputs and of tiles that a group computes.
    rows: u8,
    columns: u8,
    has_bias: bool,
    last: Last,
}

#[cube]
fn zeros() -> Block {
    Block::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::RowMajor,
        0.0f32,
    )
}

/// Multiplies the pixels and the weight at each point, adds up the input channels, and computes the outputs
/// from that. `pixels` and `weight` come from the two kernels above.
#[cube(launch_unchecked)]
fn multiply_points(
    pixels: &[f32],
    weight: &[f32],
    bias: &[f32],
    old: &[f32],
    out: &mut [f32],
    first_block: u32,
    blocks: u32,
    tiles: u32,
    down: u32,
    across: u32,
    input_blocks: u32,
    outputs: u32,
    height: u32,
    width: u32,
    limit: f32,
    #[comptime] kind: PointsKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let positions = comptime!(kind.size.positions());
    let all_points = comptime!(kind.size.points());
    let own_points = comptime!(kind.size.plane_points() as usize);
    let step = comptime!(kind.size.step());
    let first_point = PLANE_POS * comptime!(kind.size.plane_points());
    let mut weight_start = CUBE_POS_Y * input_blocks * comptime!(step * kind.rows as u32);
    weight_start += first_point * comptime!(kind.rows as u32 * BLOCK_UNITS);
    let own_block = CUBE_POS_X * comptime!(kind.columns as u32);
    let mut starts = Sequence::<u32>::new();
    #[unroll]
    for j in 0..columns {
        // Behind the last block, the last one is computed again and not written.
        let block = clamp_max(own_block + comptime!(j as u32), blocks - 1);
        starts.push(block * input_blocks * step + first_point * BLOCK_UNITS);
    }

    let mut sums = Sequence::<Block>::new();
    #[unroll]
    for _ in 0..own_points * rows * columns {
        sums.push(zeros());
    }
    for input in 0..input_blocks {
        #[unroll]
        for point in 0..own_points {
            let mut tiles = Sequence::<Block>::new();
            #[unroll]
            for j in 0..columns {
                let start = starts[j] + input * step + comptime!(point as u32 * BLOCK_UNITS);
                tiles.push(load_block(pixels, start, BLOCK, MatrixIdent::B, false));
            }
            #[unroll]
            for i in 0..rows {
                let place = comptime!((point * rows + i) as u32 * BLOCK_UNITS);
                let factors =
                    load_block(weight, weight_start + place, BLOCK, MatrixIdent::A, false);
                #[unroll]
                for j in 0..columns {
                    let sum = &sums[comptime!((point * rows + i) * columns + j)];
                    cmma::execute(&factors, &tiles[j], sum, sum);
                }
            }
        }
        weight_start += comptime!(step * kind.rows as u32);
    }

    // One element of a block of outputs and a block of tiles belongs to a thread.
    let element = UNIT_POS % BLOCK_UNITS;
    let column = UNIT_POS / BLOCK_UNITS;
    let block = own_block + column;
    let tile = (first_block + block) * BLOCK + element % BLOCK;
    let (image, place) = (tile / (down * across), tile % (down * across));
    let first_y = place / across * positions;
    let first_x = place % across * positions;
    let is_there = column < comptime!(kind.columns as u32) && block < blocks && tile < tiles;
    let mut shared = Shared::<[f32]>::new_slice(comptime!(step as usize * columns));
    #[unroll]
    for i in 0..rows {
        sync_cube();
        #[unroll]
        for point in 0..own_points {
            #[unroll]
            for j in 0..columns {
                let place = (first_point + comptime!(point as u32))
                    * comptime!(kind.columns as u32 * BLOCK_UNITS)
                    + comptime!(j as u32 * BLOCK_UNITS);
                let end = shared.len();
                let sum = &sums[comptime!((point * rows + i) * columns + j)];
                cmma::store(&mut shared[place as usize..end], sum, BLOCK, MatrixLayout::RowMajor);
            }
        }
        sync_cube();
        let output = (CUBE_POS_Y * comptime!(kind.rows as u32) + comptime!(i as u32)) * BLOCK
            + element / BLOCK;
        if is_there && output < outputs {
            let mut points = Sequence::<f32>::new();
            #[unroll]
            for point in 0..all_points {
                let place = UNIT_POS + comptime!(point * kind.columns as u32 * BLOCK_UNITS);
                points.push(shared[place as usize]);
            }
            let values = transform_square(&points, Transform::ToOutput, kind.size);
            let mut shift = 0.0f32;
            if kind.has_bias {
                shift = bias[output as usize];
            }
            let start = ((image * outputs + output) * height + first_y) * width + first_x;
            #[unroll]
            for y in 0..positions {
                if first_y + y < height {
                    #[unroll]
                    for x in 0..positions {
                        if first_x + x < width {
                            let place = start + y * width + x;
                            let mut value = values[comptime!((y * positions + x) as usize)];
                            if kind.has_bias {
                                value += shift;
                            }
                            out[place as usize] = finish::<f32>(value, old, place, limit, kind.last);
                        }
                    }
                }
            }
        }
    }
}

/// The blocks of channels, and those of tiles, that a group of [`convolve_small_tiles`] and
/// [`correlate_small_tiles`] has at the points at the same time. A thread evaluates one tile and channel.
const SMALL_CHANNELS: u32 = 2;
const SMALL_TILES: u32 = 2;
/// The threads of its groups, and the points for each plane.
const SMALL_UNITS: u32 = SMALL_CHANNELS * SMALL_TILES * BLOCK_UNITS;
const SMALL_POINTS: u32 = Size::Two.points() * TILE_UNITS / SMALL_UNITS;

/// Computes tiles of 2x2 positions. It does the same as [`transform_tiles`] and [`multiply_points`] do for
/// larger ones. The points of so few pixels take only some additions, so each group evaluates them itself, in
/// the memory that its threads share. That is faster than to write them for all groups.
#[cube(launch_unchecked)]
fn convolve_small_tiles(
    images: &[f32],
    weight: &[f32],
    bias: &[f32],
    old: &[f32],
    out: &mut [f32],
    first_block: u32,
    tiles: u32,
    down: u32,
    across: u32,
    inputs: u32,
    outputs: u32,
    height: u32,
    width: u32,
    out_height: u32,
    out_width: u32,
    top: u32,
    left: u32,
    limit: f32,
    #[comptime] kind: PointsKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let own_points = comptime!(SMALL_POINTS as usize);
    let positions = comptime!(Size::Two.positions());
    let all_points = comptime!(Size::Two.points());
    let input_blocks = inputs.div_ceil(BLOCK);
    let first_point = PLANE_POS * SMALL_POINTS;
    let weight_step = comptime!(Size::Two.step() * kind.rows as u32);
    let mut weight_start = CUBE_POS_Y * input_blocks * weight_step
        + first_point * comptime!(kind.rows as u32 * BLOCK_UNITS);

    // The tile of this thread, which stays the same from the pixels to the output.
    let (row, lane) = (UNIT_POS / BLOCK % BLOCK, UNIT_POS % BLOCK);
    let own_column = UNIT_POS / BLOCK_UNITS % SMALL_TILES;
    let part = UNIT_POS / comptime!(SMALL_TILES * BLOCK_UNITS);
    let tile = (first_block + CUBE_POS_X * SMALL_TILES + own_column) * BLOCK + lane;
    let (image, place) = (tile / (down * across), tile % (down * across));
    let first_y = place / across * positions;
    let first_x = place % across * positions;

    let mut shared = Shared::<[f32]>::new_slice(comptime!((all_points * SMALL_UNITS) as usize));
    let mut sums = Sequence::<Block>::new();
    #[unroll]
    for _ in 0..own_points * rows * columns {
        sums.push(zeros());
    }
    for step in 0..input_blocks.div_ceil(SMALL_CHANNELS) {
        let first_input = step * SMALL_CHANNELS;
        let channel = (first_input + part) * BLOCK + row;
        let is_there = tile < tiles && channel < inputs;
        let start = (image * inputs + channel) * height * width;
        let (y, x) = (first_y + top, first_x + left);
        let size = comptime!(positions + 2);
        let pixels = load_square(images, start, height, width, y, x, is_there, size);
        let points = transform_square(&pixels, Transform::Pixels, Size::Two);
        // The planes may still read the points of the step before.
        sync_cube();
        #[unroll]
        for point in 0..all_points {
            let place = UNIT_POS + comptime!(point * SMALL_UNITS);
            shared[place as usize] = points[point as usize];
        }
        sync_cube();
        #[unroll]
        for input in 0..SMALL_CHANNELS {
            if first_input + input < input_blocks {
                #[unroll]
                for point in 0..own_points {
                    let mut blocks = Sequence::<Block>::new();
                    #[unroll]
                    for j in 0..columns {
                        let start = (first_point + comptime!(point as u32)) * SMALL_UNITS
                            + comptime!((input * SMALL_TILES + j as u32) * BLOCK_UNITS);
                        blocks.push(load_block(&shared, start, BLOCK, MatrixIdent::B, false));
                    }
                    #[unroll]
                    for i in 0..rows {
                        let start =
                            weight_start + comptime!((point * rows + i) as u32 * BLOCK_UNITS);
                        let factors = load_block(weight, start, BLOCK, MatrixIdent::A, false);
                        #[unroll]
                        for j in 0..columns {
                            let sum = &sums[comptime!((point * rows + i) * columns + j)];
                            cmma::execute(&factors, &blocks[j], sum, sum);
                        }
                    }
                }
            }
            weight_start += weight_step;
        }
    }

    // As many blocks of outputs as there were of inputs find room for their points.
    let stage = comptime!(rows.min(SMALL_CHANNELS as usize));
    #[unroll]
    for first in 0..comptime!(rows / stage) {
        sync_cube();
        #[unroll]
        for point in 0..own_points {
            #[unroll]
            for i in 0..stage {
                #[unroll]
                for j in 0..columns {
                    let place = (first_point + comptime!(point as u32)) * SMALL_UNITS
                        + comptime!((i as u32 * SMALL_TILES + j as u32) * BLOCK_UNITS);
                    let end = shared.len();
                    let k = comptime!((point * rows + first * stage + i) * columns + j);
                    let to = &mut shared[place as usize..end];
                    cmma::store(to, &sums[k], BLOCK, MatrixLayout::RowMajor);
                }
            }
        }
        sync_cube();
        let block =
            CUBE_POS_Y * comptime!(kind.rows as u32) + comptime!((first * stage) as u32) + part;
        let output = block * BLOCK + row;
        if part < comptime!(stage as u32) && tile < tiles && output < outputs {
            let mut points = Sequence::<f32>::new();
            #[unroll]
            for point in 0..all_points {
                points.push(shared[(UNIT_POS + comptime!(point * SMALL_UNITS)) as usize]);
            }
            let values = transform_square(&points, Transform::ToOutput, Size::Two);
            let mut shift = 0.0f32;
            if kind.has_bias {
                shift = bias[output as usize];
            }
            let start = ((image * outputs + output) * out_height + first_y) * out_width + first_x;
            #[unroll]
            for y in 0..positions {
                if first_y + y < out_height {
                    #[unroll]
                    for x in 0..positions {
                        if first_x + x < out_width {
                            let place = start + y * out_width + x;
                            let mut value = values[comptime!((y * positions + x) as usize)];
                            if kind.has_bias {
                                value += shift;
                            }
                            out[place as usize] = finish::<f32>(value, old, place, limit, kind.last);
                        }
                    }
                }
            }
        }
    }
}

/// A sum and what it lost by rounding, so that both together are nearly exact.
type Exact = (f32, f32);

#[cube]
pub(super) fn add_exactly<F: Float>(a: (F,F), b: (F,F)) -> (F,F) {
    let sum = a.0 + b.0;
    let added = sum - a.0;
    let error = (a.0 - (sum - added)) + (b.0 - added);
    (sum, a.1 + b.1 + error)
}

/// Adds a number to one of several sums.
#[cube]
fn add_to_sum(sums: &mut Array<f32>, lost: &mut Array<f32>, i: usize, x: f32) {
    let sum = add_exactly::<f32>((sums[i], lost[i]), (x, 0.0f32));
    sums[i] = sum.0;
    lost[i] = sum.1;
}

/// The sum in one number. If it is not finite, it lost nothing.
#[cube]
pub(super) fn round_sum<F: Float>(x: (F,F)) -> F {
    x.0 + select(x.1.abs() <= F::max_value(), x.1, F::from_int(0))
}

/// The transposed way of [`Transform::Weight`] for tiles of 2 positions: from the points in a line to 3
/// elements. The halves are exact.
#[cube]
fn to_weight_line(x: &Sequence<Exact>) -> Sequence<Exact> {
    let sum = add_exactly::<f32>(x[1], x[2]);
    let difference = add_exactly::<f32>(x[1], (-x[2].0, -x[2].1));
    let half_sum = (0.5f32 * sum.0, 0.5f32 * sum.1);
    let mut y = Sequence::<Exact>::new();
    y.push(add_exactly::<f32>(x[0], half_sum));
    y.push((0.5f32 * difference.0, 0.5f32 * difference.1));
    y.push(add_exactly::<f32>(half_sum, x[3]));
    y
}

/// The 3x3 elements of a kernel from their sums at the points.
#[cube]
fn to_weight(sums: &Array<f32>, lost: &Array<f32>) -> Sequence<f32> {
    let mut columns = Sequence::<Exact>::new();
    #[unroll]
    for column in 0..4usize {
        let mut line = Sequence::<Exact>::new();
        #[unroll]
        for row in 0..4usize {
            let i = comptime!(row * 4 + column);
            line.push((sums[i], lost[i]));
        }
        let line = to_weight_line(&line);
        #[unroll]
        for row in 0..3usize {
            columns.push(line[row]);
        }
    }
    let mut elements = Sequence::<f32>::new();
    #[unroll]
    for row in 0..3usize {
        let mut line = Sequence::<Exact>::new();
        #[unroll]
        for column in 0..4usize {
            line.push(columns[comptime!(column * 3 + row)]);
        }
        let line = to_weight_line(&line);
        #[unroll]
        for column in 0..3usize {
            elements.push(round_sum::<f32>(line[column]));
        }
    }
    elements
}

/// The blocks of tiles in a short sum of [`correlate_points`], which the hardware adds up. With half as many,
/// the gradient of a large weight takes a tenth more time. A short sum of [`correlate_small_tiles`] has the
/// blocks that a group evaluates at once, [`SMALL_TILES`].
const SHORT: u32 = 4;

/// What is fixed when a kernel for the gradient of the weight is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CorrelationKind {
    /// The blocks of outputs and of inputs that a group computes.
    rows: u8,
    columns: u8,
    /// Whether [`correlate_points`] goes on with the sums that are there.
    has_old: bool,
    /// Whether it writes what the sums lost by rounding as well.
    is_last: bool,
    /// Whether [`correlate_small_tiles`] computes the gradient of the bias as well.
    has_bias: bool,
}

/// Multiplies the gradient of the output and the pixels at each point, and adds up the tiles. A group has
/// one point, and one of the parts of the tiles. For each part, each point, and each block of outputs and
/// inputs, the result has the 8x8 elements of the block. After the sums of all parts comes what they lost by
/// rounding, which only the last command writes. That takes time for a large weight, and there are few
/// commands.
#[cube(launch_unchecked)]
fn correlate_points(
    grad: &[f32],
    pixels: &[f32],
    out: &mut [f32],
    blocks: u32,
    parts: u32,
    output_blocks: u32,
    input_blocks: u32,
    #[comptime] kind: CorrelationKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let column_tiles = input_blocks.div_ceil(comptime!(kind.columns as u32));
    let row_tiles = output_blocks.div_ceil(comptime!(kind.rows as u32));
    // Neighbouring groups read the same pixels.
    let point = CUBE_POS_X / (row_tiles * column_tiles);
    let tile = CUBE_POS_X % (row_tiles * column_tiles);
    let own_row = tile / column_tiles * comptime!(kind.rows as u32);
    let own_column = tile % column_tiles * comptime!(kind.columns as u32);
    // The last tile starts earlier, so that it ends with the weight.
    let first_row = clamp_max(own_row, output_blocks - comptime!(kind.rows as u32));
    let first_column = clamp_max(own_column, input_blocks - comptime!(kind.columns as u32));
    let all_points = comptime!(Size::Two.points());
    let step = comptime!(Size::Two.step());

    // A thread has some elements of each block.
    let own_elements = comptime!((BLOCK_UNITS / TILE_UNITS) as usize);
    let count = comptime!(rows * columns * own_elements);
    let lost_start = parts * all_points * output_blocks * input_blocks * BLOCK_UNITS;
    let mut places = Sequence::<u32>::new();
    let mut sums = Array::<f32>::new(count);
    let mut lost = Array::<f32>::new(count);
    #[unroll]
    for i in 0..rows {
        #[unroll]
        for j in 0..columns {
            let place = (CUBE_POS_Y * all_points + point) * output_blocks;
            let place = (place + first_row + comptime!(i as u32)) * input_blocks;
            let place = (place + first_column + comptime!(j as u32)) * BLOCK_UNITS + UNIT_POS;
            places.push(place);
            #[unroll]
            for k in 0..own_elements {
                let own = comptime!((i * columns + j) * own_elements + k);
                if kind.has_old {
                    sums[own] = out[(place + comptime!(k as u32 * TILE_UNITS)) as usize];
                } else {
                    sums[own] = 0.0f32;
                }
                lost[own] = 0.0f32;
            }
        }
    }

    let mut shared = Shared::<[f32]>::new_slice(comptime!(rows * columns * BLOCK_UNITS as usize));
    let first = CUBE_POS_Y * blocks / parts;
    let end = (CUBE_POS_Y + 1) * blocks / parts;
    for short_start in range_stepped(first, end, SHORT) {
        let mut short_sums = Sequence::<Block>::new();
        #[unroll]
        for _ in 0..rows * columns {
            short_sums.push(zeros());
        }
        for block in short_start..clamp_max(short_start + SHORT, end) {
            let grad_start = (block * output_blocks + first_row) * step + point * BLOCK_UNITS;
            let pixel_start = (block * input_blocks + first_column) * step + point * BLOCK_UNITS;
            let mut grads = Sequence::<Block>::new();
            #[unroll]
            for i in 0..rows {
                let start = grad_start + comptime!(i as u32 * step);
                grads.push(load_block(grad, start, BLOCK, MatrixIdent::A, false));
            }
            #[unroll]
            for j in 0..columns {
                let start = pixel_start + comptime!(j as u32 * step);
                let tiles = load_block(pixels, start, BLOCK, MatrixIdent::B, true);
                #[unroll]
                for i in 0..rows {
                    let sum = &short_sums[comptime!(i * columns + j)];
                    cmma::execute(&grads[i], &tiles, sum, sum);
                }
            }
        }
        sync_cube();
        #[unroll]
        for i in 0..rows * columns {
            let start = comptime!(i * BLOCK_UNITS as usize);
            let end = shared.len();
            cmma::store(&mut shared[start..end], &short_sums[i], BLOCK, MatrixLayout::RowMajor);
        }
        sync_cube();
        #[unroll]
        for i in 0..count {
            let short = shared[(UNIT_POS + comptime!(i as u32 * TILE_UNITS)) as usize];
            add_to_sum(&mut sums, &mut lost, i, short);
        }
    }

    #[unroll]
    for i in 0..rows {
        #[unroll]
        for j in 0..columns {
            let is_own = first_row + comptime!(i as u32) >= own_row
                && first_column + comptime!(j as u32) >= own_column;
            if is_own {
                #[unroll]
                for k in 0..own_elements {
                    let own = comptime!((i * columns + j) * own_elements + k);
                    let place =
                        places[comptime!(i * columns + j)] + comptime!(k as u32 * TILE_UNITS);
                    if kind.is_last {
                        out[place as usize] = sums[own];
                        out[(lost_start + place) as usize] = lost[own];
                    } else {
                        out[place as usize] = round_sum::<f32>((sums[own], lost[own]));
                    }
                }
            }
        }
    }
}

/// Adds up the lines from [`correlate_points`], which are the sums of all parts and what they lost, and
/// computes the elements of the weight. A group has an 8x8 block of outputs and inputs.
#[cube(launch_unchecked)]
fn finish_weight(
    points: &[f32],
    out: &mut [f32],
    lines: u32,
    outputs: u32,
    inputs: u32,
    output_blocks: u32,
    input_blocks: u32,
) {
    let all_points = comptime!(Size::Two.points());
    let output = CUBE_POS_Y * BLOCK + UNIT_POS / BLOCK;
    let input = CUBE_POS_X * BLOCK + UNIT_POS % BLOCK;
    if output < outputs && input < inputs {
        let point_step = output_blocks * input_blocks * BLOCK_UNITS;
        let first = (CUBE_POS_Y * input_blocks + CUBE_POS_X) * BLOCK_UNITS + UNIT_POS;
        let mut sums = Array::<f32>::new(all_points as usize);
        let mut lost = Array::<f32>::new(all_points as usize);
        #[unroll]
        for point in 0..all_points {
            sums[point as usize] = points[(first + point * point_step) as usize];
            lost[point as usize] = 0.0f32;
        }
        for line in 1..lines {
            #[unroll]
            for point in 0..all_points {
                let place = first + (line * all_points + point) * point_step;
                add_to_sum(&mut sums, &mut lost, point as usize, points[place as usize]);
            }
        }
        let elements = to_weight(&sums, &lost);
        let start = (output * inputs + input) * 9;
        #[unroll]
        for i in 0..9 {
            out[(start + i) as usize] = elements[i as usize];
        }
    }
}

/// Does the same as the kernels above for up to 2x2 blocks of the weight, without memory for the points. A
/// thread evaluates a tile of the gradient and one of the pixels, and adds up an element of the weight at all
/// points. A group has one of the parts of the tiles. A part of the result has the elements of the weight and
/// then those of the bias.
#[cube(launch_unchecked)]
fn correlate_small_tiles(
    grad: &[f32],
    pixels: &[f32],
    out: &mut [f32],
    first_part: u32,
    parts: u32,
    part_size: u32,
    tiles: u32,
    down: u32,
    across: u32,
    inputs: u32,
    outputs: u32,
    height: u32,
    width: u32,
    out_height: u32,
    out_width: u32,
    top: u32,
    left: u32,
    #[comptime] kind: CorrelationKind,
) {
    let rows = comptime!(kind.rows as u32);
    let columns = comptime!(kind.columns as u32);
    let positions = comptime!(Size::Two.positions());
    let all_points = comptime!(Size::Two.points());
    let output_blocks = outputs.div_ceil(BLOCK);
    let input_blocks = inputs.div_ceil(BLOCK);
    let column_tiles = input_blocks.div_ceil(columns);
    let own_row = CUBE_POS_X / column_tiles * rows;
    let own_column = CUBE_POS_X % column_tiles * columns;
    // The last tile starts earlier, so that it ends with the weight.
    let first_row = clamp_max(own_row, output_blocks - rows);
    let first_column = clamp_max(own_column, input_blocks - columns);

    let first_point = PLANE_POS * SMALL_POINTS;
    let element = UNIT_POS % BLOCK_UNITS;
    let (row, lane) = (element / BLOCK, element % BLOCK);
    let own_channels = UNIT_POS / BLOCK_UNITS % SMALL_CHANNELS;
    let own_tiles = UNIT_POS / comptime!(SMALL_CHANNELS * BLOCK_UNITS);
    let output = (first_row + own_channels) * BLOCK + row;
    let input = (first_column + own_channels) * BLOCK + row;
    let is_output = own_channels < rows && output < outputs;
    let is_input = own_channels < columns && input < inputs;

    let own_part = first_part + CUBE_POS_Y;
    let blocks = tiles.div_ceil(BLOCK);
    let first = own_part * blocks / parts;
    let end = (own_part + 1) * blocks / parts;
    // Division is slow, so a thread gets from a tile to its next one by additions.
    let first_tile = (first + own_tiles) * BLOCK + lane;
    let mut image = first_tile / (down * across);
    let mut tile_y = first_tile % (down * across) / across;
    let mut tile_x = first_tile % across;
    let step = comptime!(SMALL_TILES * BLOCK);
    let step_images = step / (down * across);
    let step_y = step % (down * across) / across;
    let step_x = step % across;

    // At each point, the tiles of the gradient come first, and then those of the pixels.
    let point_step = comptime!(2 * SMALL_UNITS);
    let mut shared = Shared::<[f32]>::new_slice(comptime!((all_points * point_step) as usize));
    let mut sums = Array::<f32>::new(all_points as usize);
    let mut lost = Array::<f32>::new(all_points as usize);
    #[unroll]
    for point in 0..all_points as usize {
        sums[point] = 0.0f32;
        lost[point] = 0.0f32;
    }
    let mut total = Array::<f32>::new(1usize);
    let mut total_lost = Array::<f32>::new(1usize);
    total[0] = 0.0f32;
    total_lost[0] = 0.0f32;
    let has_total = kind.has_bias && own_column == 0 && own_tiles == 0 && lane == 0 && is_output;

    for block in range_stepped(first, end, SMALL_TILES) {
        let mut short_sums = Sequence::<Block>::new();
        #[unroll]
        for _ in 0..comptime!((SMALL_POINTS * rows * columns) as usize) {
            short_sums.push(zeros());
        }
        let is_there = block + own_tiles < end && (block + own_tiles) * BLOCK + lane < tiles;
        let (y, x) = (tile_y * positions, tile_x * positions);
        let start = (image * outputs + output) * out_height * out_width;
        let is_tile = is_there && is_output;
        let square = load_square(grad, start, out_height, out_width, y, x, is_tile, positions);
        let grad_points = transform_square(&square, Transform::Gradient, Size::Two);
        let start = (image * inputs + input) * height * width;
        let (y, x) = (y + top, x + left);
        let is_tile = is_there && is_input;
        let size = comptime!(positions + 2);
        let square = load_square(pixels, start, height, width, y, x, is_tile, size);
        let pixel_points = transform_square(&square, Transform::Pixels, Size::Two);
        tile_x += step_x;
        let is_behind = tile_x >= across;
        tile_x -= select(is_behind, across, 0u32);
        tile_y += step_y + u32::cast_from(is_behind);
        let is_below = tile_y >= down;
        tile_y -= select(is_below, down, 0u32);
        image += step_images + u32::cast_from(is_below);

        // The planes may still read the points of the step before.
        sync_cube();
        #[unroll]
        for point in 0..all_points {
            let place = UNIT_POS + comptime!(point * point_step);
            shared[place as usize] = grad_points[point as usize];
            shared[(place + SMALL_UNITS) as usize] = pixel_points[point as usize];
        }
        sync_cube();
        if has_total {
            // At the point (1, 1), a tile of the gradient is the sum of its elements.
            let first = UNIT_POS + comptime!(5 * point_step);
            let mut short = 0.0f32;
            #[unroll]
            for i in 0..SMALL_TILES {
                #[unroll]
                for j in 0..BLOCK {
                    let place = first + comptime!(i * SMALL_CHANNELS * BLOCK_UNITS + j);
                    short += shared[place as usize];
                }
            }
            add_to_sum(&mut total, &mut total_lost, 0usize, short);
        }
        #[unroll]
        for point in 0..SMALL_POINTS {
            #[unroll]
            for i in 0..SMALL_TILES {
                let start = (first_point + point) * point_step
                    + comptime!(i * SMALL_CHANNELS * BLOCK_UNITS);
                let mut grads = Sequence::<Block>::new();
                #[unroll]
                for row in 0..rows {
                    let start = start + comptime!(row * BLOCK_UNITS);
                    grads.push(load_block(&shared, start, BLOCK, MatrixIdent::A, false));
                }
                #[unroll]
                for column in 0..columns {
                    let start = start + comptime!(SMALL_UNITS + column * BLOCK_UNITS);
                    let tiles = load_block(&shared, start, BLOCK, MatrixIdent::B, true);
                    #[unroll]
                    for row in 0..rows {
                        let k = comptime!(((point * rows + row) * columns + column) as usize);
                        let sum = &short_sums[k];
                        cmma::execute(&grads[row as usize], &tiles, sum, sum);
                    }
                }
            }
        }
        sync_cube();
        #[unroll]
        for point in 0..SMALL_POINTS {
            #[unroll]
            for i in 0..comptime!(rows * columns) {
                let place = (first_point + point) * SMALL_UNITS + comptime!(i * BLOCK_UNITS);
                let end = shared.len();
                let sum = &short_sums[comptime!((point * rows * columns + i) as usize)];
                let to = &mut shared[place as usize..end];
                cmma::store(to, sum, BLOCK, MatrixLayout::RowMajor);
            }
        }
        sync_cube();
        if UNIT_POS < comptime!(rows * columns * BLOCK_UNITS) {
            #[unroll]
            for point in 0..all_points {
                let short = shared[(UNIT_POS + comptime!(point * SMALL_UNITS)) as usize];
                add_to_sum(&mut sums, &mut lost, point as usize, short);
            }
        }
    }

    let start = own_part * part_size;
    let block_row = first_row + UNIT_POS / BLOCK_UNITS / columns;
    let block_column = first_column + UNIT_POS / BLOCK_UNITS % columns;
    let (to, from) = (block_row * BLOCK + row, block_column * BLOCK + lane);
    let is_own = UNIT_POS < comptime!(rows * columns * BLOCK_UNITS)
        && block_row >= own_row
        && block_column >= own_column;
    if is_own && to < outputs && from < inputs {
        let elements = to_weight(&sums, &lost);
        let start = start + (to * inputs + from) * 9;
        #[unroll]
        for i in 0..9 {
            out[(start + i) as usize] = elements[i as usize];
        }
    }
    if has_total && first_row + own_channels >= own_row {
        out[(start + outputs * inputs * 9 + output) as usize] =
            round_sum::<f32>((total[0], total_lost[0]));
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TransformWeight {
    size: Size,
    rows: u8,
    is_reversed: bool,
}

impl Kernel for TransformWeight {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(transform_weight::TransformWeight::new(
            target.settings([BLOCK_UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            (),
            (),
            (),
            (),
            (),
            self.rows.into(),
            self.is_reversed,
            self.size,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TransformTiles(TilesKind);

impl Kernel for TransformTiles {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(transform_tiles::TransformTiles::new(
            target.settings([BLOCK_UNITS, 1, 1]),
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
            self.0,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MultiplyPoints(PointsKind);

impl Kernel for MultiplyPoints {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let planes = self.0.size.points() / self.0.size.plane_points();
        Box::new(multiply_points::MultiplyPoints::new(
            target.settings([TILE_UNITS * planes, 1, 1]),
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
            self.0,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CorrelatePoints(CorrelationKind);

impl Kernel for CorrelatePoints {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(correlate_points::CorrelatePoints::new(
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
            self.0,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FinishWeight;

impl Kernel for FinishWeight {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(finish_weight::FinishWeight::new(
            target.settings([BLOCK_UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            (),
            (),
            (),
            (),
            (),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CorrelateSmallTiles(CorrelationKind);

impl Kernel for CorrelateSmallTiles {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(correlate_small_tiles::CorrelateSmallTiles::new(
            target.settings([SMALL_UNITS, 1, 1]),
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
            self.0,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SmallTiles(PointsKind);

impl Kernel for SmallTiles {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(convolve_small_tiles::ConvolveSmallTiles::new(
            target.settings([SMALL_UNITS, 1, 1]),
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
            (),
            (),
            self.0,
        ))
    }
}

/// So many numbers at the points are computed at once at most, for the pixels or the gradient of the output.
const PART: i64 = 1 << 22;

/// A convolution has at most so many parts, each of which takes two commands. All commands have to wait when
/// `relu` comes, so that it can be joined with them ([`crate::joining`]).
const MAX_CONVOLUTION_PARTS: i64 = (MAX_EXPECTED as i64 - 1) / 2;

/// Up to so many outputs, [`convolve_small_tiles`] is faster than two kernels.
const MAX_SINGLE_OUTPUTS: i64 = 64;

/// With more channels to add up, the tiles have 2x2 positions, which is slower and more exact.
const MAX_CHANNELS: i64 = 32;

/// With fewer tiles of 4x4, evaluating the weight at the points costs more than it saves.
const MIN_TILES: i64 = 8;

/// With fewer channels, most of a block would be empty.
const MIN_CHANNELS: i64 = 4;

/// From so many pairs of an input and an output channel on, it is faster to write the points for all groups
/// than to let each one evaluate the tiles that it needs for the gradient of the weight.
const MIN_PAIRS: i64 = 6144;

/// The groups of [`correlate_points`] and of [`correlate_small_tiles`] that keep a GPU busy.
const BUSY_GROUPS: i64 = 256;
const BUSY_SMALL_GROUPS: i64 = 64;

const BLOCK_SIZE: i64 = BLOCK as i64;

/// The tiles of all images, in blocks of 8.
struct Tiles {
    size: Size,
    down: i64,
    across: i64,
    count: i64,
    blocks: i64,
}

impl Tiles {
    fn new(size: Size, images: i64, output: [i64; 2]) -> Tiles {
        let [down, across] = output.map(|length| count_of(length, size.positions().into()));
        let count = images * down * across;
        Tiles { size, down, across, count, blocks: count_of(count, BLOCK_SIZE) }
    }
}

/// Images that are evaluated at the points in parts.
struct Images<'a> {
    images: &'a Tensor,
    tiles: &'a Tiles,
    channels: i64,
    size: [i64; 2],
    padding: [i64; 2],
    is_gradient: bool,
}

impl Images<'_> {
    fn channel_blocks(&self) -> i64 {
        count_of(self.channels, BLOCK_SIZE)
    }

    /// The elements of a block of tiles.
    fn step(&self) -> i64 {
        self.channel_blocks() * i64::from(self.tiles.size.step())
    }

    /// Evaluates some blocks of tiles.
    fn transform(
        &self,
        first: i64,
        blocks: i64,
        totals: Option<&Tensor>,
        out: &Tensor,
    ) -> Result<()> {
        let Images { images, tiles, channels, size: [height, width], padding, is_gradient } = *self;
        let kernel = TransformTiles(TilesKind {
            size: tiles.size,
            is_gradient,
            has_totals: totals.is_some(),
        });
        let numbers = [
            first,
            tiles.count,
            tiles.down,
            tiles.across,
            channels,
            self.channel_blocks(),
            height,
            width,
            before(padding[0]),
            before(padding[1]),
        ];
        let groups = [self.channel_blocks(), blocks, 1];
        match totals {
            Some(totals) => push_all(&kernel, groups, &[images], &[totals, out], None, &numbers),
            // The kernel does not look at the second buffer.
            None => push_all(&kernel, groups, &[images, images], &[out], None, &numbers),
        }
    }
}

fn is_plain(shape: &Shape) -> bool {
    shape.kernel == [3, 3]
        && shape.stride == [1, 1]
        && shape.dilation == [1, 1]
        && shape.groups == 1
        && Tiles::new(Size::Four, shape.images, shape.output).count >= MIN_TILES
}

/// Whether [`convolve`] is faster than products of the pixels themselves. With few outputs, the time for the
/// memory of the transformed pixels is more than that for the products.
pub(super) fn fits(shape: &Shape) -> bool {
    is_plain(shape) && shape.outputs > BLOCK_SIZE
}

/// Whether [`weight_gradient`] is faster than products of the pixels themselves.
pub(super) fn fits_weight(shape: &Shape) -> bool {
    is_plain(shape) && shape.inputs >= MIN_CHANNELS && shape.outputs >= MIN_CHANNELS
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
    let Shape { images, inputs, outputs, .. } = *shape;
    // The kernel of a gradient reaches over the borders by what the padding leaves of it.
    let padding = shape.padding.map(|padding| if is_transposed { 2 - padding } else { padding });
    let size = if inputs <= MAX_CHANNELS { Size::Four } else { Size::Two };
    let tiles = Tiles::new(size, images, shape.output);
    let input_blocks = count_of(inputs, BLOCK_SIZE);
    // One command does it all if few groups evaluate the same tiles.
    let is_single = size == Size::Two && outputs <= MAX_SINGLE_OUTPUTS;
    let (rows, columns) = match size {
        Size::Two => (blocks_for(outputs), if is_single { SMALL_TILES as u8 } else { 4 }),
        Size::Four => (blocks_for(outputs).min(2), 3),
    };
    let kind = PointsKind { size, rows, columns, has_bias: bias.is_some(), last: Last::Nothing };
    let output_tiles = count_of(outputs, i64::from(rows) * BLOCK_SIZE);

    let row_blocks = output_tiles * i64::from(rows);
    let factors = scratch(out, row_blocks * input_blocks * i64::from(size.step()))?;
    let kernel = TransformWeight { size, rows, is_reversed: is_transposed };
    let numbers = [inputs, outputs, input_blocks, shape.output_step, shape.input_step];
    push_all(&kernel, [input_blocks, row_blocks, 1], &[weight], &[&factors], None, &numbers)?;

    let columns = i64::from(columns);
    let [out_height, out_width] = shape.output;
    // Without a bias, the kernels do not look at the buffer, nor at the one after it.
    let (shift, old) = (bias.unwrap_or(weight), weight);
    if is_single {
        let [height, width] = shape.input;
        let work = BLOCK_SIZE * i64::from(size.points()) * inputs * outputs;
        let part = (MAX_WORK[0] / work / columns).max(1) * columns;
        for first in (0..tiles.blocks).step_by(part as usize) {
            let numbers = [
                first,
                tiles.count,
                tiles.down,
                tiles.across,
                inputs,
                outputs,
                height,
                width,
                out_height,
                out_width,
                before(padding[0]),
                before(padding[1]),
            ];
            let groups = [count_of(part.min(tiles.blocks - first), columns), output_tiles, 1];
            let inputs = [input, &factors, shift, old];
            push_all(&SmallTiles(kind), groups, &inputs, &[out], Some(0.0), &numbers)?;
        }
        return Ok(());
    }

    let pixels = Images {
        images: input,
        tiles: &tiles,
        channels: inputs,
        size: shape.input,
        padding,
        is_gradient: false,
    };
    let part = (PART / pixels.step()).max(count_of(tiles.blocks, MAX_CONVOLUTION_PARTS));
    let part = (count_of(part, columns) * columns).min(tiles.blocks);
    let points = scratch(out, part * pixels.step())?;
    queue(out.device())?.expect(2 * count_of(tiles.blocks, part) as usize);
    for first in (0..tiles.blocks).step_by(part as usize) {
        let blocks = part.min(tiles.blocks - first);
        pixels.transform(first, blocks, None, &points)?;
        let numbers = [
            first,
            blocks,
            tiles.count,
            tiles.down,
            tiles.across,
            input_blocks,
            outputs,
            out_height,
            out_width,
        ];
        let groups = [count_of(blocks, columns), output_tiles, 1];
        let inputs = [&points, &factors, shift, old];
        push_all(&MultiplyPoints(kind), groups, &inputs, &[out], Some(0.0), &numbers)?;
    }
    Ok(())
}

/// See [`crate::native::last_step`].
pub(super) fn add_last_step(convolution: Half, step: LastStep) -> Option<Pair> {
    let Half { kernel, groups, words, .. } = convolution;
    let with_last = |kind: &PointsKind| PointsKind { last: step.last, ..*kind };
    // The tiles of all images and those of one, and the elements of an image.
    let (kernel, columns, [first, tiles, down, across], elements) =
        if let Some(MultiplyPoints(kind)) = kernel.as_any().downcast_ref() {
            let &[first, _, tiles, down, across, _, outputs, height, width] = words else {
                return None;
            };
            let kernel = MultiplyPoints(with_last(kind)).to_shared();
            (kernel, kind.columns, [first, tiles, down, across], outputs * height * width)
        } else if let Some(SmallTiles(kind)) = kernel.as_any().downcast_ref() {
            let &[first, tiles, down, across, _, outputs, _, _, height, width, _, _] = words else {
                return None;
            };
            let kernel = SmallTiles(with_last(kind)).to_shared();
            (kernel, kind.columns, [first, tiles, down, across], outputs * height * width)
        } else {
            return None;
        };
    if step.count != tiles / (down * across) * elements {
        return None;
    }
    let all = tiles.div_ceil(BLOCK);
    let end = (first + groups[0] * u32::from(columns)).min(all);
    use Access::{Read, Write};
    use Side::{After, Before};
    Some(Pair {
        kernel,
        groups,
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
        part: Part { first, end, all },
    })
}

/// The gradients of the weight and the bias.
pub(super) fn weight_gradient(
    shape: &Shape,
    grad: &Tensor,
    input: &Tensor,
    out: &Tensor,
    bias: Option<&Tensor>,
) -> Result<()> {
    let tiles = Tiles::new(Size::Two, shape.images, shape.output);
    if shape.inputs * shape.outputs < MIN_PAIRS {
        return small_weight_gradient(shape, &tiles, grad, input, out, bias);
    }
    let Shape { inputs, outputs, .. } = *shape;
    let grads = Images {
        images: grad,
        tiles: &tiles,
        channels: outputs,
        size: shape.output,
        padding: [0, 0],
        is_gradient: true,
    };
    let pixels = Images {
        images: input,
        tiles: &tiles,
        channels: inputs,
        size: shape.input,
        padding: shape.padding,
        is_gradient: false,
    };
    let (output_blocks, input_blocks) = (grads.channel_blocks(), pixels.channel_blocks());
    let (rows, columns) =
        (blocks_within(output_blocks * BLOCK_SIZE), blocks_within(input_blocks * BLOCK_SIZE));
    let part = (PART / (grads.step() + pixels.step())).clamp(1, tiles.blocks);

    let points = i64::from(Size::Two.points());
    let groups =
        points * count_of(output_blocks, rows.into()) * count_of(input_blocks, columns.into());
    let elements = output_blocks * input_blocks * i64::from(BLOCK_UNITS);
    let parts = count_of(BUSY_GROUPS, groups).min(part);
    let lines = 2 * parts;
    let sums = empty_like(out, &[lines, points, elements])?;
    let grad_points = empty_like(grad, &[part, grads.step()])?;
    let pixel_points = empty_like(input, &[part, pixels.step()])?;
    let totals = match bias {
        Some(bias) => Some(empty_like(bias, &[tiles.blocks, outputs])?),
        None => None,
    };
    for first in (0..tiles.blocks).step_by(part as usize) {
        let blocks = part.min(tiles.blocks - first);
        grads.transform(first, blocks, totals.as_ref(), &grad_points)?;
        pixels.transform(first, blocks, None, &pixel_points)?;
        let is_last = first + blocks == tiles.blocks;
        let has_old = first > 0;
        let kind = CorrelationKind { rows, columns, has_old, is_last, has_bias: false };
        let numbers = [blocks, parts, output_blocks, input_blocks];
        let inputs = [&grad_points, &pixel_points];
        push_all(&CorrelatePoints(kind), [groups, parts, 1], &inputs, &[&sums], None, &numbers)?;
    }
    let numbers = [lines, outputs, inputs, output_blocks, input_blocks];
    push_all(&FinishWeight, [input_blocks, output_blocks, 1], &[&sums], &[out], None, &numbers)?;
    if let (Some(bias), Some(totals)) = (bias, totals) {
        ops::sum_intlist_out::call(&totals, Some(&[0]), false, None, bias)?;
    }
    Ok(())
}

/// The same with [`correlate_small_tiles`].
fn small_weight_gradient(
    shape: &Shape,
    tiles: &Tiles,
    grad: &Tensor,
    input: &Tensor,
    out: &Tensor,
    bias: Option<&Tensor>,
) -> Result<()> {
    let Shape { inputs, outputs, input: [height, width], .. } = *shape;
    let [out_height, out_width] = shape.output;
    let (output_blocks, input_blocks) =
        (count_of(outputs, BLOCK_SIZE), count_of(inputs, BLOCK_SIZE));
    let rows = output_blocks.min(SMALL_CHANNELS.into());
    let columns = input_blocks.min(SMALL_CHANNELS.into());
    let groups = count_of(output_blocks, rows) * count_of(input_blocks, columns);

    // The products for a block of tiles.
    let work = i64::from(Size::Two.step()) * BLOCK_SIZE * output_blocks * input_blocks;
    let commands = count_of(tiles.blocks * work, MAX_WORK[0]);
    let steps = count_of(tiles.blocks, SMALL_TILES.into());
    let parts = count_parts(shape, groups, BUSY_SMALL_GROUPS, steps).max(commands);
    let weights = shape.weights();
    let part_size = weights + if bias.is_some() { outputs } else { 0 };
    let is_direct = parts == 1 && bias.is_none();
    let sums = if is_direct { out.shallow_clone() } else { empty_like(out, &[parts, part_size])? };
    let (rows, columns) = (rows as u8, columns as u8);
    let has_bias = bias.is_some();
    let kind = CorrelationKind { rows, columns, has_old: false, is_last: true, has_bias };
    let step = parts / commands;
    for first in (0..parts).step_by(step as usize) {
        let numbers = [
            first,
            parts,
            part_size,
            tiles.count,
            tiles.down,
            tiles.across,
            inputs,
            outputs,
            height,
            width,
            out_height,
            out_width,
            before(shape.padding[0]),
            before(shape.padding[1]),
        ];
        let groups = [groups, step.min(parts - first), 1];
        push_all(&CorrelateSmallTiles(kind), groups, &[grad, input], &[&sums], None, &numbers)?;
    }
    if is_direct {
        return Ok(());
    }
    add_parts(&ops::narrow::call(&sums, 1, 0, weights)?, out)?;
    match bias {
        Some(bias) => add_parts(&ops::narrow::call(&sums, 1, weights, outputs)?, bias),
        None => Ok(()),
    }
}
