// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Attention.mm (missing: _scaled_dot_product_attention_math_for_mps, which other operators stand for)
//   replaced aten/src/ATen/native/mps/kernels/Attention.metal

//! Attention without the matrix of all scores.
//!
//! These are the kernels of `_scaled_dot_product_efficient_attention` and its backward operator, which the
//! original only has for CUDA. They have no dropout and no gradient of the mask; such calls go to
//! `_scaled_dot_product_attention_math`.
//!
//! One plane of 32 threads works on a tile of places of the query and one of the key at a time. Their scores
//! are in threadgroup memory, with a row for each place of the query. A thread has a row, or shares it with
//! others. The products are made of blocks of 8x8 elements, as in [`super::linear_algebra`].
//!
//! - The kernel for the output keeps the largest score of each row and the sum of the exponentials relative
//!   to it. If a later tile has a larger score, the sum and the output so far are scaled.
//! - The backward operator makes the scores again, and turns them into probabilities with the logarithms of
//!   the sums. One kernel computes the gradient of a tile of the query, and another one those of a tile of
//!   the key and the value.
//!
//! The tile for which a group computes a result is narrow, and the one that it goes through is wide
//! ([`NARROW`], [`WIDE`]). Then the group needs little threadgroup memory, and many of them run on a core at
//! the same time.
//!
//! Tiles do not have to fit. If there are enough places for one, the last tile starts earlier, and what a
//! tile before has done already counts as hidden. Otherwise, and if the elements of a place are no multiple
//! of 8, the blocks are filled up with zeros in threadgroup memory.
//!
//! Devices without such blocks, and heads with more than [`MAX_WIDTH`] elements, use other operators.

use super::elem::{Elem, is_nan};
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::stream::queue;
use cubecl::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use torch2rust_aten::native::transformers::attention::{
    AttentionBackwardInputs, AttentionGrads, AttentionInputs, attention_backward_by_parts,
    attention_by_parts,
};
use torch2rust_aten::{KernelOperands, Tensor};
use torch2rust_c10::{Access, Result, torch_check};

/// Rows and columns of a block that the hardware multiplies.
const BLOCK: u32 = 8;
/// The threads of a plane.
const UNITS: u32 = 32;
/// The blocks of the tile for which a group computes a result, and of the one that it goes through.
const NARROW: u32 = 1;
const WIDE: u32 = 4;
/// The same for a key with at least [`LONG`] places, as far as a group goes through that.
const WIDEST: u32 = 8;
const LONG: u32 = 256;
/// The most elements of a place, so that few kernels are compiled.
const MAX_WIDTH: u32 = 168;

type Block = cmma::Matrix<f32>;

/// What is fixed when a kernel is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Kind {
    /// The blocks of a tile of the query, and of one of the key. A tile of the query has at most as many
    /// places as there are threads.
    rows: u32,
    columns: u32,
    /// Room for the elements of a place, a multiple of [`BLOCK`].
    width: u32,
    /// Whether tiles are filled up with zeros.
    is_filled: bool,
    has_mask: bool,
    is_causal: bool,
}

impl Kind {
    /// Elements of the memory in which either of the tiles is filled up.
    fn room_to_fill(&self) -> usize {
        let blocks = self.rows.max(self.columns);
        if self.is_filled { (blocks * BLOCK * BLOCK) as usize } else { 1 }
    }

    /// The places of a tile of the query, and of one of the key.
    fn row_count(&self) -> u32 {
        self.rows * BLOCK
    }

    fn column_count(&self) -> u32 {
        self.columns * BLOCK
    }

    fn scores(&self) -> usize {
        (self.row_count() * self.column_count()) as usize
    }

    /// How many threads share a row of the scores.
    fn lanes(&self) -> u32 {
        UNITS / self.row_count()
    }
}

/// Where the strides of an operand begin. Each has one for the batch, the head and the place, and the mask
/// also one for the place of the key.
mod operand {
    pub const QUERY: usize = 0;
    pub const KEY: usize = 3;
    pub const VALUE: usize = 6;
    pub const OUT: usize = 9;
    pub const SUMS: usize = 12;
    pub const MASK: usize = 15;
    pub const GRAD_OUT: usize = 19;
    /// The gradient of the query, or that of the key.
    pub const GRAD: usize = 22;
    pub const GRAD_VALUE: usize = 25;
    pub const COUNT: usize = 28;
}

/// The number of the first element of a place, in the head that the group works on.
#[cube]
fn place_of(strides: &Sequence<u32>, place: u32, #[comptime] operand: usize) -> u32 {
    CUBE_POS_Z * strides[operand]
        + CUBE_POS_Y * strides[comptime!(operand + 1)]
        + place * strides[comptime!(operand + 2)]
}

#[cube]
fn load_block(
    from: &[f32],
    start: u32,
    stride: u32,
    #[comptime] ident: MatrixIdent,
    #[comptime] is_transposed: bool,
) -> Block {
    let layout =
        comptime!(if is_transposed { MatrixLayout::ColMajor } else { MatrixLayout::RowMajor });
    let from = &from[start as usize..from.len()];
    Block::from_slice(ident, 8usize, 8usize, 8usize, layout, from, stride)
}

/// The elements from `step` to `step + 8` of all places of a tile, as `tile` blocks below each other. `count`
/// is the number of places that exist.
#[cube]
fn load_tile(
    from: &[f32],
    start: u32,
    stride: u32,
    count: u32,
    width: u32,
    step: u32,
    filled: &mut [f32],
    #[comptime] tile: u32,
    #[comptime] ident: MatrixIdent,
    #[comptime] is_transposed: bool,
    #[comptime] is_filled: bool,
) -> Sequence<Block> {
    let mut blocks = Sequence::<Block>::new();
    if is_filled {
        // The threads may still load what the last call has put there.
        sync_plane();
        #[unroll]
        for i in 0..comptime!(tile * BLOCK * BLOCK / UNITS) {
            let own = UNIT_POS_PLANE + i * UNITS;
            let (row, element) = (own / BLOCK, step + own % BLOCK);
            let mut value = 0.0f32;
            if row < count && element < width {
                value = from[(start + row * stride + element) as usize];
            }
            filled[own as usize] = value;
        }
        sync_plane();
        #[unroll]
        for i in 0..comptime!(tile as usize) {
            let start = comptime!(i as u32 * BLOCK * BLOCK).runtime();
            let filled = &filled[0usize..filled.len()];
            blocks.push(load_block(filled, start, BLOCK, ident, is_transposed));
        }
    } else {
        #[unroll]
        for i in 0..comptime!(tile as usize) {
            let start = start + step + comptime!(i as u32 * BLOCK) * stride;
            blocks.push(load_block(from, start, stride, ident, is_transposed));
        }
    }
    blocks
}

/// Writes the products of all places of one tile with all places of another: `x @ y^T`.
#[cube]
fn multiply_places(
    x: &[f32],
    x_start: u32,
    x_stride: u32,
    x_count: u32,
    y: &[f32],
    y_start: u32,
    y_stride: u32,
    y_count: u32,
    width: u32,
    filled: &mut [f32],
    more_filled: &mut [f32],
    out: &mut [f32],
    #[comptime] kind: Kind,
) {
    let is_filled = comptime!(kind.is_filled);
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let mut sums = Sequence::<Block>::new();
    #[unroll]
    for _ in 0..comptime!(rows * columns) {
        sums.push(Block::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
            0.0f32,
        ));
    }
    let mut step = 0u32;
    while step < width {
        let a = load_tile(
            x,
            x_start,
            x_stride,
            x_count,
            width,
            step,
            filled,
            kind.rows,
            MatrixIdent::A,
            false,
            is_filled,
        );
        let b = load_tile(
            y,
            y_start,
            y_stride,
            y_count,
            width,
            step,
            more_filled,
            kind.columns,
            MatrixIdent::B,
            true,
            is_filled,
        );
        #[unroll]
        for i in 0..rows {
            #[unroll]
            for j in 0..columns {
                let sum = &sums[comptime!(i * columns + j)];
                cmma::execute(&a[i], &b[j], sum, sum);
            }
        }
        step += BLOCK;
    }
    #[unroll]
    for i in 0..rows {
        #[unroll]
        for j in 0..columns {
            let place = comptime!((i as u32 * kind.column_count() + j as u32) * BLOCK).runtime();
            let end = out.len();
            let sum = &sums[comptime!(i * columns + j)];
            cmma::store(
                &mut out[place as usize..end],
                sum,
                kind.column_count(),
                MatrixLayout::RowMajor,
            );
        }
    }
    sync_plane();
}

/// Adds the product of a matrix in threadgroup memory, or of its transpose, and the places of a tile:
/// `sums += factors @ y`.
#[cube]
fn add_product(
    factors: &[f32],
    y: &[f32],
    y_start: u32,
    y_stride: u32,
    y_count: u32,
    width: u32,
    filled: &mut [f32],
    sums: &mut [f32],
    #[comptime] is_transposed: bool,
    #[comptime] kind: Kind,
) {
    // The blocks of the tile for which the sums are, and of the other one.
    let own = comptime!((if is_transposed { kind.columns } else { kind.rows }) as usize);
    let others = comptime!((if is_transposed { kind.rows } else { kind.columns }) as usize);
    let mut a = Sequence::<Block>::new();
    #[unroll]
    for i in 0..own {
        #[unroll]
        for j in 0..others {
            let (row, column) = comptime!(if is_transposed { (j, i) } else { (i, j) });
            let place =
                comptime!((row as u32 * kind.column_count() + column as u32) * BLOCK).runtime();
            a.push(load_block(factors, place, kind.column_count(), MatrixIdent::A, is_transposed));
        }
    }
    let mut step = 0u32;
    while step < width {
        let is_filled = kind.is_filled;
        let b = load_tile(
            y,
            y_start,
            y_stride,
            y_count,
            width,
            step,
            filled,
            comptime!(others as u32),
            MatrixIdent::B,
            false,
            is_filled,
        );
        #[unroll]
        for i in 0..own {
            let place = step + comptime!(i as u32 * BLOCK * kind.width);
            let end = sums.len();
            let from = &sums[0usize..end];
            let sum = load_block(from, place, kind.width, MatrixIdent::Accumulator, false);
            #[unroll]
            for j in 0..others {
                cmma::execute(&a[comptime!(i * others + j)], &b[j], &sum, &sum);
            }
            let to = &mut sums[place as usize..end];
            cmma::store(to, &sum, kind.width, MatrixLayout::RowMajor);
        }
        step += BLOCK;
    }
    sync_plane();
}

/// Fills the sums for a tile of so many places with zeros.
#[cube]
fn clear(sums: &mut [f32], #[comptime] places: u32, #[comptime] width: u32) {
    for i in 0..comptime!(places * width / UNITS) {
        sums[(UNIT_POS_PLANE + i * UNITS) as usize] = 0.0f32;
    }
}

/// Where a tile of `places` starts that should start at `own`.
#[cube]
fn tile_start(own: u32, length: u32, places: u32, #[comptime] is_filled: bool) -> u32 {
    let mut start = own;
    if !is_filled {
        start = clamp_max(own, length - places);
    }
    start
}

/// The row of this thread in a tile, and its number among the threads that share the row. It has every
/// `lanes`-th element of the row.
#[cube]
fn row_of_thread(#[comptime] kind: Kind) -> (u32, u32) {
    let lanes = comptime!(kind.lanes());
    (UNIT_POS_PLANE / lanes, UNIT_POS_PLANE % lanes)
}

/// Adds up a number of all threads that share a row.
#[cube]
fn sum_of_lanes(value: f32, shared: &mut [f32], #[comptime] kind: Kind) -> f32 {
    let lanes = comptime!(kind.lanes());
    let mut sum = value;
    if comptime!(lanes > 1) {
        shared[UNIT_POS_PLANE as usize] = value;
        sync_plane();
        let first = UNIT_POS_PLANE / lanes * lanes;
        sum = shared[first as usize];
        #[unroll]
        for i in 1..lanes {
            sum += shared[(first + i) as usize];
        }
        sync_plane();
    }
    sum
}

/// The same for the largest number.
#[cube]
fn largest_of_lanes(value: f32, shared: &mut [f32], #[comptime] kind: Kind) -> f32 {
    let lanes = comptime!(kind.lanes());
    let mut max = value;
    if comptime!(lanes > 1) {
        shared[UNIT_POS_PLANE as usize] = value;
        sync_plane();
        let first = UNIT_POS_PLANE / lanes * lanes;
        #[unroll]
        for i in 0..lanes {
            max = larger(max, shared[(first + i) as usize]);
        }
        sync_plane();
    }
    max
}

/// The score of a place of the query and one of the key, from their product.
#[cube]
fn masked_score(
    product: f32,
    mask: &[f32],
    strides: &Sequence<u32>,
    row: u32,
    key: u32,
    scale: f32,
    #[comptime] kind: Kind,
) -> f32 {
    let mut score = product * scale;
    if kind.has_mask {
        let place =
            place_of(strides, row, operand::MASK) + key * strides[comptime!(operand::MASK + 3)];
        score += mask[place as usize];
    }
    score
}

/// `max`, with NaN if there is one.
#[cube]
fn larger(a: f32, b: f32) -> f32 {
    select(a > b || is_nan::<f32>(a), a, b)
}

/// The output for a tile of the query, and the logarithms of the sums.
#[cube(launch_unchecked)]
fn attend(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    mask: &[f32],
    out: &mut [f32],
    logsumexp: &mut [f32],
    query_len: u32,
    key_len: u32,
    width: u32,
    strides: Sequence<u32>,
    scale: f32,
    #[comptime] kind: Kind,
    #[comptime] has_sums: bool,
) {
    let rows = comptime!(kind.row_count());
    let columns = comptime!(kind.column_count());
    let lanes = comptime!(kind.lanes());
    let mut scores = Shared::<[f32]>::new_slice(comptime!(kind.scores()));
    let mut sums = Shared::<[f32]>::new_slice(comptime!((rows * kind.width) as usize));
    let mut filled = Shared::<[f32]>::new_slice(comptime!(kind.room_to_fill()));
    let mut more_filled = Shared::<[f32]>::new_slice(comptime!(kind.room_to_fill()));
    let mut shared = Shared::<[f32]>::new_slice(UNITS as usize);
    let own_row = CUBE_POS_X * rows;
    let first_row = tile_start(own_row, query_len, rows, kind.is_filled);
    let (tile_row, lane) = row_of_thread(kind);
    let row = first_row + tile_row;
    let is_row = row < query_len;
    clear(&mut sums, rows, kind.width);

    let mut max = f32::NEG_INFINITY.runtime();
    let mut sum = 0.0f32;
    let mut end = key_len;
    if kind.is_causal {
        end = clamp_max(first_row + rows, key_len);
    }
    // The first key that no tile had yet.
    let mut next = 0u32;
    while next < end {
        let first_key = tile_start(next, key_len, columns, kind.is_filled);
        multiply_places(
            query,
            place_of(&strides, first_row, operand::QUERY),
            strides[comptime!(operand::QUERY + 2)],
            query_len - first_row,
            key,
            place_of(&strides, first_key, operand::KEY),
            strides[comptime!(operand::KEY + 2)],
            key_len - first_key,
            width,
            &mut filled,
            &mut more_filled,
            &mut scores,
            kind,
        );
        let old_max = max;
        for i in 0..comptime!(columns / lanes) {
            let column = lane + i * lanes;
            let own = (tile_row * columns + column) as usize;
            let key = first_key + column;
            let mut score = f32::NEG_INFINITY.runtime();
            if is_row && key >= next && key < key_len && (!kind.is_causal || key <= row) {
                score = masked_score(scores[own], mask, &strides, row, key, scale, kind);
            }
            scores[own] = score;
            max = larger(max, score);
        }
        max = largest_of_lanes(max, &mut shared, kind);
        if max != old_max {
            let factor = (old_max - max).exp();
            sum *= factor;
            for i in 0..comptime!(kind.width / lanes) {
                sums[(tile_row * kind.width + lane + i * lanes) as usize] *= factor;
            }
        }
        for i in 0..comptime!(columns / lanes) {
            let own = (tile_row * columns + lane + i * lanes) as usize;
            let score = scores[own];
            let is_hidden = score == f32::NEG_INFINITY.runtime();
            let power = select(is_hidden, 0.0f32, (score - max).exp());
            scores[own] = power;
            sum += power;
        }
        sync_plane();
        add_product(
            &scores,
            value,
            place_of(&strides, first_key, operand::VALUE),
            strides[comptime!(operand::VALUE + 2)],
            key_len - first_key,
            width,
            &mut filled,
            &mut sums,
            false,
            kind,
        );
        next += columns;
    }
    // Until here, each thread has the sum of its own elements.
    let sum = sum_of_lanes(sum, &mut shared, kind);
    if is_row && row >= own_row {
        let is_blind = max == f32::NEG_INFINITY.runtime();
        let start = place_of(&strides, row, operand::OUT);
        let factor = select(is_blind, 0.0f32, sum.recip());
        let mut i = lane;
        while i < width {
            let value = sums[(tile_row * kind.width + i) as usize];
            out[(start + i) as usize] = value * factor;
            i += lanes;
        }
        if has_sums && lane == 0 {
            let place = place_of(&strides, row, operand::SUMS);
            logsumexp[place as usize] = select(is_blind, 0.0f32, max + sum.ln());
        }
    }
}

/// The mean of the gradients of the products in the row of this thread, weighted with the probabilities.
/// That is the product of the gradient of the output and the output.
#[cube]
fn mean_of_row(
    grad_out: &[f32],
    out: &[f32],
    strides: &Sequence<u32>,
    row: u32,
    is_row: bool,
    width: u32,
    shared: &mut [f32],
    #[comptime] kind: Kind,
) -> f32 {
    let lanes = comptime!(kind.lanes());
    let mut mean = 0.0f32;
    if is_row {
        let grad_start = place_of(strides, row, operand::GRAD_OUT);
        let out_start = place_of(strides, row, operand::OUT);
        let mut i = UNIT_POS_PLANE % lanes;
        while i < width {
            mean += grad_out[(grad_start + i) as usize] * out[(out_start + i) as usize];
            i += lanes;
        }
    }
    sum_of_lanes(mean, shared, kind)
}

/// Replaces the products of a tile of the query and one of the key by the probabilities, and those of the
/// gradient of the output and the value by the gradients of the products. The thread has the row of a place
/// of the query. What is outside of the tensors, or was in a tile before, becomes 0.
#[cube]
fn slopes_of_row(
    mask: &[f32],
    logsumexp: &[f32],
    probabilities: &mut [f32],
    slopes: &mut [f32],
    strides: &Sequence<u32>,
    row: u32,
    is_row: bool,
    first_key: u32,
    next_key: u32,
    key_len: u32,
    mean: f32,
    scale: f32,
    #[comptime] kind: Kind,
) {
    let mut sum = 0.0f32;
    if is_row {
        sum = logsumexp[place_of(strides, row, operand::SUMS) as usize];
    }
    let (columns, lanes) = comptime!((kind.column_count(), kind.lanes()));
    let (tile_row, lane) = row_of_thread(kind);
    for i in 0..comptime!(columns / lanes) {
        let column = lane + i * lanes;
        let own = (tile_row * columns + column) as usize;
        let key = first_key + column;
        let mut probability = 0.0f32;
        let mut slope = 0.0f32;
        if is_row && key >= next_key && key < key_len && (!kind.is_causal || key <= row) {
            let score = masked_score(probabilities[own], mask, strides, row, key, scale, kind);
            probability = (score - sum).exp();
            slope = probability * (slopes[own] - mean) * scale;
        }
        probabilities[own] = probability;
        slopes[own] = slope;
    }
    sync_plane();
}

/// The gradient of a tile of the query.
#[cube(launch_unchecked)]
fn query_backward(
    grad_out: &[f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    mask: &[f32],
    out: &[f32],
    logsumexp: &[f32],
    grad: &mut [f32],
    query_len: u32,
    key_len: u32,
    width: u32,
    strides: Sequence<u32>,
    scale: f32,
    #[comptime] kind: Kind,
) {
    let rows = comptime!(kind.row_count());
    let columns = comptime!(kind.column_count());
    let lanes = comptime!(kind.lanes());
    let mut probabilities = Shared::<[f32]>::new_slice(comptime!(kind.scores()));
    let mut slopes = Shared::<[f32]>::new_slice(comptime!(kind.scores()));
    let mut sums = Shared::<[f32]>::new_slice(comptime!((rows * kind.width) as usize));
    let mut filled = Shared::<[f32]>::new_slice(comptime!(kind.room_to_fill()));
    let mut more_filled = Shared::<[f32]>::new_slice(comptime!(kind.room_to_fill()));
    let mut shared = Shared::<[f32]>::new_slice(UNITS as usize);
    let own_row = CUBE_POS_X * rows;
    let first_row = tile_start(own_row, query_len, rows, kind.is_filled);
    let (tile_row, lane) = row_of_thread(kind);
    let row = first_row + tile_row;
    let is_row = row < query_len;
    let mean = mean_of_row(grad_out, out, &strides, row, is_row, width, &mut shared, kind);
    clear(&mut sums, rows, kind.width);
    let mut end = key_len;
    if kind.is_causal {
        end = clamp_max(first_row + rows, key_len);
    }
    let mut next = 0u32;
    while next < end {
        let first_key = tile_start(next, key_len, columns, kind.is_filled);
        multiply_places(
            query,
            place_of(&strides, first_row, operand::QUERY),
            strides[comptime!(operand::QUERY + 2)],
            query_len - first_row,
            key,
            place_of(&strides, first_key, operand::KEY),
            strides[comptime!(operand::KEY + 2)],
            key_len - first_key,
            width,
            &mut filled,
            &mut more_filled,
            &mut probabilities,
            kind,
        );
        multiply_places(
            grad_out,
            place_of(&strides, first_row, operand::GRAD_OUT),
            strides[comptime!(operand::GRAD_OUT + 2)],
            query_len - first_row,
            value,
            place_of(&strides, first_key, operand::VALUE),
            strides[comptime!(operand::VALUE + 2)],
            key_len - first_key,
            width,
            &mut filled,
            &mut more_filled,
            &mut slopes,
            kind,
        );
        slopes_of_row(
            mask,
            logsumexp,
            &mut probabilities,
            &mut slopes,
            &strides,
            row,
            is_row,
            first_key,
            next,
            key_len,
            mean,
            scale,
            kind,
        );
        add_product(
            &slopes,
            key,
            place_of(&strides, first_key, operand::KEY),
            strides[comptime!(operand::KEY + 2)],
            key_len - first_key,
            width,
            &mut filled,
            &mut sums,
            false,
            kind,
        );
        next += columns;
    }
    if is_row && row >= own_row {
        let start = place_of(&strides, row, operand::GRAD);
        let mut i = lane;
        while i < width {
            grad[(start + i) as usize] = sums[(tile_row * kind.width + i) as usize];
            i += lanes;
        }
    }
}

/// The gradients of a tile of the key and of the value.
#[cube(launch_unchecked)]
fn key_value_backward(
    grad_out: &[f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    mask: &[f32],
    out: &[f32],
    logsumexp: &[f32],
    key_grad: &mut [f32],
    value_grad: &mut [f32],
    query_len: u32,
    key_len: u32,
    width: u32,
    strides: Sequence<u32>,
    scale: f32,
    #[comptime] kind: Kind,
) {
    let rows = comptime!(kind.row_count());
    let columns = comptime!(kind.column_count());
    let mut probabilities = Shared::<[f32]>::new_slice(comptime!(kind.scores()));
    let mut slopes = Shared::<[f32]>::new_slice(comptime!(kind.scores()));
    let mut filled = Shared::<[f32]>::new_slice(comptime!(kind.room_to_fill()));
    let mut more_filled = Shared::<[f32]>::new_slice(comptime!(kind.room_to_fill()));
    let mut shared = Shared::<[f32]>::new_slice(UNITS as usize);
    let size = comptime!((columns * kind.width) as usize);
    let mut key_sums = Shared::<[f32]>::new_slice(size);
    let mut value_sums = Shared::<[f32]>::new_slice(size);
    clear(&mut key_sums, columns, kind.width);
    clear(&mut value_sums, columns, kind.width);
    let own_key = CUBE_POS_X * columns;
    let first_key = tile_start(own_key, key_len, columns, kind.is_filled);
    // The first place of the query that no tile had yet.
    let mut next = 0u32;
    if kind.is_causal {
        next = first_key / rows * rows;
    }
    while next < query_len {
        let first_row = tile_start(next, query_len, rows, kind.is_filled);
        let (tile_row, _) = row_of_thread(kind);
        let row = first_row + tile_row;
        let is_row = row >= next && row < query_len;
        multiply_places(
            query,
            place_of(&strides, first_row, operand::QUERY),
            strides[comptime!(operand::QUERY + 2)],
            query_len - first_row,
            key,
            place_of(&strides, first_key, operand::KEY),
            strides[comptime!(operand::KEY + 2)],
            key_len - first_key,
            width,
            &mut filled,
            &mut more_filled,
            &mut probabilities,
            kind,
        );
        multiply_places(
            grad_out,
            place_of(&strides, first_row, operand::GRAD_OUT),
            strides[comptime!(operand::GRAD_OUT + 2)],
            query_len - first_row,
            value,
            place_of(&strides, first_key, operand::VALUE),
            strides[comptime!(operand::VALUE + 2)],
            key_len - first_key,
            width,
            &mut filled,
            &mut more_filled,
            &mut slopes,
            kind,
        );
        let mean = mean_of_row(grad_out, out, &strides, row, is_row, width, &mut shared, kind);
        slopes_of_row(
            mask,
            logsumexp,
            &mut probabilities,
            &mut slopes,
            &strides,
            row,
            is_row,
            first_key,
            first_key,
            key_len,
            mean,
            scale,
            kind,
        );
        add_product(
            &probabilities,
            grad_out,
            place_of(&strides, first_row, operand::GRAD_OUT),
            strides[comptime!(operand::GRAD_OUT + 2)],
            query_len - first_row,
            width,
            &mut filled,
            &mut value_sums,
            true,
            kind,
        );
        add_product(
            &slopes,
            query,
            place_of(&strides, first_row, operand::QUERY),
            strides[comptime!(operand::QUERY + 2)],
            query_len - first_row,
            width,
            &mut filled,
            &mut key_sums,
            true,
            kind,
        );
        next += rows;
    }
    // The threads share the elements of all places of the tile.
    for i in 0..comptime!(columns * kind.width / UNITS) {
        let element = UNIT_POS_PLANE + i * UNITS;
        let (place, i) = (first_key + element / kind.width, element % kind.width);
        if place >= own_key && place < key_len && i < width {
            let start = place_of(&strides, place, operand::GRAD);
            key_grad[(start + i) as usize] = key_sums[element as usize];
            let start = place_of(&strides, place, operand::GRAD_VALUE);
            value_grad[(start + i) as usize] = value_sums[element as usize];
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Attention {
    Forward { kind: Kind, has_sums: bool },
    QueryBackward(Kind),
    KeyValueBackward(Kind),
}

impl Kernel for Attention {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        match *self {
            Attention::Forward { kind, has_sums } => Box::new(attend::Attend::new(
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
                numbers(operand::COUNT),
                (),
                kind,
                has_sums,
            )),
            Attention::QueryBackward(kind) => Box::new(query_backward::QueryBackward::new(
                settings,
                device,
                properties,
                buffer(),
                buffer(),
                buffer(),
                buffer(),
                buffer(),
                buffer(),
                buffer(),
                buffer(),
                (),
                (),
                (),
                numbers(operand::COUNT),
                (),
                kind,
            )),
            Attention::KeyValueBackward(kind) => {
                Box::new(key_value_backward::KeyValueBackward::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    numbers(operand::COUNT),
                    (),
                    kind,
                ))
            }
        }
    }
}

/// The sizes of a call, as the kernels want them.
struct Shape {
    batch: u32,
    heads: u32,
    query_len: u32,
    key_len: u32,
    width: u32,
}

impl Shape {
    fn new(inputs: &AttentionInputs) -> Result<Shape> {
        Elem::real(inputs.query.dtype(), "scaled_dot_product_attention")?;
        let (sizes, key_sizes) = (inputs.query.sizes(), inputs.key.sizes());
        let scores = sizes[2].saturating_mul(key_sizes[2]);
        torch_check!(
            [inputs.query, inputs.key].iter().all(|x| x.numel() <= u32::MAX.into())
                && scores.saturating_mul(sizes[0] * sizes[1]) <= u32::MAX.into(),
            "a tensor is too large for attention on the GPU"
        );
        let [batch, heads, query_len, width] = [0, 1, 2, 3].map(|dim| sizes[dim] as u32);
        Ok(Shape { batch, heads, query_len, key_len: key_sizes[2] as u32, width })
    }

    /// Whether the kernels can compute it on a device with the blocks for them.
    fn fits_tiles(&self) -> bool {
        self.width <= MAX_WIDTH
    }

    /// The kernel that computes a tile of the query and goes through the key.
    fn kind_for_query(&self, inputs: &AttentionInputs) -> Kind {
        let wide = if self.key_len >= LONG { WIDEST } else { WIDE };
        self.kind(inputs, NARROW, wide)
    }

    /// For tiles with so many blocks.
    fn kind(&self, inputs: &AttentionInputs, rows: u32, columns: u32) -> Kind {
        let blocks = self.width.div_ceil(BLOCK);
        // Few widths, so that similar models share the compiled kernels.
        let width = (blocks.next_power_of_two() * BLOCK).min(MAX_WIDTH);
        Kind {
            rows,
            columns,
            width,
            is_filled: self.query_len < rows * BLOCK
                || self.key_len < columns * BLOCK
                || !self.width.is_multiple_of(BLOCK),
            has_mask: inputs.mask.is_some(),
            is_causal: inputs.is_causal,
        }
    }

    /// One group for each narrow tile of `length` places in each head.
    fn groups(&self, length: u32) -> [u32; 3] {
        [length.div_ceil(NARROW * BLOCK), self.heads, self.batch]
    }
}

/// Makes a command from its operands. Each is given with the number of its first stride, if the kernel
/// uses it.
fn push(
    kernel: &Attention,
    shape: &Shape,
    length: u32,
    operands: &[(&Tensor, Access, usize)],
    scale: f64,
) -> Result<()> {
    let locked_operands =
        KernelOperands::new(operands.iter().map(|(tensor, access, _)| (*tensor, *access)));
    let locked = locked_operands.lock()?;
    let mut strides = [0u32; operand::COUNT];
    let mut command = Command::new(kernel, shape.groups(length));
    for (arg, (_, access, first)) in operands.iter().enumerate() {
        let meta = locked_operands.meta(arg);
        let start = meta.storage_offset() as usize * meta.itemsize();
        let memory = locked.guard().data_ptr(meta.storage()?)?;
        command = match access {
            Access::Read => command.read(memory, start, u32::MAX),
            Access::Write => command.write(memory, start, u32::MAX),
        };
        // The elements of a place are neighbours, so the last stride only matters for the mask.
        let count = if *first == operand::MASK { 4 } else { 3 };
        for (to, from) in strides[*first..][..count].iter_mut().zip(meta.strides()) {
            *to = *from as u32;
        }
    }
    let command = command.u32s([shape.query_len, shape.key_len, shape.width]);
    queue(operands[0].0.device())?.push(command.u32s(strides).f32(scale as f32))
}

/// Whether the elements of each place are neighbours, which the kernels need.
fn has_lines(tensors: &[&Tensor]) -> bool {
    tensors.iter().all(|x| x.strides()[3] == 1 || x.sizes()[3] == 1)
}

/// The operands of the inputs. The query stands for a missing mask, and the kernel does not read it.
fn input_operands<'a>(inputs: &AttentionInputs<'a>) -> [(&'a Tensor, Access, usize); 4] {
    let mask = inputs.mask.unwrap_or(inputs.query);
    [
        (inputs.query, Access::Read, operand::QUERY),
        (inputs.key, Access::Read, operand::KEY),
        (inputs.value, Access::Read, operand::VALUE),
        (mask, Access::Read, operand::MASK),
    ]
}

/// `_scaled_dot_product_efficient_attention`.
pub(crate) fn attention_kernel(
    inputs: &AttentionInputs,
    out: &Tensor,
    logsumexp: Option<&Tensor>,
) -> Result<()> {
    if inputs.uses_cuda_flash() {
        return attention_by_parts(inputs, out, logsumexp);
    }
    if inputs.query.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        let own = *inputs;
        attention_kernel(
            &AttentionInputs {
                query: &opmath::input(own.query)?,
                key: &opmath::input(own.key)?,
                value: &opmath::input(own.value)?,
                mask: opmath::optional(own.mask)?.as_ref(),
                ..own
            },
            &outputs.output(out)?,
            outputs.optional(logsumexp)?.as_ref(),
        )?;
        return outputs.finish();
    }
    let shape = Shape::new(inputs)?;
    let has_blocks = queue(out.device())?.has_matrix_blocks();
    if !(has_blocks && shape.fits_tiles())
        || !has_lines(&[inputs.query, inputs.key, inputs.value, out])
    {
        return attention_by_parts(inputs, out, logsumexp);
    }
    let kind = shape.kind_for_query(inputs);
    let kernel = Attention::Forward { kind, has_sums: logsumexp.is_some() };
    let mut operands = input_operands(inputs).to_vec();
    operands.push((out, Access::Write, operand::OUT));
    operands.push((logsumexp.unwrap_or(out), Access::Write, operand::SUMS));
    push(&kernel, &shape, shape.query_len, &operands, inputs.scale)
}

/// `_scaled_dot_product_efficient_attention_backward`.
pub(crate) fn attention_backward_kernel(
    inputs: &AttentionBackwardInputs,
    grads: &AttentionGrads,
) -> Result<()> {
    if inputs.inputs.uses_cuda_flash() {
        return attention_backward_by_parts(inputs, grads);
    }
    if inputs.inputs.query.dtype().is_reduced_floating_type() {
        use super::opmath::{self, Outputs};
        let mut outputs = Outputs::default();
        let own = inputs.inputs;
        attention_backward_kernel(
            &AttentionBackwardInputs {
                inputs: AttentionInputs {
                    query: &opmath::input(own.query)?,
                    key: &opmath::input(own.key)?,
                    value: &opmath::input(own.value)?,
                    mask: opmath::optional(own.mask)?.as_ref(),
                    ..own
                },
                grad_out: &opmath::input(inputs.grad_out)?,
                out: &opmath::input(inputs.out)?,
                logsumexp: &opmath::input(inputs.logsumexp)?,
            },
            &AttentionGrads {
                query: outputs.output(&grads.query)?,
                key: outputs.output(&grads.key)?,
                value: outputs.output(&grads.value)?,
            },
        )?;
        return outputs.finish();
    }
    let AttentionBackwardInputs { inputs: own, grad_out, out, logsumexp } = inputs;
    let shape = Shape::new(own)?;
    let has_blocks = queue(out.device())?.has_matrix_blocks();
    if !(has_blocks && shape.fits_tiles())
        || !has_lines(&[own.query, own.key, own.value, grad_out, out])
    {
        return attention_backward_by_parts(inputs, grads);
    }
    let mut operands = vec![(*grad_out, Access::Read, operand::GRAD_OUT)];
    operands.extend(input_operands(own));
    operands.push((out, Access::Read, operand::OUT));
    operands.push((logsumexp, Access::Read, operand::SUMS));
    let mut query = operands.clone();
    query.push((&grads.query, Access::Write, operand::GRAD));
    let kernel = Attention::QueryBackward(shape.kind_for_query(own));
    push(&kernel, &shape, shape.query_len, &query, own.scale)?;
    let mut both = operands;
    both.push((&grads.key, Access::Write, operand::GRAD));
    both.push((&grads.value, Access::Write, operand::GRAD_VALUE));
    let kernel = Attention::KeyValueBackward(shape.kind(own, WIDE, NARROW));
    push(&kernel, &shape, shape.key_len, &both, own.scale)
}
