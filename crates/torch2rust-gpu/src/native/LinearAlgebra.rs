// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/mps/operations/LinearAlgebra.mm
//   replaced aten/src/ATen/native/mps/operations/Blas.cpp
//   replaced aten/src/ATen/native/mps/kernels/LinearAlgebra.metal
//   replaced aten/src/ATen/native/cuda/Blas.cpp

//! Products of matrices: `beta·old + alpha·(a @ b)`, for one pair of matrices or a batch.
//!
//! There are two kernels.
//!
//! [`Tile`] is for `f32` on GPUs that multiply blocks of 8x8 elements at once (*cooperative
//! matrices*, the `simdgroup_matrix` of Metal). One plane of 32 threads computes a tile of the output
//! of up to 4x4 blocks. For each step along the inner dimension it loads four blocks of each input and
//! multiplies every pair, so 8 loads serve 16 products. The blocks go from the memory of the device
//! straight to registers. On an M4 Pro this is faster than a copy in threadgroup memory, which the
//! kernels for older Apple GPUs need.
//!
//! Tiles do not have to fit. The last tile of a row or a column starts earlier, so that it ends with
//! the matrix, and leaves out what its neighbour writes. An inner dimension that is no multiple of 8
//! ends with a step whose blocks are filled up with zeros in threadgroup memory.
//!
//! [`Element`] is for everything else: other types, devices without such blocks, vectors, and
//! matrices with fewer than 8 rows or columns. A thread computes one element. For large matrices, a
//! group copies a block of each input to threadgroup memory first, because its threads read every
//! element many times.

use super::elem::Elem;
use crate::command::{Command, Kernel, Target, buffer, number};
use crate::stream::{Queue, queue};
use cubecl::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use torch2rust_aten::native::linear_algebra::expand_addend;
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{
    Access, DataPtr, Error, MemoryFormat, Result, Scalar, ScalarType, TensorMeta, torch_check,
};

/// Rows and columns of a block that the hardware multiplies.
const BLOCK: u32 = 8;
/// The threads that multiply a block together.
const TILE_UNITS: u32 = 32;

/// What is fixed when the kernel for tiles is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TileKind {
    /// The blocks of a tile in each direction.
    rows: u8,
    columns: u8,
    a_is_transposed: bool,
    b_is_transposed: bool,
    /// Whether the output is the plain product, with neighbouring elements in a row.
    is_plain: bool,
    has_old: bool,
}

type Block = cmma::Matrix<f32>;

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

/// Adds the products of all pairs of a row and a column of blocks to the tile.
#[cube]
fn multiply_step(
    a: &[f32],
    a_start: u32,
    a_stride: u32,
    a_row: u32,
    b: &[f32],
    b_start: u32,
    b_stride: u32,
    b_column: u32,
    sums: &Sequence<Block>,
    #[comptime] kind: TileKind,
    #[comptime] is_filled: bool,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let a_is_transposed = comptime!(kind.a_is_transposed && !is_filled);
    let b_is_transposed = comptime!(kind.b_is_transposed && !is_filled);
    let mut a_blocks = Sequence::<Block>::new();
    #[unroll]
    for i in 0..rows {
        let start = a_start + comptime!(i as u32 * BLOCK) * a_row;
        a_blocks.push(load_block(a, start, a_stride, MatrixIdent::A, a_is_transposed));
    }
    let mut b_blocks = Sequence::<Block>::new();
    #[unroll]
    for j in 0..columns {
        let start = b_start + comptime!(j as u32 * BLOCK) * b_column;
        b_blocks.push(load_block(b, start, b_stride, MatrixIdent::B, b_is_transposed));
    }
    #[unroll]
    for i in 0..rows {
        #[unroll]
        for j in 0..columns {
            let sum = &sums[comptime!(i * columns + j)];
            cmma::execute(&a_blocks[i], &b_blocks[j], sum, sum);
        }
    }
}

/// `a_stride` and `b_stride` lie between the lines of neighbouring elements, which are the columns of
/// a transposed matrix and the rows of any other. The last three strides of a tensor lead to the next
/// row, column and matrix.
#[cube(launch_unchecked)]
fn multiply_tile(
    a: &[f32],
    b: &[f32],
    old: &[f32],
    out: &mut [f32],
    m: u32,
    n: u32,
    k: u32,
    a_stride: u32,
    a_matrix: u32,
    b_stride: u32,
    b_matrix: u32,
    old_row: u32,
    old_column: u32,
    old_matrix: u32,
    out_row: u32,
    out_column: u32,
    out_matrix: u32,
    alpha: f32,
    beta: f32,
    #[comptime] kind: TileKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let tile_m = comptime!(kind.rows as u32 * BLOCK);
    let tile_n = comptime!(kind.columns as u32 * BLOCK);
    // The first row that belongs to this tile, and the first one that it computes.
    let own_row = CUBE_POS_Y * tile_m;
    let own_column = CUBE_POS_X * tile_n;
    let row = clamp_max(own_row, m - tile_m);
    let column = clamp_max(own_column, n - tile_n);

    // How far it is in each input to the next row or column of the tile, and to the next step.
    let mut a_row = a_stride;
    let mut a_step = 1u32.runtime();
    if kind.a_is_transposed {
        a_row = 1u32;
        a_step = a_stride;
    }
    let mut b_column = 1u32.runtime();
    let mut b_step = b_stride;
    if kind.b_is_transposed {
        b_column = b_stride;
        b_step = 1u32;
    }
    let mut a_start = CUBE_POS_Z * a_matrix + row * a_row;
    let mut b_start = CUBE_POS_Z * b_matrix + column * b_column;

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
    for _ in 0..k / BLOCK {
        multiply_step(
            a, a_start, a_stride, a_row, b, b_start, b_stride, b_column, &sums, kind, false,
        );
        a_start += BLOCK * a_step;
        b_start += BLOCK * b_step;
    }

    let mut a_filled = Shared::<[f32]>::new_slice(comptime!((tile_m * BLOCK) as usize));
    let mut b_filled = Shared::<[f32]>::new_slice(comptime!((tile_n * BLOCK) as usize));
    let rest = k % BLOCK;
    if rest > 0 {
        #[unroll]
        for i in 0..comptime!(tile_m * BLOCK / TILE_UNITS) {
            let place = UNIT_POS + i * TILE_UNITS;
            let (row, step) = (place / BLOCK, place % BLOCK);
            let mut value = 0.0f32;
            if step < rest {
                value = a[(a_start + row * a_row + step * a_step) as usize];
            }
            a_filled[place as usize] = value;
        }
        #[unroll]
        for i in 0..comptime!(tile_n * BLOCK / TILE_UNITS) {
            let place = UNIT_POS + i * TILE_UNITS;
            let (step, column) = (place / tile_n, place % tile_n);
            let mut value = 0.0f32;
            if step < rest {
                value = b[(b_start + column * b_column + step * b_step) as usize];
            }
            b_filled[place as usize] = value;
        }
        sync_cube();
        multiply_step(
            &a_filled, 0u32, BLOCK, BLOCK, &b_filled, 0u32, tile_n, 1u32, &sums, kind, true,
        );
    }

    let is_whole = row == own_row && column == own_column;
    let start = CUBE_POS_Z * out_matrix + row * out_row + column * out_column;
    if kind.is_plain && is_whole {
        let end = out.len();
        #[unroll]
        for i in 0..rows {
            #[unroll]
            for j in 0..columns {
                let place =
                    start + comptime!(i as u32 * BLOCK) * out_row + comptime!(j as u32 * BLOCK);
                let sum = &sums[comptime!(i * columns + j)];
                cmma::store(&mut out[place as usize..end], sum, out_row, MatrixLayout::RowMajor);
            }
        }
    } else {
        let mut tile = Shared::<[f32]>::new_slice(comptime!((tile_m * tile_n) as usize));
        #[unroll]
        for i in 0..rows {
            #[unroll]
            for j in 0..columns {
                let place = comptime!(i as u32 * BLOCK * tile_n + j as u32 * BLOCK);
                let sum = &sums[comptime!(i * columns + j)];
                let end = tile.len();
                cmma::store(&mut tile[place as usize..end], sum, tile_n, MatrixLayout::RowMajor);
            }
        }
        sync_cube();
        let old_start = CUBE_POS_Z * old_matrix + row * old_row + column * old_column;
        #[unroll]
        for i in 0..comptime!(tile_m * tile_n / TILE_UNITS) {
            let place = UNIT_POS + i * TILE_UNITS;
            let (y, x) = (place / tile_n, place % tile_n);
            if row + y >= own_row && column + x >= own_column {
                let mut value = alpha * tile[place as usize];
                if kind.has_old {
                    value += beta * old[(old_start + y * old_row + x * old_column) as usize];
                }
                out[(start + y * out_row + x * out_column) as usize] = value;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Tile(TileKind);

impl Kernel for Tile {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(multiply_tile::MultiplyTile::new(
            target.settings([TILE_UNITS, 1, 1]),
            device,
            properties,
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
            (),
            (),
            self.0,
        ))
    }
}

/// What is fixed when the kernel for elements is compiled, apart from the type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ElementKind {
    /// The rows and columns of the output that a group computes.
    rows: u32,
    columns: u32,
    /// How many steps along the inner dimension are copied to threadgroup memory at once, or 0 if the
    /// threads read the inputs directly.
    depth: u32,
    is_float: bool,
    has_old: bool,
}

/// Every tensor has three strides, to the next row, column and matrix.
#[cube(launch_unchecked)]
fn multiply_element<E: Numeric>(
    a: &[E],
    b: &[E],
    old: &[E],
    out: &mut [E],
    m: u32,
    n: u32,
    k: u32,
    a_row: u32,
    a_step: u32,
    a_matrix: u32,
    b_step: u32,
    b_column: u32,
    b_matrix: u32,
    old_row: u32,
    old_column: u32,
    old_matrix: u32,
    out_row: u32,
    out_column: u32,
    out_matrix: u32,
    alpha: InputScalar,
    beta: InputScalar,
    #[comptime] kind: ElementKind,
    #[define(E)] _e: ElemType,
) {
    let units = comptime!(kind.rows * kind.columns);
    let (y, x) = (UNIT_POS / kind.columns, UNIT_POS % kind.columns);
    let first_row = CUBE_POS_Y * kind.rows;
    let first_column = CUBE_POS_X * kind.columns;
    let (row, column) = (first_row + y, first_column + x);
    let is_inside = row < m && column < n;
    let a_start = CUBE_POS_Z * a_matrix;
    let b_start = CUBE_POS_Z * b_matrix;

    let mut sum = E::from_int(0);
    if comptime!(kind.depth == 0) {
        if is_inside {
            let mut a_place = a_start + row * a_row;
            let mut b_place = b_start + column * b_column;
            for _ in 0..k {
                sum = add_product::<E>(a[a_place as usize], b[b_place as usize], sum, kind);
                a_place += a_step;
                b_place += b_step;
            }
        }
    } else {
        let mut a_block = Shared::<[E]>::new_slice(comptime!((kind.rows * kind.depth) as usize));
        let mut b_block = Shared::<[E]>::new_slice(comptime!((kind.depth * kind.columns) as usize));
        let mut start = 0u32;
        while start < k {
            sync_cube();
            #[unroll]
            for i in 0..comptime!((kind.rows * kind.depth).div_ceil(units)) {
                let place = UNIT_POS + i * units;
                let (y, step) = (place / kind.depth, start + place % kind.depth);
                if place < comptime!(kind.rows * kind.depth) && first_row + y < m && step < k {
                    let from = a_start + (first_row + y) * a_row + step * a_step;
                    a_block[place as usize] = a[from as usize];
                }
            }
            #[unroll]
            for i in 0..comptime!((kind.depth * kind.columns).div_ceil(units)) {
                let place = UNIT_POS + i * units;
                let (step, x) = (start + place / kind.columns, place % kind.columns);
                if place < comptime!(kind.depth * kind.columns) && first_column + x < n && step < k
                {
                    let from = b_start + (first_column + x) * b_column + step * b_step;
                    b_block[place as usize] = b[from as usize];
                }
            }
            sync_cube();
            if is_inside {
                for step in 0..clamp_max(k - start, kind.depth) {
                    sum = add_product::<E>(
                        a_block[(y * kind.depth + step) as usize],
                        b_block[(step * kind.columns + x) as usize],
                        sum,
                        kind,
                    );
                }
            }
            start += kind.depth;
        }
    }
    if is_inside {
        let mut value = alpha.get::<E>() * sum;
        if kind.has_old {
            let place = CUBE_POS_Z * old_matrix + row * old_row + column * old_column;
            value += beta.get::<E>() * old[place as usize];
        }
        let place = CUBE_POS_Z * out_matrix + row * out_row + column * out_column;
        out[place as usize] = value;
    }
}

#[cube]
fn add_product<E: Numeric>(a: E, b: E, sum: E, #[comptime] kind: ElementKind) -> E {
    if kind.is_float {
        E::cast_from(fma(f32::cast_from(a), f32::cast_from(b), f32::cast_from(sum)))
    } else {
        sum + a * b
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Element {
    kind: ElementKind,
    elem: Elem,
}

impl Kernel for Element {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let scalar = || number(if self.kind.is_float { Elem::F32 } else { Elem::I64 }.ty());
        Box::new(multiply_element::MultiplyElement::new(
            target.settings([self.kind.rows * self.kind.columns, 1, 1]),
            device,
            properties,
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
            (),
            (),
            scalar(),
            scalar(),
            self.kind,
            self.elem.ty(),
        ))
    }
}

/// A matrix, or a batch of them, in memory.
#[derive(Debug, Clone, Copy)]
struct Matrices<'a> {
    memory: &'a DataPtr,
    /// Where they start, in bytes.
    start: usize,
    /// The distances to the next row, column and matrix, in elements.
    row: i64,
    column: i64,
    matrix: i64,
}

impl<'a> Matrices<'a> {
    /// A tensor with one, two or three dimensions. A vector is a column.
    fn new(meta: &TensorMeta, memory: &'a DataPtr) -> Matrices<'a> {
        let start = meta.storage_offset() as usize * meta.itemsize();
        let (row, column, matrix) = match *meta.strides() {
            [row] => (row, 1, 0),
            [row, column] => (row, column, 0),
            [matrix, row, column] => (row, column, matrix),
            _ => unreachable!("the shape functions let only matrices through"),
        };
        Matrices { memory, start, row, column, matrix }
    }

    fn transpose(self) -> Matrices<'a> {
        Matrices { row: self.column, column: self.row, ..self }
    }

    fn skip(self, rows: i64, matrices: i64, itemsize: usize) -> Matrices<'a> {
        let elements = rows * self.row + matrices * self.matrix;
        Matrices { start: self.start + elements as usize * itemsize, ..self }
    }
}

/// `beta·old + alpha·(a @ b)`.
#[derive(Debug, Clone, Copy)]
struct Product<'a> {
    elem: Elem,
    /// `a` has the size `m` x `k`, and `b` has `k` x `n`.
    sizes: [i64; 3],
    batch: i64,
    a: Matrices<'a>,
    b: Matrices<'a>,
    old: Option<(Matrices<'a>, Scalar)>,
    out: Matrices<'a>,
    alpha: Scalar,
}

/// How many products of two numbers a command computes at most, so that the screen can be drawn in
/// between. The first number is for tiles, the second for elements.
const MAX_WORK: [i64; 2] = [1 << 37, 1 << 33];

impl<'a> Product<'a> {
    fn transpose(self) -> Product<'a> {
        let [m, n, k] = self.sizes;
        Product {
            sizes: [n, m, k],
            a: self.b.transpose(),
            b: self.a.transpose(),
            old: self.old.map(|(old, beta)| (old.transpose(), beta)),
            out: self.out.transpose(),
            ..self
        }
    }

    /// Whether the kernel for tiles can compute this on a device with the blocks for it.
    fn fits_tiles(&self) -> bool {
        let [m, n, _] = self.sizes;
        let block = i64::from(BLOCK);
        self.elem == Elem::F32 && m >= block && n >= block
    }

    fn push(mut self, queue: &mut Queue) -> Result<()> {
        if self.out.row == 1 && self.out.column != 1 {
            self = self.transpose();
        }
        let is_tiled = self.fits_tiles() && queue.has_matrix_blocks();
        let [m, n, k] = self.sizes;
        let max_work = MAX_WORK[usize::from(!is_tiled)];
        // Whole matrices, or rows of one matrix.
        let max_batch = (max_work / (m * n * k).max(1)).max(1);
        let max_rows = (max_work / (n * k).max(1) / MAX_ROWS).max(1) * MAX_ROWS;
        for first in (0..self.batch).step_by(max_batch as usize) {
            for row in (0..m).step_by(max_rows as usize) {
                let itemsize = self.elem.nbytes();
                let part = Product {
                    sizes: [max_rows.min(m - row), n, k],
                    batch: max_batch.min(self.batch - first),
                    a: self.a.skip(row, first, itemsize),
                    b: self.b.skip(0, first, itemsize),
                    old: self.old.map(|(old, beta)| (old.skip(row, first, itemsize), beta)),
                    out: self.out.skip(row, first, itemsize),
                    ..self
                };
                if is_tiled && part.fits_tiles() {
                    part.push_tiles(queue)?;
                } else {
                    part.push_elements(queue)?;
                }
            }
        }
        Ok(())
    }

    fn push_tiles(&self, queue: &mut Queue) -> Result<()> {
        let [m, n, k] = self.sizes;
        let blocks = |length: i64| match length / i64::from(BLOCK) {
            0..2 => 1,
            2..4 => 2,
            _ => 4u8,
        };
        let (a_is_transposed, a_stride) = lines(self.a.row, self.a.column, k);
        let (b_is_transposed, b_stride) = lines(self.b.row, self.b.column, n);
        let kernel = Tile(TileKind {
            rows: blocks(m),
            columns: blocks(n),
            a_is_transposed,
            b_is_transposed,
            is_plain: self.old.is_none() && self.alpha.equal(1.0) && self.out.column == 1,
            has_old: self.old.is_some(),
        });
        let tiles = |length: i64, blocks: u8| (length as u32).div_ceil(u32::from(blocks) * BLOCK);
        let groups = [tiles(n, kernel.0.columns), tiles(m, kernel.0.rows), self.batch as u32];
        let (old, beta) = self.old.unwrap_or((self.out, Scalar::Long(0)));
        let command = self
            .bind(Command::new(&kernel, groups), old)
            .dims(&[m, n, k, a_stride, self.a.matrix, b_stride, self.b.matrix])
            .dims(&[old.row, old.column, old.matrix])
            .dims(&[self.out.row, self.out.column, self.out.matrix])
            .f32(self.alpha.to::<f64>()? as f32)
            .f32(beta.to::<f64>()? as f32);
        queue.push(command)
    }

    fn push_elements(&self, queue: &mut Queue) -> Result<()> {
        let [m, n, k] = self.sizes;
        // Narrow outputs need no threadgroup memory, because few threads read the same element.
        let (rows, columns, depth) = match (m, n) {
            (_, ..8) => (256 / (n as u32).next_power_of_two(), (n as u32).next_power_of_two(), 0),
            (..8, _) => ((m as u32).next_power_of_two(), 256 / (m as u32).next_power_of_two(), 0),
            _ => (32, 32, 32),
        };
        let kind = ElementKind {
            rows,
            columns,
            depth,
            is_float: self.elem.is_float(),
            has_old: self.old.is_some(),
        };
        let kernel = Element { kind, elem: self.elem };
        let groups = [(n as u32).div_ceil(columns), (m as u32).div_ceil(rows), self.batch as u32];
        let (old, beta) = self.old.unwrap_or((self.out, Scalar::Long(0)));
        let command = self
            .bind(Command::new(&kernel, groups), old)
            .dims(&[m, n, k, self.a.row, self.a.column, self.a.matrix])
            .dims(&[self.b.row, self.b.column, self.b.matrix])
            .dims(&[old.row, old.column, old.matrix])
            .dims(&[self.out.row, self.out.column, self.out.matrix]);
        queue.push(if self.elem.is_float() {
            command.f32(self.alpha.to::<f64>()? as f32).f32(beta.to::<f64>()? as f32)
        } else {
            command.i64(self.alpha.to()?).i64(beta.to()?)
        })
    }

    fn bind(&self, command: Command<'a>, old: Matrices<'a>) -> Command<'a> {
        command
            .read(self.a.memory, self.a.start, u32::MAX)
            .read(self.b.memory, self.b.start, u32::MAX)
            .read(old.memory, old.start, u32::MAX)
            .write(self.out.memory, self.out.start, u32::MAX)
    }
}

/// The largest tile, in rows. Parts of a matrix are multiples of it.
const MAX_ROWS: i64 = 32;

/// Whether the neighbours in memory are in a column and not in a row, and the distance between such
/// lines. `columns` is their number.
fn lines(row: i64, column: i64, columns: i64) -> (bool, i64) {
    if column == 1 || (columns == 1 && row != 1) { (false, row) } else { (true, column) }
}

/// Whether neighbours in a row or in a column are neighbours in memory.
fn has_lines(tensor: &Tensor) -> bool {
    let (sizes, strides) = (tensor.sizes(), tensor.strides());
    let rank = sizes.len();
    rank == 1 || strides[rank - 1] == 1 || strides[rank - 2] == 1 || sizes[rank - 1] == 1
}

/// The kernel of all products: `beta·old + alpha·(a @ b)`. `b` may be a vector.
pub(crate) fn multiply(
    old: Option<(&Tensor, Scalar)>,
    a: &Tensor,
    b: &Tensor,
    alpha: Scalar,
    out: &Tensor,
) -> Result<()> {
    let elem = Elem::computed(out.dtype(), "addmm")?;
    torch_check!(
        a.dtype() == out.dtype() && b.dtype() == out.dtype(),
        "expected matrices of the type {}, but got {} and {}",
        out.dtype(),
        a.dtype(),
        b.dtype()
    );
    // With a factor of 0, the old elements do not count even if they are infinite.
    let (a_sizes, b_sizes) = (a.sizes(), b.sizes());
    let rank = a_sizes.len();
    let fits = match (rank, b_sizes.len()) {
        (2, 1) => a_sizes[1] == b_sizes[0] && *out.sizes() == a_sizes[..1],
        (2, 2) => a_sizes[1] == b_sizes[0] && *out.sizes() == [a_sizes[0], b_sizes[1]],
        (3, 3) => {
            a_sizes[0] == b_sizes[0]
                && a_sizes[2] == b_sizes[1]
                && *out.sizes() == [a_sizes[0], a_sizes[1], b_sizes[2]]
        }
        _ => false,
    };
    torch_check!(
        fits,
        "matrices of the sizes {a_sizes:?} and {b_sizes:?} have no product of the size {:?}",
        out.sizes()
    );
    let old = match old {
        Some((old, beta)) if !beta.equal(0.0) => Some((expand_addend(old, out)?, beta)),
        _ => None,
    };
    if out.numel() == 0 {
        return Ok(());
    }
    if a.numel() == 0 {
        // The sum of no products is 0. This also refuses a factor that the type cannot hold.
        match old {
            Some((old, beta)) => ops::mul_out::call(&old, &wrapped_scalar_tensor(beta)?, out)?,
            None => ops::zero_::call(out)?,
        };
        return Ok(());
    }
    if !has_lines(a) {
        let a = ops::contiguous::call(a, MemoryFormat::Contiguous)?;
        return multiply(old.as_ref().map(|(old, beta)| (old, *beta)), &a, b, alpha, out);
    }
    if !has_lines(b) {
        let b = ops::contiguous::call(b, MemoryFormat::Contiguous)?;
        return multiply(old.as_ref().map(|(old, beta)| (old, *beta)), a, &b, alpha, out);
    }
    let mut tensors = vec![(a, Access::Read), (b, Access::Read), (out, Access::Write)];
    tensors.extend(old.as_ref().map(|(old, _)| (old, Access::Read)));
    let operands = KernelOperands::new(tensors);
    let locked = operands.lock()?;
    let matrices = |arg: usize| -> Result<Matrices> {
        let meta = operands.meta(arg);
        Ok(Matrices::new(meta, locked.guard().data_ptr(meta.storage()?)?))
    };
    let (m, k) = (a_sizes[rank - 2], a_sizes[rank - 1]);
    let n = if b_sizes.len() == 1 { 1 } else { b_sizes[rank - 1] };
    let batch = if rank == 3 { a_sizes[0] } else { 1 };
    let product = Product {
        elem,
        sizes: [m, n, k],
        batch,
        a: matrices(0)?,
        b: matrices(1)?,
        old: old.as_ref().map(|(_, beta)| Ok::<_, Error>((matrices(3)?, *beta))).transpose()?,
        out: matrices(2)?,
        alpha,
    };
    product.push(&mut *queue(out.device())?)
}

/// The variants of the operators above for which the caller names the type of the result. Only those
/// for `float16` and `bfloat16` can have another one than their inputs, and those are not computed on
/// GPUs here.
pub(crate) fn multiply_as(
    old: Option<(&Tensor, Scalar)>,
    a: &Tensor,
    b: &Tensor,
    out_dtype: ScalarType,
    alpha: Scalar,
    out: Option<&Tensor>,
) -> Result<Tensor> {
    torch_check!(
        a.dtype() == b.dtype(),
        "mat1 and mat2 must have the same dtype, but got {} and {}",
        a.dtype(),
        b.dtype()
    );
    let is_half = matches!(a.dtype(), ScalarType::Half | ScalarType::BFloat16);
    torch_check!(
        out_dtype == a.dtype() || (is_half && out_dtype == ScalarType::Float),
        "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs"
    );
    torch_check!(
        out.is_none_or(|out| out.dtype() == out_dtype),
        "out_dtype must be the same as the dtype of the provided out tensor"
    );
    torch_check!(
        old.is_none_or(|(old, _)| [out_dtype, a.dtype()].contains(&old.dtype())),
        "self dtype must match either out_dtype or mat1 dtype"
    );
    Elem::computed(a.dtype(), "addmm")?;
    torch_check!(
        a.dim() == b.dim() && matches!(a.dim(), 2 | 3),
        "expected two matrices or two batches of matrices, but got tensors with {} and {} dimensions",
        a.dim(),
        b.dim()
    );
    let new;
    let out = match out {
        Some(out) => out,
        None => {
            let mut sizes = a.sizes();
            let last = sizes.len() - 1;
            sizes[last] = b.try_size(-1)?;
            new = ops::empty::call(&sizes, Some(out_dtype), None, Some(a.device()), None, None)?;
            &new
        }
    };
    multiply(old, a, b, alpha, out)?;
    Ok(out.shallow_clone())
}
