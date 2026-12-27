// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/LinearAlgebra.mm (missing: addbmm, addr, cholesky, linalg_inv, linalg_lu_factor, linalg_qr, linalg_solve, triangular_solve)
//   partial aten/src/ATen/native/mps/operations/Blas.mm (missing: vdot)
//   partial aten/src/ATen/native/mps/kernels/LinearAlgebra.metal (missing: decompositions, triangular solve)
//   partial aten/src/ATen/native/cuda/Blas.cpp (missing: _int_mm, _addmm_activation, vdot)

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
//! Several planes can share the steps of a tile and add their results up at the end. That is for small
//! products, which are too few tiles for a whole GPU ([`TileShape`]).
//!
//! A command for tiles that is followed by `relu`, or by the gradient of `relu` in the backward pass, does
//! that as well if nobody else needs the product ([`super::last_step`]).
//!
//! [`Element`] is for everything else: other types and devices without such blocks, where groups copy
//! blocks of the inputs to threadgroup memory because their threads read every element many times,
//! and outputs with fewer than 8 rows or columns, such as vectors.

use super::elem::Elem;
use super::last_step::{Last, LastStep, finish};
use crate::command::{AnyKernel as _, Command, Kernel, MAX_GROUPS, Target, buffer, number};
use crate::joining::{Half, Pair, Part, Side};
use crate::stream::{Queue, queue};
use cubecl::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use smallvec::{SmallVec, smallvec};
use torch2rust_aten::native::linear_algebra::expand_addend;
use torch2rust_aten::scalar_ops::{scalar_tensor_static, wrapped_scalar_tensor};
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{
    Access, DataPtr, Error, MemoryFormat, Result, Scalar, ScalarType, TensorMeta, torch_check,
};

/// Rows and columns of a block that the hardware multiplies.
pub(super) const BLOCK: u32 = 8;
/// The threads that multiply a block together.
pub(super) const TILE_UNITS: u32 = 32;

/// What is fixed when the kernel for tiles is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TileKind {
    /// The blocks of a tile in each direction.
    rows: u8,
    columns: u8,
    a_is_transposed: bool,
    b_is_transposed: bool,
    /// How many planes divide the inner dimension among them.
    planes: u8,
    /// Whether the blocks are the output as they are, with neighbouring elements in a row.
    is_plain: bool,
    has_old: bool,
    /// Whether the old elements are the same for all rows and have no factor, as the bias of a linear layer.
    /// Then the sums begin with them.
    begins_with_old: bool,
    last: Last,
}

pub(super) type Block = cmma::Matrix<f32>;

#[cube]
pub(super) fn load_block(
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
    limit: f32,
    #[comptime] kind: TileKind,
) {
    let rows = comptime!(kind.rows as usize);
    let columns = comptime!(kind.columns as usize);
    let tile_m = comptime!(kind.rows as u32 * BLOCK);
    let tile_n = comptime!(kind.columns as u32 * BLOCK);
    // The first row that belongs to this tile, and the first one that it computes.
    let own_row = CUBE_POS_Y * tile_m;
    let own_column = CUBE_POS_X * tile_n;
    let matrix = CUBE_POS_Z;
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
    let mut a_start = matrix * a_matrix + row * a_row;
    let mut b_start = matrix * b_matrix + column * b_column;

    // The steps of this plane.
    let steps = k / BLOCK;
    let planes = comptime!(kind.planes as u32);
    let mut first = 0u32.runtime();
    let mut end = steps;
    if comptime!(kind.planes > 1) {
        first = PLANE_POS * steps / planes;
        end = (PLANE_POS + 1) * steps / planes;
        a_start += first * BLOCK * a_step;
        b_start += first * BLOCK * b_step;
    }

    let mut sums = Sequence::<Block>::new();
    if kind.begins_with_old {
        // As many equal rows as a block has.
        let mut rows_of_old = Shared::<[f32]>::new_slice(comptime!((tile_n * BLOCK) as usize));
        let old_start = matrix * old_matrix + column * old_column;
        #[unroll]
        for i in 0..comptime!(tile_n * BLOCK / TILE_UNITS) {
            let place = UNIT_POS_PLANE + i * TILE_UNITS;
            rows_of_old[place as usize] = old[(old_start + place % tile_n) as usize];
        }
        sync_plane();
        #[unroll]
        for _ in 0..rows {
            #[unroll]
            for j in 0..columns {
                let start = comptime!(j as u32 * BLOCK).runtime();
                sums.push(load_block(&rows_of_old, start, tile_n, MatrixIdent::Accumulator, false));
            }
        }
    } else {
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
    }
    // Two at a time, which reads whole cache lines.
    for _ in 0..(end - first) / 2 {
        #[unroll]
        for _ in 0..2 {
            multiply_step(
                a, a_start, a_stride, a_row, b, b_start, b_stride, b_column, &sums, kind, false,
            );
            a_start += BLOCK * a_step;
            b_start += BLOCK * b_step;
        }
    }
    if (end - first) % 2 == 1 {
        multiply_step(
            a, a_start, a_stride, a_row, b, b_start, b_stride, b_column, &sums, kind, false,
        );
        a_start += BLOCK * a_step;
        b_start += BLOCK * b_step;
    }

    let mut a_filled = Shared::<[f32]>::new_slice(comptime!((tile_m * BLOCK) as usize));
    let mut b_filled = Shared::<[f32]>::new_slice(comptime!((tile_n * BLOCK) as usize));
    let rest = k % BLOCK;
    if rest > 0 && PLANE_POS + 1 == planes {
        #[unroll]
        for i in 0..comptime!(tile_m * BLOCK / TILE_UNITS) {
            let place = UNIT_POS_PLANE + i * TILE_UNITS;
            let (row, step) = (place / BLOCK, place % BLOCK);
            let mut value = 0.0f32;
            if step < rest {
                value = a[(a_start + row * a_row + step * a_step) as usize];
            }
            a_filled[place as usize] = value;
        }
        #[unroll]
        for i in 0..comptime!(tile_n * BLOCK / TILE_UNITS) {
            let place = UNIT_POS_PLANE + i * TILE_UNITS;
            let (step, column) = (place / tile_n, place % tile_n);
            let mut value = 0.0f32;
            if step < rest {
                value = b[(b_start + column * b_column + step * b_step) as usize];
            }
            b_filled[place as usize] = value;
        }
        sync_plane();
        multiply_step(
            &a_filled, 0u32, BLOCK, BLOCK, &b_filled, 0u32, tile_n, 1u32, &sums, kind, true,
        );
    }

    let is_whole = row == own_row && column == own_column;
    let start = matrix * out_matrix + row * out_row + column * out_column;
    if comptime!(kind.is_plain && kind.planes == 1) && is_whole {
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
        // Every plane puts its part of the sums there, and then all threads add them up.
        let size = comptime!(tile_m * tile_n);
        let mut tile = Shared::<[f32]>::new_slice(comptime!((size * planes) as usize));
        #[unroll]
        for i in 0..rows {
            #[unroll]
            for j in 0..columns {
                let place = comptime!(i as u32 * BLOCK * tile_n + j as u32 * BLOCK);
                let sum = &sums[comptime!(i * columns + j)];
                let place = PLANE_POS * size + place;
                let end = tile.len();
                cmma::store(&mut tile[place as usize..end], sum, tile_n, MatrixLayout::RowMajor);
            }
        }
        sync_cube();
        let old_start = matrix * old_matrix + row * old_row + column * old_column;
        let units = comptime!(TILE_UNITS * planes);
        #[unroll]
        for i in 0..comptime!(size.div_ceil(units)) {
            let place = UNIT_POS + i * units;
            let (y, x) = (place / tile_n, place % tile_n);
            if place < size && row + y >= own_row && column + x >= own_column {
                let mut sum = tile[place as usize];
                #[unroll]
                for plane in 1..planes {
                    sum += tile[(place + plane * size) as usize];
                }
                let mut value = alpha * sum;
                let old_place = old_start + y * old_row + x * old_column;
                if comptime!(kind.has_old && !kind.begins_with_old) {
                    value += beta * old[old_place as usize];
                }
                let place = start + y * out_row + x * out_column;
                out[place as usize] = finish::<f32>(value, old, old_place, limit, kind.last);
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
            target.settings([TILE_UNITS * u32::from(self.0.planes), 1, 1]),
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
            (),
            self.0,
        ))
    }
}

/// See [`super::last_step`].
pub(super) fn add_last_step(product: Half, step: LastStep) -> Option<Pair> {
    let Tile(mut kind) = product.kernel.as_any().downcast_ref::<Tile>()?.clone();
    kind.last = step.last;
    let &[m, n, _, _, _, _, _, _, _, _, out_row, out_column, out_matrix] = product.words else {
        return None;
    };
    // The step goes through the memory of the output from the start to the end.
    let batch = product.groups[2];
    let is_dense = [(n, 1), (1, m)].contains(&(out_row, out_column))
        && (batch == 1 || out_matrix == m * n)
        && step.count == m.checked_mul(n)?.checked_mul(batch)?;
    let &[alpha, beta, _] = product.floats else { return None };
    if !is_dense || (kind.has_old && step.last.has_old()) {
        return None;
    }
    kind.is_plain = false;
    let mut words = SmallVec::from_slice(product.words);
    use Access::{Read, Write};
    use Side::{After, Before};
    if step.last.has_old() {
        words[7..10].copy_from_slice(&[out_row, out_column, out_matrix]);
    }
    // Without old elements, the kernel does not look at the buffer.
    let old = step.old(if kind.has_old { 2 } else { 0 });
    Some(Pair {
        kernel: Tile(kind).to_shared(),
        groups: product.groups,
        buffers: smallvec![(Before, 0, Read), (Before, 1, Read), old, (After, 0, Write)],
        floats: smallvec![alpha, beta, step.limit],
        longs: SmallVec::new(),
        words,
        part: Part::ALL,
    })
}

/// How the threads of a group divide the work of [`multiply_element`] and [`multiply_narrow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Division {
    /// Each thread computes an element, from blocks of the inputs in threadgroup memory.
    Blocks,
    /// Several threads share an element. This says whether the threads of a plane do, or compute
    /// neighbouring elements. Either way they should read neighbours in memory.
    Narrow { planes_share: bool },
}

/// What is fixed when the kernels for elements are compiled, apart from the type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ElementKind {
    division: Division,
    is_float: bool,
    has_old: bool,
}

/// The rows and columns of the output that a group computes, and how many steps along the inner
/// dimension it copies to threadgroup memory at once.
const SIDE: u32 = 32;

/// Every tensor has three strides, to the next row, column and matrix.
#[cube(launch_unchecked)]
fn multiply_element<E: Numeric, S: Numeric>(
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
    #[define(S)] _s: ElemType,
) {
    let (y, x) = (UNIT_POS / SIDE, UNIT_POS % SIDE);
    let (row, column) = (CUBE_POS_Y * SIDE + y, CUBE_POS_X * SIDE + x);
    let a_start = CUBE_POS_Z * a_matrix + row * a_row;
    let b_start = CUBE_POS_Z * b_matrix + column * b_column;
    let mut a_block = Shared::<[E]>::new_slice((SIDE * SIDE) as usize);
    let mut b_block = Shared::<[E]>::new_slice((SIDE * SIDE) as usize);

    let mut sum = S::from_int(0);
    let mut start = 0u32;
    while start < k {
        sync_cube();
        // The threads are numbered by the row and the step of `a`, and by the step and the column of
        // `b`.
        if row < m && start + x < k {
            a_block[UNIT_POS as usize] = a[(a_start + (start + x) * a_step) as usize];
        }
        if column < n && start + y < k {
            b_block[UNIT_POS as usize] = b[(b_start + (start + y) * b_step) as usize];
        }
        sync_cube();
        if row < m && column < n {
            for step in 0..clamp_max(k - start, SIDE) {
                let (a, b) = (y * SIDE + step, step * SIDE + x);
                sum = add_product::<S>(
                    S::cast_from(a_block[a as usize]),
                    S::cast_from(b_block[b as usize]),
                    sum,
                    kind,
                );
            }
        }
        start += SIDE;
    }
    if row < m && column < n {
        let mut value = alpha.get::<S>() * sum;
        if kind.has_old {
            let place = CUBE_POS_Z * old_matrix + row * old_row + column * old_column;
            value += beta.get::<S>() * S::cast_from(old[place as usize]);
        }
        let place = CUBE_POS_Z * out_matrix + row * out_row + column * out_column;
        out[place as usize] = E::cast_from(value);
    }
}

/// For outputs with few rows or columns. A group computes 32 elements, each with 32 threads, which
/// take turns along the inner dimension.
#[cube(launch_unchecked)]
fn multiply_narrow<E: Numeric, S: Numeric>(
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
    #[define(S)] _s: ElemType,
) {
    let mut own = UNIT_POS % SIDE;
    let mut lane = UNIT_POS / SIDE;
    if comptime!(kind.division == Division::Narrow { planes_share: true }) {
        own = UNIT_POS / SIDE;
        lane = UNIT_POS % SIDE;
    }
    let element = CUBE_POS_X * SIDE + own;
    let row = element / n;
    let column = element - row * n;
    let is_inside = row < m;

    let mut sums = Shared::<[S]>::new_slice((SIDE * SIDE) as usize);
    let mut sum = S::from_int(0);
    if is_inside {
        let mut a_place = CUBE_POS_Z * a_matrix + row * a_row + lane * a_step;
        let mut b_place = CUBE_POS_Z * b_matrix + column * b_column + lane * b_step;
        let mut step = lane;
        while step < k {
            sum = add_product::<S>(
                S::cast_from(a[a_place as usize]),
                S::cast_from(b[b_place as usize]),
                sum,
                kind,
            );
            a_place += SIDE * a_step;
            b_place += SIDE * b_step;
            step += SIDE;
        }
    }
    sums[(own * SIDE + lane) as usize] = sum;
    sync_cube();
    if is_inside && lane == 0 {
        for other in 1..SIDE {
            sum += sums[(own * SIDE + other) as usize];
        }
        let mut value = alpha.get::<S>() * sum;
        if kind.has_old {
            let place = CUBE_POS_Z * old_matrix + row * old_row + column * old_column;
            value += beta.get::<S>() * S::cast_from(old[place as usize]);
        }
        let place = CUBE_POS_Z * out_matrix + row * out_row + column * out_column;
        out[place as usize] = E::cast_from(value);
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
        let scalar = || number(self.elem.scalar().ty());
        let settings = target.settings([SIDE * SIDE, 1, 1]);
        /// Both kernels have the same arguments.
        macro_rules! build {
            ($kernel:path) => {
                Box::new($kernel(
                    settings,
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
                    self.elem.opmath().ty(),
                ))
            };
        }
        match self.kind.division {
            Division::Blocks => build!(multiply_element::MultiplyElement::new),
            Division::Narrow { .. } => build!(multiply_narrow::MultiplyNarrow::new),
        }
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

    /// The distance from the first element to the last one.
    fn extent(&self, [rows, columns]: [i64; 2], batch: i64) -> i64 {
        (rows - 1) * self.row + (columns - 1) * self.column + (batch - 1) * self.matrix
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

/// The size of a tile in blocks, and how many planes compute it together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TileShape {
    rows: u8,
    columns: u8,
    planes: u8,
}

impl TileShape {
    /// Large tiles need the fewest loads for each product. But a plane has a latency: on an M4 Pro, one
    /// alone takes 38 µs for a tile of 4x4 blocks and an inner dimension of 784, while the whole GPU
    /// could compute 64x784x128 in 3 µs. So small products get smaller tiles, and several planes for
    /// each, until there is work for the whole GPU. The numbers come from measurements of 20 shapes.
    fn choose([m, n, k]: [i64; 3], batch: i64) -> TileShape {
        /// The planes that keep a GPU busy, and the tiles from which on more planes for each only help
        /// if they have many steps, or not at all.
        const BUSY: i64 = 128;
        const MANY_TILES: i64 = 256;
        const VERY_MANY_TILES: i64 = 2048;
        /// The sums of all planes of a group are in its memory. So much of the 32 KB is for them.
        const MAX_SHARED_BLOCKS: i64 = 64;
        const MAX_PLANES: i64 = 16;

        let block = i64::from(BLOCK);
        // Sizes up to the same power of two share a compiled kernel, such as those of the last batch
        // of a data set and of the others.
        let class = |size: i64| (size.max(1) as u64).next_power_of_two() as i64;
        let (all_m, all_n) = (class(m), class(n));
        let steps = if k < block { 0 } else { class(k) / block };
        let narrow = if all_m > all_n { (4, 2) } else { (2, 4) };
        let mut smallest = TileShape { rows: 1, columns: 1, planes: 1 };
        for (rows, columns) in [(4, 4), narrow, (2, 2), (1, 2), (2, 1), (1, 1)] {
            let (tile_m, tile_n) = (rows * block, columns * block);
            if tile_m > m || tile_n > n {
                continue;
            }
            let tiles = (all_m / tile_m).max(1) * (all_n / tile_n).max(1) * batch;
            let useful = match tiles {
                VERY_MANY_TILES.. => 1,
                MANY_TILES.. => steps / 16,
                _ => steps / 2,
            };
            let room = (MAX_SHARED_BLOCKS / (rows * columns)).min(MAX_PLANES);
            let planes = 1 << useful.clamp(1, room).ilog2();
            smallest = TileShape { rows: rows as u8, columns: columns as u8, planes: planes as u8 };
            if tiles * planes >= BUSY {
                break;
            }
        }
        smallest
    }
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

    /// Whether the places of all elements fit 32 bits, which the kernels use for them.
    fn fits_32_bits(&self) -> bool {
        let [m, n, k] = self.sizes;
        let old = self.old.map_or(0, |(old, _)| old.extent([m, n], self.batch));
        let others = [
            self.a.extent([m, k], self.batch),
            self.b.extent([k, n], self.batch),
            self.out.extent([m, n], self.batch),
        ];
        others.into_iter().all(|extent| extent.max(old) <= u32::MAX.into()) && k < 1 << 28
    }

    /// Whether the kernel for tiles can compute this on a device with the blocks for it.
    fn fits_tiles(&self) -> bool {
        let [m, n, _] = self.sizes;
        let block = i64::from(BLOCK);
        self.elem == Elem::F32 && m >= block && n >= block
    }

    fn push(mut self, queue: &mut Queue) -> Result<()> {
        torch_check!(self.fits_32_bits(), "a matrix is too large for a product on the GPU");
        let is_tiled = self.fits_tiles() && queue.has_matrix_blocks();
        if is_tiled {
            let [_, n, k] = self.sizes;
            let a_is_transposed = lines(self.a.row, self.a.column, k).0;
            let b_is_transposed = lines(self.b.row, self.b.column, n).0;
            // To write a result the other way round costs less than to load both inputs so.
            // For few steps along the inner dimension, it is the other way round.
            let is_worse = a_is_transposed && b_is_transposed && k >= 128;
            if is_worse || (self.out.column != 1 && self.out.row == 1) {
                self = self.transpose();
            }
        }
        let [m, n, k] = self.sizes;
        let max_work = MAX_WORK[usize::from(!is_tiled)];
        // Whole matrices, or rows of one matrix. A group has one matrix, and some of its rows.
        let max_groups = i64::from(MAX_GROUPS);
        let max_batch = (max_work / (m * n * k).max(1)).clamp(1, max_groups);
        let max_rows = (max_work / (n * k).max(1) / MAX_ROWS).clamp(1, max_groups) * MAX_ROWS;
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
        let TileShape { rows, columns, planes } = TileShape::choose(self.sizes, self.batch);
        let (a_is_transposed, a_stride) = lines(self.a.row, self.a.column, k);
        let (b_is_transposed, b_stride) = lines(self.b.row, self.b.column, n);
        let is_bias =
            |(old, beta): &(Matrices, Scalar)| beta.equal(1.0) && old.row == 0 && old.column == 1;
        let begins_with_old =
            planes == 1 && self.alpha.equal(1.0) && self.old.as_ref().is_some_and(is_bias);
        let is_product = self.alpha.equal(1.0) && (self.old.is_none() || begins_with_old);
        let kernel = Tile(TileKind {
            rows,
            columns,
            planes,
            a_is_transposed,
            b_is_transposed,
            is_plain: is_product && self.out.column == 1,
            has_old: self.old.is_some(),
            begins_with_old,
            last: Last::Nothing,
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
            .f32(beta.to::<f64>()? as f32)
            .f32(0.0);
        queue.push(command)
    }

    fn push_elements(&self, queue: &mut Queue) -> Result<()> {
        let [m, n, k] = self.sizes;
        let block = i64::from(BLOCK);
        let division = match (m, n) {
            (_, n) if n < block => Division::Narrow { planes_share: self.a.column == 1 },
            (m, _) if m < block => Division::Narrow { planes_share: self.b.column != 1 },
            _ => Division::Blocks,
        };
        let kind = ElementKind {
            division,
            is_float: self.elem.opmath() == Elem::F32,
            has_old: self.old.is_some(),
        };
        let kernel = Element { kind, elem: self.elem };
        let count = |size: i64| (size as u32).div_ceil(SIDE);
        let groups = match division {
            Division::Blocks => [count(n), count(m), self.batch as u32],
            Division::Narrow { .. } => [count(m * n), 1, self.batch as u32],
        };
        let (old, beta) = self.old.unwrap_or((self.out, Scalar::Long(0)));
        let command = self
            .bind(Command::new(&kernel, groups), old)
            .dims(&[m, n, k, self.a.row, self.a.column, self.a.matrix])
            .dims(&[self.b.row, self.b.column, self.b.matrix])
            .dims(&[old.row, old.column, old.matrix])
            .dims(&[self.out.row, self.out.column, self.out.matrix]);
        queue.push(if self.elem == Elem::F64 {
            command.f64(self.alpha.to()?).f64(beta.to()?)
        } else if self.elem.is_float() {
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
    if out.device().is_cuda() && a.dim() == 3 && a.numel() != 0 && out.numel() != 0 && !a.is_complex() {
        // CUDA dispatches on batch1 before it checks the other matrix.
        super::elem::Dispatch::Product("baddbmm").check(a.device(), a.dtype())?;
    }
    let elem = Elem::computed(out.dtype().to_real_value_type(), "addmm")?;
    torch_check!(
        (a.dtype() == out.dtype() && b.dtype() == out.dtype())
            || (out.device().is_cuda() && a.dim() == 3 && a.numel() == 0),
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
    // CUDA addmv multiplies the original addend for an empty matrix.
    // addmm expands it first. Both cast beta to the addend type.
    if out.device().is_cuda() && rank == 2 && a.numel() == 0 {
        match old {
            Some((addend, beta)) if !beta.equal(0.0) && (b.dim() == 1 || out.numel() != 0) => {
                let factor = scalar_tensor_static(beta, addend.dtype())?;
                let value =
                    if b.dim() == 1 { addend.shallow_clone() } else { expand_addend(addend, out)? };
                ops::mul_out::call(&value, &factor, out)?;
            }
            _ => {
                ops::zero_::call(out)?;
            }
        }
        return Ok(());
    }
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
            Some((old, beta)) if out.device().is_cuda() && rank == 3 => {
                // The structured operator copies the addend into the result
                // dtype before CUDA handles a product with no summands.
                let value = ops::to_dtype::call(&old, out.dtype(), false, false, None)?;
                ops::mul_out::call(&value, &wrapped_scalar_tensor(beta)?, out)?
            }
            Some((old, beta)) => ops::mul_out::call(&old, &wrapped_scalar_tensor(beta)?, out)?,
            None => ops::zero_::call(out)?,
        };
        return Ok(());
    }
    let name = match (rank, b.dim(), old.is_some()) {
        (3, _, true) => "baddbmm",
        (3, _, false) => "bmm",
        (_, 1, _) => "addmv",
        (_, _, true) => "addmm",
        _ => "mm",
    };
    if !out.is_complex() || out.dtype() == ScalarType::ComplexHalf {
        super::elem::Dispatch::Product(name).check(out.device(), out.dtype())?;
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
    if out.is_complex() {
        return product.push_complex(&mut *queue(out.device())?);
    }
    product.push(&mut *queue(out.device())?)
}

/// The variants of the operators above for which the caller names the type of the result. Only those
/// for `float16` and `bfloat16` can have another one than their inputs.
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
    if is_half && (out_dtype != a.dtype() || old.is_some_and(|(x, _)| x.dtype() != a.dtype())) {
        let addend =
            old.map(|(x, beta)| x.try_to(ScalarType::Float).map(|v| (v, beta))).transpose()?;
        let old = addend.as_ref().map(|(x, beta)| (x, *beta));
        multiply(old, &a.try_to(ScalarType::Float)?, &b.try_to(ScalarType::Float)?, alpha, out)?;
    } else {
        multiply(old, a, b, alpha, out)?;
    }
    Ok(out.shallow_clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_fit_and_keep_the_gpu_busy() {
        let choose = |m, k, n| {
            let shape = TileShape::choose([m, n, k], 1);
            assert!(i64::from(shape.rows) * 8 <= m && i64::from(shape.columns) * 8 <= n);
            let blocks = shape.rows * shape.columns * shape.planes;
            assert!(blocks <= 64 && shape.planes.is_power_of_two());
            (shape.rows, shape.columns, shape.planes)
        };
        assert_eq!(choose(8, 1, 8), (1, 1, 1));
        assert_eq!(choose(9, 100_000, 100), (1, 2, 16));
        assert_eq!(choose(40, 784, 128), choose(64, 784, 128));
        assert_eq!(choose(64, 784, 128), (2, 4, 8));
        assert_eq!(choose(1024, 1024, 1024), (4, 4, 4));
        assert_eq!(choose(1024, 32, 1024), (4, 4, 1));
        assert_eq!(choose(100_000, 100_000, 100_000), (4, 4, 1));
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ComplexProduct {
    elem: Elem,
    has_old: bool,
}

#[cube(launch_unchecked)]
fn complex_product<E: Float, F: Float>(
    a: &[E],
    b: &[E],
    old: &[E],
    out: &mut [E],
    count: u32,
    m: u32,
    n: u32,
    k: u32,
    ar: u32,
    ac: u32,
    ab: u32,
    br: u32,
    bc: u32,
    bb: u32,
    cr: u32,
    cc: u32,
    cb: u32,
    orow: u32,
    ocol: u32,
    ob: u32,
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    #[comptime] has_old: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let col = i % n;
        let row = (i / n) % m;
        let batch = (i / n) / m;
        let mut re = F::from_int(0);
        let mut im = F::from_int(0);
        for j in 0..k {
            let u = 2u32 * (batch * ab + row * ar + j * ac);
            let v = 2u32 * (batch * bb + j * br + col * bc);
            let (x, y) = crate::native::complex::mul::<F>(
                F::cast_from(a[u as usize]),
                F::cast_from(a[(u + 1) as usize]),
                F::cast_from(b[v as usize]),
                F::cast_from(b[(v + 1) as usize]),
            );
            re += x;
            im += y;
        }
        let alpha = alpha_re.get::<F>();
        let imag = alpha_im.get::<F>();
        if imag == F::from_int(0) {
            re *= alpha;
            im *= alpha;
        } else {
            let (x, y) = crate::native::complex::mul::<F>(re, im, alpha, imag);
            re = x;
            im = y;
        }
        if has_old {
            let t = 2u32 * (batch * cb + row * cr + col * cc);
            let (x, y) = crate::native::complex::mul::<F>(
                F::cast_from(old[t as usize]),
                F::cast_from(old[(t + 1) as usize]),
                beta_re.get::<F>(),
                beta_im.get::<F>(),
            );
            re += x;
            im += y;
        }
        let t = 2u32 * (batch * ob + row * orow + col * ocol);
        out[t as usize] = E::cast_from(re);
        out[(t + 1) as usize] = E::cast_from(im);
    }
}

impl Kernel for ComplexProduct {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let scalar = || number(self.elem.opmath().ty());
        Box::new(complex_product::ComplexProduct::new(
            target.settings([256, 1, 1]),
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
            (),
            scalar(),
            scalar(),
            scalar(),
            scalar(),
            self.has_old,
            self.elem.ty(),
            self.elem.opmath().ty(),
        ))
    }
}

impl Product<'_> {
    fn push_complex(&self, queue: &mut Queue) -> Result<()> {
        let [m, n, k] = self.sizes;
        let (old, beta) = self.old.unwrap_or((self.out, Scalar::Long(0)));
        let count = m * n * self.batch;
        let extents = [
            self.a.extent([m, k], self.batch),
            self.b.extent([k, n], self.batch),
            self.out.extent([m, n], self.batch),
            old.extent([m, n], self.batch),
        ];
        torch_check!(
            count <= i64::from(i32::MAX)
                && k <= i64::from(i32::MAX)
                && extents.into_iter().all(|x| x <= i64::from(i32::MAX)),
            "complex matrix too large for GPU indexing"
        );
        let kernel = ComplexProduct { elem: self.elem, has_old: self.old.is_some() };
        let mut command = self
            .bind(Command::new(&kernel, [(count as u32).div_ceil(256), 1, 1]), old)
            .dims(&[count, m, n, k, self.a.row, self.a.column, self.a.matrix])
            .dims(&[self.b.row, self.b.column, self.b.matrix])
            .dims(&[
                old.row,
                old.column,
                old.matrix,
                self.out.row,
                self.out.column,
                self.out.matrix,
            ]);
        for factor in [self.alpha, beta] {
            let z = factor.to::<torch2rust_c10::Complex<f64>>()?;
            command = if self.elem == Elem::F64 {
                command.f64(z.re).f64(z.im)
            } else {
                command.f32(z.re as f32).f32(z.im as f32)
            };
        }
        queue.push(command)
    }
}
