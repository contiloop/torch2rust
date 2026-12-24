// SPDX-License-Identifier: BSD-3-Clause

//! Copies a matrix to one that is stored in the other direction.
//!
//! The original has `transpose` functions in `cpu/utils.h`, which call FBGEMM, and
//! `copy_transpose_valid` and `copy_same_type_transpose_` in `Copy.cpp`, which only `copy_` uses. Here
//! the loops of every copy find such matrices.

/// Rows and columns that are copied at a time. That many lines of memory are open in both matrices.
const TILE: usize = 16;

/// Copies the element of row `j` and column `i`, which is at `from + i * from_stride + j`, to
/// `out + j * out_stride + i`. The strides are in bytes, everything else in elements.
///
/// # Safety
/// The elements can be read, and nobody else uses those of `out`.
pub unsafe fn transpose_2d<T: Copy>(
    from: *const T,
    from_stride: isize,
    out: *mut T,
    out_stride: isize,
    rows: usize,
    columns: usize,
) {
    for row in (0..rows).step_by(TILE) {
        for column in (0..columns).step_by(TILE) {
            // SAFETY: the tile is a part of the matrices.
            unsafe {
                let from = from.byte_offset(column as isize * from_stride).add(row);
                let out = out.byte_offset(row as isize * out_stride).add(column);
                if rows - row >= TILE && columns - column >= TILE {
                    full_tile(from, from_stride, out, out_stride);
                } else {
                    let (rows, columns) = (TILE.min(rows - row), TILE.min(columns - column));
                    tile(from, from_stride, out, out_stride, rows, columns);
                }
            }
        }
    }
}

/// # Safety
/// As for [`transpose_2d`].
#[inline(always)]
unsafe fn tile<T: Copy>(
    from: *const T,
    from_stride: isize,
    out: *mut T,
    out_stride: isize,
    rows: usize,
    columns: usize,
) {
    for j in 0..rows {
        for i in 0..columns {
            // SAFETY: passed on.
            unsafe {
                *out.byte_offset(j as isize * out_stride).add(i) =
                    *from.byte_offset(i as isize * from_stride).add(j);
            }
        }
    }
}

/// # Safety
/// As for [`transpose_2d`], for [`TILE`] rows and columns.
#[inline(always)]
unsafe fn full_tile<T: Copy>(from: *const T, from_stride: isize, out: *mut T, out_stride: isize) {
    #[cfg(target_arch = "aarch64")]
    if size_of::<T>() == 4 {
        // SAFETY: passed on. An element is moved as an integer of its size.
        return unsafe { tile_of_4_bytes(from.cast(), from_stride, out.cast(), out_stride) };
    }
    // SAFETY: passed on.
    unsafe { tile(from, from_stride, out, out_stride, TILE, TILE) }
}

/// # Safety
/// As for [`full_tile`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn tile_of_4_bytes(from: *const u32, from_stride: isize, out: *mut u32, out_stride: isize) {
    use std::arch::aarch64::*;
    for row in (0..TILE).step_by(4) {
        for column in (0..TILE).step_by(4) {
            // SAFETY: the 16 elements are a part of the tile, and every processor of this target has
            // NEON.
            unsafe {
                let line = |i: usize| {
                    vld1q_u32(from.byte_offset((column + i) as isize * from_stride).add(row))
                };
                let [a, b, c, d] = [line(0), line(1), line(2), line(3)];
                let as_u64 = |x: uint32x4_t| vreinterpretq_u64_u32(x);
                let (ab0, ab1) = (as_u64(vtrn1q_u32(a, b)), as_u64(vtrn2q_u32(a, b)));
                let (cd0, cd1) = (as_u64(vtrn1q_u32(c, d)), as_u64(vtrn2q_u32(c, d)));
                let lines = [
                    vtrn1q_u64(ab0, cd0),
                    vtrn1q_u64(ab1, cd1),
                    vtrn2q_u64(ab0, cd0),
                    vtrn2q_u64(ab1, cd1),
                ];
                for (j, line) in lines.into_iter().enumerate() {
                    let out = out.byte_offset((row + j) as isize * out_stride).add(column);
                    vst1q_u32(out, vreinterpretq_u32_u64(line));
                }
            }
        }
    }
}
