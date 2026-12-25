// SPDX-License-Identifier: BSD-3-Clause

//! Copies a matrix to one that is stored in the other direction.
//!
//! The original has `transpose` functions in `cpu/utils.h`, which call FBGEMM, and
//! `copy_transpose_valid` and `copy_same_type_transpose_` in `Copy.cpp`, which only `copy_` uses. Here
//! the loops of every copy find such matrices. The packing of matrix products and convolutions uses
//! [`transpose_rows`].

#[cfg(target_arch = "x86_64")]
use crate::engine::{CpuCapability, get_cpu_capability};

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
                let (rows, columns) = (TILE.min(rows - row), TILE.min(columns - column));
                #[cfg(target_arch = "x86_64")]
                if avx2::suits::<T>() {
                    let line = |i: usize| from.wrapping_byte_offset(i as isize * from_stride);
                    let lines: [*const T; TILE] = std::array::from_fn(line);
                    avx2::transpose(&lines[..columns], rows, out, out_stride, columns);
                    continue;
                }
                if (rows, columns) == (TILE, TILE) {
                    full_tile(from, from_stride, out, out_stride);
                } else {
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

/// Writes lanes that are rows in memory next to each other: element `k` of row `i` goes to
/// `to + k * width + i`.
///
/// # Safety
/// Every row has `len` elements, and there are at most `width` rows. `to` has room for `len * width`
/// elements, which nobody else uses. The places without a row may get any value.
#[inline]
pub unsafe fn transpose_rows<T: Copy>(rows: &[*const T], len: usize, to: *mut T, width: usize) {
    debug_assert!(rows.len() <= width);
    // SAFETY: passed on.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        if size_of::<T>() == 4 {
            let mut lane = 0;
            while lane + 4 <= rows.len() {
                let four = [0, 1, 2, 3].map(|i| rows[lane + i].cast::<u32>());
                transpose_four(four, len, to.add(lane).cast(), width);
                lane += 4;
            }
            for (lane, row) in rows.iter().enumerate().skip(lane) {
                (0..len).for_each(|k| *to.add(k * width + lane) = *row.add(k));
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2::suits::<T>() {
            return avx2::transpose(rows, len, to, (width * size_of::<T>()) as isize, width);
        }
        for k in 0..len {
            for (lane, row) in rows.iter().enumerate() {
                *to.add(k * width + lane) = *row.add(k);
            }
        }
    }
}

/// # Safety
/// As for [`transpose_rows`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose_four(rows: [*const u32; 4], len: usize, to: *mut u32, width: usize) {
    use std::arch::aarch64::*;
    // SAFETY: passed on. Every processor of this target has NEON.
    unsafe {
        let mut k = 0;
        while k + 4 <= len {
            let [a, b, c, d] = rows.map(|row| vld1q_u32(row.add(k)));
            let as_u64 = |x: uint32x4_t| vreinterpretq_u64_u32(x);
            let (ab0, ab1) = (as_u64(vtrn1q_u32(a, b)), as_u64(vtrn2q_u32(a, b)));
            let (cd0, cd1) = (as_u64(vtrn1q_u32(c, d)), as_u64(vtrn2q_u32(c, d)));
            let lines = [
                vtrn1q_u64(ab0, cd0),
                vtrn1q_u64(ab1, cd1),
                vtrn2q_u64(ab0, cd0),
                vtrn2q_u64(ab1, cd1),
            ];
            for (i, line) in lines.into_iter().enumerate() {
                vst1q_u32(to.add((k + i) * width), vreinterpretq_u32_u64(line));
            }
            k += 4;
        }
        for k in k..len {
            (0..4).for_each(|i| *to.add(k * width + i) = *rows[i].add(k));
        }
    }
}

/// The same with the 256-bit vectors of x86.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{CpuCapability, get_cpu_capability};
    use std::arch::x86_64::*;

    /// Whether [`transpose`] can be used for elements of this type.
    #[inline(always)]
    pub fn suits<T>() -> bool {
        matches!(size_of::<T>(), 4 | 8)
            && matches!(get_cpu_capability(), CpuCapability::Avx2 | CpuCapability::Avx512)
    }

    /// Writes element `k` of row `i` to `to + k * stride + i`, where `stride` is in bytes. The first
    /// `width` places of a line may get any value where there is no row.
    ///
    /// # Safety
    /// The processor has AVX2, and `T` has 4 or 8 bytes. Every row has `len` elements, and there are at
    /// most `width` rows. Nobody else uses the first `width` places of the `len` lines.
    #[target_feature(enable = "avx2")]
    pub unsafe fn transpose<T: Copy>(
        rows: &[*const T],
        len: usize,
        to: *mut T,
        stride: isize,
        width: usize,
    ) {
        let lanes = if size_of::<T>() == 4 { 8 } else { 4 };
        let mut lane = 0;
        while lane < rows.len() {
            let left = &rows[lane..];
            // The last vectors may write to places after the rows, or to those of the next line, which
            // gets its own values afterwards.
            let is_only_vector =
                lane == 0 && width > lanes / 2 && stride == (width * size_of::<T>()) as isize;
            let done = if width - lane >= lanes {
                len
            } else if is_only_vector {
                len.saturating_sub(1)
            } else {
                0
            };
            let count = left.len().min(lanes);
            // Rows that do not exist are replaced by one that does.
            let row = |i: usize| left[if i < count { i } else { 0 }];
            // SAFETY: passed on. A line of this group has room for a vector, except in the second case,
            // where the last vector ends in the line that is left out here.
            let k = unsafe {
                let to = to.add(lane);
                if size_of::<T>() == 4 {
                    let rows = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| row(i).cast());
                    eight_rows(rows, done, to.cast(), stride)
                } else {
                    let rows = [0, 1, 2, 3].map(|i| row(i).cast());
                    four_rows(rows, done, to.cast(), stride)
                }
            };
            for k in k..len {
                for (i, row) in left[..count].iter().enumerate() {
                    // SAFETY: passed on.
                    unsafe { *to.byte_offset(k as isize * stride).add(lane + i) = *row.add(k) };
                }
            }
            lane += count;
        }
    }

    /// Writes as many whole blocks of 4 lines as `len` has, each line with 8 numbers. Returns how many
    /// lines that are.
    ///
    /// # Safety
    /// The processor has AVX2, the rows have `len` numbers, and the lines have room for 8.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eight_rows(rows: [*const f32; 8], len: usize, to: *mut f32, stride: isize) -> usize {
        let mut k = 0;
        while k + 4 <= len {
            // SAFETY: the caller vouches for the places.
            unsafe {
                // Loading the upper halves from memory saves shuffles, of which there is one per cycle.
                let load = |i: usize| {
                    let low = _mm256_castps128_ps256(_mm_loadu_ps(rows[i].add(k)));
                    _mm256_insertf128_ps::<1>(low, _mm_loadu_ps(rows[i + 4].add(k)))
                };
                let (a, b, c, d) = (load(0), load(1), load(2), load(3));
                let as_pairs = |x: __m256| _mm256_castps_pd(x);
                let (ab0, ab1) =
                    (as_pairs(_mm256_unpacklo_ps(a, b)), as_pairs(_mm256_unpackhi_ps(a, b)));
                let (cd0, cd1) =
                    (as_pairs(_mm256_unpacklo_ps(c, d)), as_pairs(_mm256_unpackhi_ps(c, d)));
                let store = |i: usize, line: __m256d| {
                    let to = to.byte_offset((k + i) as isize * stride);
                    _mm256_storeu_ps(to, _mm256_castpd_ps(line));
                };
                store(0, _mm256_unpacklo_pd(ab0, cd0));
                store(1, _mm256_unpackhi_pd(ab0, cd0));
                store(2, _mm256_unpacklo_pd(ab1, cd1));
                store(3, _mm256_unpackhi_pd(ab1, cd1));
            }
            k += 4;
        }
        k
    }

    /// Like [`eight_rows`], for blocks of 2 lines with 4 numbers.
    ///
    /// # Safety
    /// As there, with room for 4 numbers.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn four_rows(rows: [*const f64; 4], len: usize, to: *mut f64, stride: isize) -> usize {
        let mut k = 0;
        while k + 2 <= len {
            // SAFETY: the caller vouches for the places.
            unsafe {
                let load = |i: usize| {
                    let low = _mm256_castpd128_pd256(_mm_loadu_pd(rows[i].add(k)));
                    _mm256_insertf128_pd::<1>(low, _mm_loadu_pd(rows[i + 2].add(k)))
                };
                let (a, b) = (load(0), load(1));
                let to = to.byte_offset(k as isize * stride);
                _mm256_storeu_pd(to, _mm256_unpacklo_pd(a, b));
                _mm256_storeu_pd(to.byte_offset(stride), _mm256_unpackhi_pd(a, b));
            }
            k += 2;
        }
        k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every number of rows, places behind them and lengths up to a few vectors. The numbers after the
    /// last row and after the lines must stay.
    fn check<T: Copy + PartialEq + std::fmt::Debug>(number: fn(usize) -> T) {
        for rows in 1..=TILE {
            for (width, len) in
                (rows..=TILE).flat_map(|width| (0..=19).map(move |len| (width, len)))
            {
                let from: Vec<T> = (0..rows * len).map(number).collect();
                let lines: Vec<_> = (0..rows).map(|i| from[i * len..].as_ptr()).collect();
                let mut to = vec![number(1 << 20); len * width + 9];
                // SAFETY: the rows have `len` elements, and the target has room for the lines.
                unsafe { transpose_rows(&lines, len, to.as_mut_ptr(), width) };
                for k in 0..len {
                    for i in 0..rows {
                        let context = (rows, width, len, i, k);
                        assert_eq!(to[k * width + i], number(i * len + k), "{context:?}");
                    }
                }
                assert!(to[len * width..].iter().all(|x| *x == number(1 << 20)));
            }
        }
        for (rows, columns) in (0..40).flat_map(|rows| (0..40).map(move |columns| (rows, columns)))
        {
            let (from_line, out_line) = (rows + 3, columns + 2);
            let from: Vec<T> = (0..columns * from_line).map(number).collect();
            let mut out = vec![number(1 << 20); rows * out_line];
            let size = size_of::<T>() as isize;
            let [from_stride, out_stride] = [from_line, out_line].map(|line| line as isize * size);
            // SAFETY: both matrices lie in the vectors.
            unsafe {
                transpose_2d(
                    from.as_ptr(),
                    from_stride,
                    out.as_mut_ptr(),
                    out_stride,
                    rows,
                    columns,
                );
            }
            for (index, value) in out.iter().enumerate() {
                let (row, column) = (index / out_line, index % out_line);
                let place = if column < columns { column * from_line + row } else { 1 << 20 };
                assert_eq!(*value, number(place), "{rows}x{columns} ({row}, {column})");
            }
        }
    }

    #[test]
    fn every_element_finds_its_place() {
        check(|i| i as u8);
        check(|i| i as u16);
        check(|i| i as f32);
        check(|i| i as f64);
    }
}
