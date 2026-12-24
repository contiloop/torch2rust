// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/SumKernel.cpp (missing: nansum_kernel_impl, complex numbers, half precision)

//! Sums.
//!
//! Floating point numbers are added in groups of 16, the results of the groups in groups again, and
//! so on over four levels. So only numbers of a similar size meet, and the error stays small for any
//! length, as in the original. A level here holds eight vectors instead of four, which keeps the
//! processor busier.

use super::binary_ops_kernel::Integer;
use super::loops::{Stored, VecOp};
use super::reduce::{Fold, FoldSingle, reduce};
use super::vec::functional::{from_fn, lanes_below};
use super::vec::{Isa, Real, Vectorized};
use crate::vec_op;
use std::mem::MaybeUninit;
use torch2rust_aten::{TensorIterator, at_dispatch_floating_types, at_dispatch_integral_types};
use torch2rust_c10::{Result, ScalarType};

const LEVELS: usize = 4;

/// Vectors of a level in a sum along a row.
const VECTORS: usize = 8;

/// Columns that are added at a time. Four levels of them fit into the first cache.
const COLUMNS: usize = 256;

/// How many bits of the number of rows belong to a level.
fn level_power(size: usize) -> u32 {
    (size.max(1).next_power_of_two().ilog2() / LEVELS as u32).max(4)
}

/// Adds the elements, or what a function makes of each.
#[derive(Clone, Copy)]
pub struct CascadeSum<M>(pub M);

vec_op! {
    Identity: |[x]| x;
}

impl<T: Real + Stored<Memory = T>, M: VecOp<T, 1>> Fold<T> for CascadeSum<M> {
    #[inline(always)]
    fn combine(self, a: T, b: T) -> T {
        a + b
    }

    #[inline(always)]
    unsafe fn row<I: Isa>(self, from: *const T, len: usize) -> T {
        // SAFETY: passed on.
        unsafe { row_sum::<T, T::Vec<I>, M>(self.0, from, len) }
    }

    #[inline(always)]
    unsafe fn columns<I: Isa>(
        self,
        out: *mut T,
        from: *const T,
        stride: isize,
        rows: usize,
        columns: usize,
    ) {
        for start in (0..columns).step_by(COLUMNS) {
            // SAFETY: the block is a part of the columns.
            unsafe {
                outer_sum::<T, T::Vec<I>, M>(
                    self.0,
                    out.add(start),
                    from.add(start),
                    stride,
                    rows,
                    COLUMNS.min(columns - start),
                );
            }
        }
    }
}

/// Adds rows of [`VECTORS`] vectors that follow each other.
///
/// # Safety
/// The elements of the rows can be read.
#[inline(always)]
unsafe fn add_wide_rows<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>>(
    map: M,
    sums: &mut [V; VECTORS],
    from: *const T,
    rows: usize,
) {
    // In registers during the loop.
    let mut own = *sums;
    for row in 0..rows {
        for (k, sum) in own.iter_mut().enumerate() {
            // SAFETY: the caller vouches for the row.
            let x = unsafe { V::loadu(from.add((row * VECTORS + k) * V::SIZE)) };
            *sum = *sum + map.call([x]);
        }
    }
    *sums = own;
}

/// # Safety
/// `len` elements can be read.
#[inline(always)]
unsafe fn row_sum<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>>(
    map: M,
    from: *const T,
    len: usize,
) -> T {
    let width = VECTORS * V::SIZE;
    let rows = len / width;
    let mut sums = [V::zero(); VECTORS];
    let power = level_power(rows);
    if rows >> power == 0 {
        // SAFETY: the rows lie below `len`.
        unsafe { add_wide_rows(map, &mut sums, from, rows) };
    } else {
        let mut levels = [[V::zero(); VECTORS]; LEVELS];
        let step = 1 << power;
        let mut row = 0;
        while row + step <= rows {
            // SAFETY: as above.
            unsafe { add_wide_rows(map, &mut levels[0], from.add(row * width), step) };
            row += step;
            for level in 1..LEVELS {
                let lower = std::mem::replace(&mut levels[level - 1], [V::zero(); VECTORS]);
                for (sum, own) in levels[level].iter_mut().zip(&lower) {
                    *sum = *sum + *own;
                }
                if row & ((step - 1) << (level as u32 * power)) != 0 {
                    break;
                }
            }
        }
        // SAFETY: as above.
        unsafe { add_wide_rows(map, &mut levels[0], from.add(row * width), rows - row) };
        for level in &levels {
            for (sum, own) in sums.iter_mut().zip(level) {
                *sum = *sum + *own;
            }
        }
    }
    let mut place = rows * width;
    let mut k = 0;
    while place + V::SIZE <= len {
        // SAFETY: the vector ends at `len` at the latest.
        sums[k] = sums[k] + map.call([unsafe { V::loadu(from.add(place)) }]);
        place += V::SIZE;
        k += 1;
    }
    if place < len {
        // SAFETY: as many elements are left.
        let rest = unsafe { V::loadu_first(from.add(place), len - place) };
        // A function that does not map 0 to 0 must not see the empty lanes.
        let lanes = lanes_below::<V>(len - place);
        sums[k] = sums[k] + V::select(lanes, map.call([rest]), V::zero());
    }
    for distance in [4, 2, 1] {
        for k in 0..distance {
            sums[k] = sums[k] + sums[k + distance];
        }
    }
    sums[0].reduce(|a, b| a + b)
}

/// Adds rows to the `columns` numbers from `sums` on.
///
/// # Safety
/// The elements can be read, and nobody else uses the sums.
#[inline(always)]
unsafe fn add_rows<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>>(
    map: M,
    sums: *mut T,
    from: *const T,
    stride: isize,
    rows: usize,
    columns: usize,
) {
    let mut row = 0;
    while row < rows {
        let from = from.wrapping_byte_offset(row as isize * stride);
        // Many rows at a time, because every group loads and stores the sums.
        // SAFETY: passed on.
        unsafe {
            row += match rows - row {
                8.. => add_group::<T, V, M, 8>(map, sums, from, stride, columns),
                4.. => add_group::<T, V, M, 4>(map, sums, from, stride, columns),
                _ => add_group::<T, V, M, 1>(map, sums, from, stride, columns),
            };
        }
    }
}

/// [`add_rows`] for `ROWS` rows, which is also the result.
///
/// # Safety
/// As there.
#[inline(always)]
unsafe fn add_group<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>, const ROWS: usize>(
    map: M,
    sums: *mut T,
    from: *const T,
    stride: isize,
    columns: usize,
) -> usize {
    let from: [*const T; ROWS] = from_fn(|i| from.wrapping_byte_offset(i as isize * stride));
    let mut column = 0;
    // SAFETY: the loops stay inside the rows, for which the caller vouches.
    unsafe {
        while column + V::SIZE <= columns {
            let mut sum = V::loadu(sums.add(column));
            for from in &from {
                sum = sum + map.call([V::loadu(from.add(column))]);
            }
            sum.storeu(sums.add(column));
            column += V::SIZE;
        }
        if column < columns {
            let left = columns - column;
            let mut sum = V::loadu_first(sums.add(column), left);
            for from in &from {
                sum = sum + map.call([V::loadu_first(from.add(column), left)]);
            }
            sum.storeu_first(sums.add(column), left);
        }
    }
    ROWS
}

/// Adds the sums of 16 rows to the `columns` numbers from `sums` on. The rows are added in registers, a
/// few vectors of each at a time, so that the processor sees one row after the other.
///
/// # Safety
/// As for [`add_rows`].
#[inline(always)]
unsafe fn add_sixteen<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>>(
    map: M,
    sums: *mut T,
    from: *const T,
    stride: isize,
    columns: usize,
) {
    const ROWS: usize = 16;
    let width = VECTORS * V::SIZE;
    let row = |i: usize| from.wrapping_byte_offset(i as isize * stride);
    let mut column = 0;
    // SAFETY: the loops stay inside the rows, for which the caller vouches.
    unsafe {
        while column + width <= columns {
            let mut own = [V::zero(); VECTORS];
            for i in 0..ROWS {
                let from = row(i).add(column);
                for (k, sum) in own.iter_mut().enumerate() {
                    *sum = *sum + map.call([V::loadu(from.add(k * V::SIZE))]);
                }
            }
            for (k, own) in own.iter().enumerate() {
                let to = sums.add(column + k * V::SIZE);
                (V::loadu(to) + *own).storeu(to);
            }
            column += width;
        }
        while column < columns {
            let count = V::SIZE.min(columns - column);
            let mut own = V::zero();
            for i in 0..ROWS {
                own = own + map.call([V::loadu_first(row(i).add(column), count)]);
            }
            let to = sums.add(column);
            (V::loadu_first(to, count) + own).storeu_first(to, count);
            column += count;
        }
    }
}

/// Adds the rows to the `columns` numbers from `out` on, of which there are at most [`COLUMNS`].
///
/// # Safety
/// The elements can be read, and nobody else uses those of `out`.
#[inline(always)]
unsafe fn outer_sum<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>>(
    map: M,
    out: *mut T,
    from: *const T,
    stride: isize,
    rows: usize,
    columns: usize,
) {
    let power = level_power(rows);
    if rows >> power == 0 {
        // SAFETY: passed on.
        return unsafe { add_rows::<T, V, M>(map, out, from, stride, rows, columns) };
    }
    let mut levels = [const { [const { MaybeUninit::<T>::uninit() }; COLUMNS] }; LEVELS];
    levels.iter_mut().for_each(|level| level[..columns].fill(MaybeUninit::new(T::ZERO)));
    let place: [*mut T; LEVELS] = levels.each_mut().map(|level| level.as_mut_ptr().cast());
    let size = size_of::<T>() as isize;
    let step = 1 << power;
    let at = |row: usize| from.wrapping_byte_offset(row as isize * stride);
    let mut row = 0;
    // SAFETY: the rows are those that the caller vouches for. The first `columns` numbers of each
    // level are initialized.
    unsafe {
        while row + step <= rows {
            // The usual step fits into the registers and leaves the first level out.
            let is_joined = step == 16;
            if is_joined {
                add_sixteen::<T, V, M>(map, place[1], at(row), stride, columns);
            } else {
                add_rows::<T, V, M>(map, place[0], at(row), stride, step, columns);
            }
            row += step;
            for level in 1..LEVELS {
                if !is_joined || level > 1 {
                    let lower = place[level - 1];
                    add_rows::<T, V, Identity>(Identity, place[level], lower, size, 1, columns);
                    std::slice::from_raw_parts_mut(lower, columns).fill(T::ZERO);
                }
                if row & ((step - 1) << (level as u32 * power)) != 0 {
                    break;
                }
            }
        }
        add_rows::<T, V, M>(map, place[0], at(row), stride, rows - row, columns);
        for level in place {
            add_rows::<T, V, Identity>(Identity, out, level, size, 1, columns);
        }
    }
}

pub fn sum_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.dtype(0);
    if dtype == ScalarType::Bool {
        return reduce(iter, false, FoldSingle { identity: false, f: |a: bool, b: bool| a | b });
    }
    if dtype.is_integral_type(false) {
        return at_dispatch_integral_types!(dtype, "sum_cpu", T => {
            reduce(iter, 0, FoldSingle { identity: 0, f: <T as Integer>::wrapping_add })
        });
    }
    at_dispatch_floating_types!(dtype, "sum_cpu", T => {
        reduce::<T>(iter, 0.0, CascadeSum(Identity))
    })
}
