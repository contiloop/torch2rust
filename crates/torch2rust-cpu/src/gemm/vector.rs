// SPDX-License-Identifier: BSD-3-Clause

//! Matrix times vector, and the inner product.
//!
//! These products use every value of the matrix once, so they are limited by the memory and not by
//! the arithmetic, and packing would only add to it. The matrix is read in the direction in which
//! it is contiguous: as inner products of rows, or as a sum of columns. Eight rows or columns at a
//! time share the loads of the vector, or of the result.

use super::driver::Buffer;
use super::simd::Simd;
use super::tuning::VECTOR_WORK_PER_THREAD;
use super::{Float, MatRef, Numeric};
use crate::engine::{divup, parallel_for, parallel_reduce};
use torch2rust_c10::Result;

/// Rows or columns that a kernel handles at a time.
pub const GROUP: usize = 8;

/// The kernels of one processor level for one type.
pub struct VectorKernel<T: 'static> {
    /// Inner products of up to [`GROUP`] rows with a vector.
    ///
    /// # Safety
    /// `x` and each of the `rows` rows, which start `a_row` elements apart, have `n` values.
    pub dot_rows:
        unsafe fn(rows: usize, n: usize, a: *const T, a_row: isize, x: *const T) -> [T; GROUP],
    /// Adds up to [`GROUP`] columns, each times a factor, to a vector.
    ///
    /// # Safety
    /// `y` and each of the `factors.len()` columns, which start `a_column` elements apart, have `m`
    /// values, and nobody else uses those of `y`.
    pub add_columns: unsafe fn(m: usize, a: *const T, a_column: isize, factors: &[T], y: *mut T),
}

/// See [`VectorKernel::dot_rows`]. `R` is the number of rows and `U` the number of vectors after
/// which the loop repeats: `R * U` sums hide the latency of the additions.
///
/// # Safety
/// As for [`VectorKernel::dot_rows`].
#[inline(always)]
unsafe fn dot_group<S: Simd, const R: usize, const U: usize>(
    n: usize,
    a: *const S::Element,
    a_row: isize,
    x: *const S::Element,
) -> [S::Element; GROUP] {
    let zero = S::splat(S::Element::ZERO);
    let mut sums = [[zero; U]; R];
    let mut j = 0;
    // SAFETY: all accesses lie below `n` in `x` and in the rows, for which the caller vouches.
    unsafe {
        while j + U * S::LANES <= n {
            for u in 0..U {
                let at = j + u * S::LANES;
                let factor = S::load(x.add(at));
                for (i, sums) in sums.iter_mut().enumerate() {
                    let row = a.offset(i as isize * a_row);
                    sums[u] = sums[u].add_vector_product(S::load(row.add(at)), factor);
                }
            }
            j += U * S::LANES;
        }
        while j < n {
            let count = S::LANES.min(n - j);
            let factor = S::load_first(x.add(j), count);
            for (i, sums) in sums.iter_mut().enumerate() {
                let row = a.offset(i as isize * a_row);
                sums[0] = sums[0].add_vector_product(S::load_first(row.add(j), count), factor);
            }
            j += count;
        }
    }
    let mut result = [S::Element::ZERO; GROUP];
    for (result, sums) in result.iter_mut().zip(sums) {
        *result = sums.into_iter().fold(zero, S::add).sum();
    }
    result
}

/// See [`VectorKernel::add_columns`]. `R` is the number of columns.
///
/// # Safety
/// As for [`VectorKernel::add_columns`].
#[inline(always)]
unsafe fn add_group<S: Simd, const R: usize>(
    m: usize,
    a: *const S::Element,
    a_column: isize,
    factors: &[S::Element],
    y: *mut S::Element,
) {
    let factors: [S; R] = std::array::from_fn(|j| S::splat(factors[j]));
    let mut i = 0;
    // SAFETY: all accesses lie below `m` in `y` and in the columns, for which the caller vouches.
    unsafe {
        while i + S::LANES <= m {
            let mut sum = S::load(y.add(i));
            for (j, factor) in factors.into_iter().enumerate() {
                let column = a.offset(j as isize * a_column);
                sum = sum.add_vector_product(S::load(column.add(i)), factor);
            }
            sum.store(y.add(i));
            i += S::LANES;
        }
        if i < m {
            let count = m - i;
            let mut sum = S::load_first(y.add(i), count);
            for (j, factor) in factors.into_iter().enumerate() {
                let column = a.offset(j as isize * a_column);
                sum = sum.add_vector_product(S::load_first(column.add(i), count), factor);
            }
            sum.store_first(y.add(i), count);
        }
    }
}

/// # Safety
/// As for [`VectorKernel::dot_rows`].
#[inline(always)]
pub unsafe fn dot_rows<S: Simd>(
    rows: usize,
    n: usize,
    a: *const S::Element,
    a_row: isize,
    x: *const S::Element,
) -> [S::Element; GROUP] {
    // SAFETY: passed on.
    unsafe {
        match rows {
            1 => dot_group::<S, 1, 8>(n, a, a_row, x),
            2 => dot_group::<S, 2, 4>(n, a, a_row, x),
            3 => dot_group::<S, 3, 4>(n, a, a_row, x),
            4 => dot_group::<S, 4, 4>(n, a, a_row, x),
            5 => dot_group::<S, 5, 2>(n, a, a_row, x),
            6 => dot_group::<S, 6, 2>(n, a, a_row, x),
            7 => dot_group::<S, 7, 2>(n, a, a_row, x),
            8 => dot_group::<S, 8, 2>(n, a, a_row, x),
            _ => unreachable!("a group has at most {GROUP} rows"),
        }
    }
}

/// # Safety
/// As for [`VectorKernel::add_columns`].
#[inline(always)]
pub unsafe fn add_columns<S: Simd>(
    m: usize,
    a: *const S::Element,
    a_column: isize,
    factors: &[S::Element],
    y: *mut S::Element,
) {
    // SAFETY: passed on.
    unsafe {
        match factors.len() {
            1 => add_group::<S, 1>(m, a, a_column, factors, y),
            2 => add_group::<S, 2>(m, a, a_column, factors, y),
            3 => add_group::<S, 3>(m, a, a_column, factors, y),
            4 => add_group::<S, 4>(m, a, a_column, factors, y),
            5 => add_group::<S, 5>(m, a, a_column, factors, y),
            6 => add_group::<S, 6>(m, a, a_column, factors, y),
            7 => add_group::<S, 7>(m, a, a_column, factors, y),
            8 => add_group::<S, 8>(m, a, a_column, factors, y),
            _ => unreachable!("a group has at most {GROUP} columns"),
        }
    }
}

/// A vector that can be read: the first value and the distance between values.
#[derive(Clone, Copy)]
pub struct Vector<T> {
    pub data: *const T,
    pub stride: isize,
}

/// A vector that can be written.
#[derive(Clone, Copy)]
pub struct VectorMut<T> {
    pub data: *mut T,
    pub stride: isize,
}

impl<T> Vector<T> {
    /// The address of value `i`. Closures call this instead of using the fields, so that they
    /// capture the vector, which threads may share, and not the pointer.
    ///
    /// # Safety
    /// The vector has a value `i`.
    pub unsafe fn at(&self, i: usize) -> *const T {
        // SAFETY: the caller vouches for the value.
        unsafe { self.data.offset(i as isize * self.stride) }
    }
}

impl<T> VectorMut<T> {
    /// As [`Vector::at`].
    ///
    /// # Safety
    /// The vector has a value `i`.
    pub unsafe fn at(&self, i: usize) -> *mut T {
        // SAFETY: the caller vouches for the value.
        unsafe { self.data.offset(i as isize * self.stride) }
    }
}

// SAFETY: these are addresses. Whoever uses them answers for the accesses.
unsafe impl<T: Sync> Sync for Vector<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for VectorMut<T> {}

/// `y = alpha * A * x + beta * y`, where `beta` is not used to read `y` if it is 0.
///
/// # Safety
/// `x` has as many values as `a` has columns, `y` as many as `a` has rows, and nobody else uses
/// those of `y`.
pub unsafe fn multiply_vector<T: Float>(
    kernel: &VectorKernel<T>,
    alpha: T,
    a: MatRef<'_, T>,
    x: Vector<T>,
    beta: T,
    y: VectorMut<T>,
) -> Result<()> {
    let (m, n) = (a.rows(), a.columns());
    let (a_row, a_column) = (a.row_stride(), a.column_stride());
    let update = |i: usize, sum: T| {
        let term = if alpha == T::ONE { sum } else { alpha * sum };
        // SAFETY: `i` is below `m`, and each value is updated by one thread.
        unsafe {
            let y = y.at(i);
            *y = if beta == T::ZERO { term } else { beta * *y + term };
        }
    };
    if a_column == 1 {
        let mut buffer = None;
        // SAFETY: `x` has `n` values.
        let x = unsafe { contiguous(x, n, &mut buffer)? };
        let x = Vector { data: x, stride: 1 };
        let first_row = Vector { data: a.as_ptr(), stride: 1 };
        if m <= GROUP {
            // Too few rows to share, so the threads share the columns.
            let sums = parallel_reduce(
                0..n,
                divup(VECTOR_WORK_PER_THREAD, m),
                [T::ZERO; GROUP],
                |part, _| {
                    // SAFETY: the part lies in the rows and in `x`.
                    unsafe {
                        let (a, x) = (first_row.at(part.start), x.at(part.start));
                        (kernel.dot_rows)(m, part.len(), a, a_row, x)
                    }
                },
                |left, right| std::array::from_fn(|i| left[i] + right[i]),
            );
            (0..m).for_each(|i| update(i, sums[i]));
            return Ok(());
        }
        let rows_of = Vector { data: a.as_ptr(), stride: a_row };
        parallel_for(0..m.div_ceil(GROUP), divup(VECTOR_WORK_PER_THREAD, GROUP * n), |groups| {
            for first in groups.map(|group| group * GROUP) {
                let rows = GROUP.min(m - first);
                // SAFETY: the rows lie in the matrix, and `x` has `n` values.
                let sums = unsafe { (kernel.dot_rows)(rows, n, rows_of.at(first), a_row, x.at(0)) };
                (0..rows).for_each(|i| update(first + i, sums[i]));
            }
        });
        return Ok(());
    }
    if a_row == 1 || m == 1 {
        let mut buffer = None;
        let sums = if y.stride == 1 && (beta == T::ZERO || beta == T::ONE) {
            y.data
        } else {
            buffer.insert(Buffer::new(m)?).as_mut_ptr()
        };
        let is_in_place = sums == y.data;
        let sums = VectorMut { data: sums, stride: 1 };
        // A cache line has 16 values of `f32`, and two threads should not write to one.
        parallel_for(0..m.div_ceil(16), divup(VECTOR_WORK_PER_THREAD, 16 * n), |parts| {
            let (first, end) = (parts.start * 16, m.min(parts.end * 16));
            // SAFETY: the rows from `first` to `end` belong to this thread, and all accesses stay
            // inside the matrix and the vectors.
            unsafe {
                let part = sums.at(first);
                if !is_in_place || beta == T::ZERO {
                    (0..end - first).for_each(|i| *part.add(i) = T::ZERO);
                }
                for column in (0..n).step_by(GROUP) {
                    let count = GROUP.min(n - column);
                    let mut factors = [T::ZERO; GROUP];
                    for (j, factor) in factors[..count].iter_mut().enumerate() {
                        *factor = alpha * *x.at(column + j);
                    }
                    let a = a.as_ptr().add(first).offset(column as isize * a_column);
                    (kernel.add_columns)(end - first, a, a_column, &factors[..count], part);
                }
                if !is_in_place {
                    for i in first..end {
                        let (sum, y) = (*sums.at(i), y.at(i));
                        *y = if beta == T::ZERO { sum } else { beta * *y + sum };
                    }
                }
            }
        });
        return Ok(());
    }
    // Neither the rows nor the columns are contiguous.
    parallel_for(0..m, divup(VECTOR_WORK_PER_THREAD / 4, n), |rows| {
        for i in rows {
            let mut sum = T::ZERO;
            for j in 0..n {
                // SAFETY: the indices lie in the matrix and in `x`.
                sum += unsafe {
                    let row = a.as_ptr().offset(i as isize * a_row);
                    *row.offset(j as isize * a_column) * *x.at(j)
                };
            }
            update(i, sum);
        }
    });
    Ok(())
}

/// The vector itself, or a copy with adjacent values in `buffer`.
///
/// # Safety
/// `x` has `n` values.
unsafe fn contiguous<T: Float>(
    x: Vector<T>,
    n: usize,
    buffer: &mut Option<Buffer<T>>,
) -> Result<*const T> {
    if x.stride == 1 || n == 1 {
        return Ok(x.data);
    }
    let copy = buffer.insert(Buffer::new(n)?).as_mut_ptr();
    for j in 0..n {
        // SAFETY: the caller vouches for `x`, and the buffer has `n` elements.
        unsafe { *copy.add(j) = *x.data.offset(j as isize * x.stride) };
    }
    Ok(copy)
}
