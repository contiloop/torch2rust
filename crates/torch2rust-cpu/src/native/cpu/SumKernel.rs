// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/SumKernel.cpp (missing: nansum_kernel_impl)

//! Sums.
//!
//! Floating point numbers are added in groups of 16, the results of the groups in groups again, and
//! so on over four levels. So only numbers of a similar size meet, and the error stays small for any
//! length, as in the original. A level here holds eight vectors instead of four, which keeps the
//! processor busier.

use super::binary_ops_kernel::Integer;
use super::loops::{Stored, VecOp};
use super::reduce::{Fold, FoldSingle, reduce};
use super::vec::functional::lanes_below;
use super::vec::{Isa, Real, Vectorized};
use crate::vec_op;
use torch2rust_aten::{TensorIterator, at_dispatch_floating_types, at_dispatch_integral_types};
use torch2rust_c10::{Result, ScalarType};

const LEVELS: usize = 4;

/// The lanes of the widest vector.
const MAX_LANES: usize = 64;

/// Vectors of a level.
const VECTORS: usize = 8;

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
        // Goes down all rows with as many columns as the registers hold.
        let mut column = 0;
        while column < columns {
            let left = columns - column;
            // SAFETY: the columns are some of those that the caller vouches for.
            unsafe {
                let (out, from) = (out.add(column), from.add(column));
                column += if left >= VECTORS * T::Vec::<I>::SIZE {
                    add_columns::<T, T::Vec<I>, M, VECTORS>(self.0, out, from, stride, rows)
                } else if left >= T::Vec::<I>::SIZE {
                    add_columns::<T, T::Vec<I>, M, 1>(self.0, out, from, stride, rows)
                } else {
                    let [sum] = cascade::<T, T::Vec<I>, M, 1>(self.0, from, stride, rows, left);
                    (T::Vec::<I>::loadu_first(out, left) + sum).storeu_first(out, left);
                    left
                };
            }
        }
    }
}

/// Adds the sums of the first `N` vectors of all rows to `out`. Returns how many columns these are.
///
/// # Safety
/// The elements can be read, and nobody else uses those of `out`.
#[inline(always)]
unsafe fn add_columns<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>, const N: usize>(
    map: M,
    out: *mut T,
    from: *const T,
    stride: isize,
    rows: usize,
) -> usize {
    // SAFETY: passed on.
    unsafe {
        let sums = cascade::<T, V, M, N>(map, from, stride, rows, V::SIZE);
        for (k, sum) in sums.into_iter().enumerate() {
            let out = out.add(k * V::SIZE);
            (V::loadu(out) + sum).storeu(out);
        }
    }
    N * V::SIZE
}

/// Adds the first `N` vectors of some rows, which are `stride` bytes apart, to the sums. Only `count` lanes of
/// a vector are read, and the others are zero.
///
/// # Safety
/// The elements can be read.
#[inline(always)]
unsafe fn add_rows<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>, const N: usize>(
    map: M,
    sums: &mut [V; N],
    from: *const T,
    stride: isize,
    rows: usize,
    count: usize,
) {
    // In registers during the loop.
    let mut own = *sums;
    for row in 0..rows {
        let from = from.wrapping_byte_offset(row as isize * stride);
        for (k, sum) in own.iter_mut().enumerate() {
            let from = from.wrapping_add(k * V::SIZE);
            // SAFETY: passed on.
            let x = unsafe {
                if count == V::SIZE { V::loadu(from) } else { V::loadu_first(from, count) }
            };
            *sum = *sum + map.call([x]);
        }
    }
    *sums = own;
}

/// The sums of the first `N` vectors of all rows, level by level.
///
/// # Safety
/// As for [`add_rows`].
#[inline(always)]
unsafe fn cascade<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>, const N: usize>(
    map: M,
    from: *const T,
    stride: isize,
    rows: usize,
    count: usize,
) -> [V; N] {
    let mut levels = [[V::zero(); N]; LEVELS];
    let power = level_power(rows);
    let step = 1 << power;
    let at = |row: usize| from.wrapping_byte_offset(row as isize * stride);
    let mut row = 0;
    while row + step <= rows {
        // SAFETY: passed on.
        unsafe { add_rows::<T, V, M, N>(map, &mut levels[0], at(row), stride, step, count) };
        row += step;
        for level in 1..LEVELS {
            let lower = std::mem::replace(&mut levels[level - 1], [V::zero(); N]);
            for (sum, own) in levels[level].iter_mut().zip(&lower) {
                *sum = *sum + *own;
            }
            if row & ((step - 1) << (level as u32 * power)) != 0 {
                break;
            }
        }
    }
    let [mut sums, higher @ ..] = levels;
    // SAFETY: passed on.
    unsafe { add_rows::<T, V, M, N>(map, &mut sums, at(row), stride, rows - row, count) };
    if row > 0 {
        for level in &higher {
            for (sum, own) in sums.iter_mut().zip(level) {
                *sum = *sum + *own;
            }
        }
    }
    sums
}

/// The sum of fewer than four vectors in the order of the original: one sum of the vectors, then the
/// elements that are left, and to them the lanes one after another. So numbers that nearly cancel leave
/// the same rest.
///
/// # Safety
/// `len` elements can be read.
#[inline(always)]
unsafe fn short_row_sum<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>>(
    map: M,
    from: *const T,
    len: usize,
) -> T {
    let add_lanes = |mut sum: T, vector: V, count: usize| {
        let mut lanes = [T::ZERO; MAX_LANES];
        // SAFETY: no vector has more lanes.
        unsafe { vector.storeu(lanes.as_mut_ptr()) };
        for lane in &lanes[..count] {
            sum = sum + *lane;
        }
        sum
    };
    const { assert!(V::SIZE <= MAX_LANES) };
    let mut sums = V::zero();
    let mut place = 0;
    while place + V::SIZE <= len {
        // SAFETY: the vector ends at `len` at the latest.
        sums = sums + map.call([unsafe { V::loadu(from.add(place)) }]);
        place += V::SIZE;
    }
    let mut sum = T::ZERO;
    if place < len {
        // SAFETY: as many elements are left.
        let rest = unsafe { V::loadu_first(from.add(place), len - place) };
        sum = add_lanes(sum, map.call([rest]), len - place);
    }
    if place > 0 { add_lanes(sum, sums, V::SIZE) } else { sum }
}

/// # Safety
/// `len` elements can be read.
#[inline(always)]
unsafe fn row_sum<T: Real, V: Vectorized<Element = T>, M: VecOp<T, 1>>(
    map: M,
    from: *const T,
    len: usize,
) -> T {
    if len < 4 * V::SIZE {
        // SAFETY: passed on.
        return unsafe { short_row_sum::<T, V, M>(map, from, len) };
    }
    let width = VECTORS * V::SIZE;
    let rows = len / width;
    // SAFETY: the vectors lie below `len`.
    let mut sums: [V; VECTORS] = unsafe {
        cascade::<T, V, M, VECTORS>(map, from, (width * size_of::<T>()) as isize, rows, V::SIZE)
    };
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
    sums[0].sum()
}

/// A complex row is a matrix with two columns. Sum real and imaginary columns
/// independently with the same cascade and vector instructions as a real tensor.
#[derive(Clone, Copy)]
pub(super) struct ComplexSum;

impl<T: Real + Stored<Memory = T>> Fold<torch2rust_c10::Complex<T>> for ComplexSum
where
    torch2rust_c10::Complex<T>: Stored<Memory = torch2rust_c10::Complex<T>>,
{
    #[inline(always)]
    fn combine(
        self,
        a: torch2rust_c10::Complex<T>,
        b: torch2rust_c10::Complex<T>,
    ) -> torch2rust_c10::Complex<T> {
        torch2rust_c10::Complex::new(a.re + b.re, a.im + b.im)
    }

    #[inline(always)]
    unsafe fn row<I: Isa>(
        self,
        from: *const torch2rust_c10::Complex<T>,
        len: usize,
    ) -> torch2rust_c10::Complex<T> {
        let mut result = [T::ZERO; 2];
        // SAFETY: a row of len complex elements has len pairs of T without padding.
        unsafe {
            CascadeSum(Identity).columns::<I>(
                result.as_mut_ptr(),
                from.cast(),
                (2 * size_of::<T>()) as isize,
                len,
                2,
            );
        }
        torch2rust_c10::Complex::new(result[0], result[1])
    }

    #[inline(always)]
    unsafe fn columns<I: Isa>(
        self,
        out: *mut torch2rust_c10::Complex<T>,
        from: *const torch2rust_c10::Complex<T>,
        stride: isize,
        rows: usize,
        columns: usize,
    ) {
        // SAFETY: twice as many component columns span the same bytes. Stride is in bytes.
        unsafe {
            CascadeSum(Identity).columns::<I>(
                out.cast::<T>(),
                from.cast(),
                stride,
                rows,
                2 * columns,
            );
        }
    }
}

pub fn sum_kernel_impl(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(0).is_complex_type() {
        return torch2rust_aten::at_dispatch_complex_types!(iter.dtype(0),"sum_cpu",T =>
            reduce::<T>(iter,T::default(),ComplexSum));
    }
    let dtype = iter.dtype(0);
    if dtype == ScalarType::Bool {
        return reduce(iter, false, FoldSingle { identity: false, f: |a: bool, b: bool| a | b });
    }
    if dtype.is_integral_type(false) {
        return at_dispatch_integral_types!(dtype, "sum_cpu", T => {
            reduce(iter, 0, FoldSingle { identity: 0, f: <T as Integer>::wrapping_add })
        });
    }
    if dtype.is_reduced_floating_type() {
        return super::reduce_ops_kernel::reduced_rows(iter, |row| {
            super::reduce::reduce_nest::<f32>(row, 0.0, CascadeSum(Identity))
        });
    }
    at_dispatch_floating_types!(dtype, "sum_cpu", T => {
        reduce::<T>(iter, 0.0, CascadeSum(Identity))
    })
}
