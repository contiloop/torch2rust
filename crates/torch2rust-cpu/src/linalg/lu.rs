// SPDX-License-Identifier: BSD-3-Clause

//! Gaussian elimination with partial pivoting, by halves of the columns (S. Toledo, Locality of
//! reference in LU decomposition with partial pivoting, SIAM J. Matrix Anal. Appl. 18, 1997).

use super::field::Field;
use super::matrix::{Mat, View};
use super::triangular::{Triangle, solve_left};
use super::vector::axpy;
use crate::engine::parallel_for;
use torch2rust_c10::SharedPtr;

/// Up to this many columns are eliminated one by one.
const BASE: usize = 8;

const UNIT_LOWER: Triangle = Triangle { upper: false, unit: true };
const UPPER: Triangle = Triangle { upper: true, unit: false };

/// `P A = L U` in place. `pivots[i]` is the row, counted from 1, with which row `i` was exchanged.
/// Returns 0 or the index of the first zero on the diagonal of `U`.
pub fn lu_factor<T: Field>(a: Mat<'_, T>, pivots: &mut [i32]) -> i32 {
    let k = a.rows().min(a.columns());
    let (mut left, mut right) = a.split_columns(k);
    let info = eliminate(left.rb(), pivots);
    if right.columns() > 0 {
        swap_rows(right.rb(), pivots, false);
        solve_left(left.view().block((0, 0), k, k), UNIT_LOWER, right);
    }
    info
}

/// The factorization of a matrix with at least as many rows as columns.
fn eliminate<T: Field>(mut a: Mat<'_, T>, pivots: &mut [i32]) -> i32 {
    let (m, n) = (a.rows(), a.columns());
    if n <= BASE {
        return unblocked(a, pivots);
    }
    let half = n / 2;
    let (first, last) = pivots.split_at_mut(half);
    let (mut left, right) = a.rb().split_columns(half);
    let info = eliminate(left.rb(), first);
    let mut right = right;
    swap_rows(right.rb(), first, false);
    let (mut top, mut bottom) = right.split_rows(half);
    let left_view = left.view();
    solve_left(left_view.block((0, 0), half, half), UNIT_LOWER, top.rb());
    T::multiply(-T::Real::ONE, left_view.block((half, 0), m - half, half), top.view(), bottom.rb());
    let last_info = eliminate(bottom, last);
    swap_rows(left.split_rows(half).1, last, false);
    for pivot in last {
        *pivot += half as i32;
    }
    match (info, last_info) {
        (0, 0) => 0,
        (0, info) => info + half as i32,
        (info, _) => info,
    }
}

fn unblocked<T: Field>(mut a: Mat<'_, T>, pivots: &mut [i32]) -> i32 {
    let n = a.columns();
    let mut info = 0;
    for j in 0..n {
        let column = &a.column(j)[j..];
        let (mut best, mut largest) = (0, column[0].abs1());
        for (i, x) in column.iter().enumerate().skip(1) {
            let size = x.abs1();
            if size > largest {
                (best, largest) = (i, size);
            }
        }
        pivots[j] = (j + best) as i32 + 1;
        let pivot = column[best];
        if pivot == T::ZERO {
            if info == 0 {
                info = j as i32 + 1;
            }
        } else {
            a.swap_rows(j, j + best);
            for x in &mut a.column_mut(j)[j + 1..] {
                *x = *x / pivot;
            }
        }
        for k in j + 1..n {
            let (from, to) = a.two_columns(j, k);
            axpy(-to[j], &from[j + 1..], &mut to[j + 1..]);
        }
    }
    info
}

/// Exchanges rows as the pivots say, or takes the exchanges back.
pub(super) fn swap_rows<T: Field>(mut a: Mat<'_, T>, pivots: &[i32], backward: bool) {
    let (rows, columns, stride) = (a.rows(), a.columns(), a.stride());
    let data = SharedPtr::new(a.as_mut_ptr().cast());
    parallel_for(0..columns, (1 << 16) / pivots.len().max(1), |part| {
        for j in part {
            // SAFETY: each thread has columns of its own.
            let column = unsafe {
                std::slice::from_raw_parts_mut(data.get().cast::<T>().add(j * stride), rows)
            };
            if backward {
                for (i, pivot) in pivots.iter().enumerate().rev() {
                    column.swap(i, *pivot as usize - 1);
                }
            } else {
                for (i, pivot) in pivots.iter().enumerate() {
                    column.swap(i, *pivot as usize - 1);
                }
            }
        }
    });
}

/// `A X = B`, or `A^T X = B` or `A^H X = B`, from the factors of `A`. The pivots must be rows of it.
pub fn lu_solve<T: Field>(
    lu: View<'_, T>,
    pivots: &[i32],
    mut b: Mat<'_, T>,
    transpose: bool,
    conjugate: bool,
) {
    if !transpose {
        swap_rows(b.rb(), pivots, false);
        solve_left(lu, UNIT_LOWER, b.rb());
        return solve_left(lu, UPPER, b);
    }
    let lu = if conjugate { lu.h() } else { lu.t() };
    solve_left(lu, Triangle { upper: false, unit: false }, b.rb());
    solve_left(lu, Triangle { upper: true, unit: true }, b.rb());
    swap_rows(b, pivots, true);
}
