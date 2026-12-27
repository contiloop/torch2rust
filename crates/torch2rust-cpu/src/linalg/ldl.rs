// SPDX-License-Identifier: BSD-3-Clause

//! `A = L D L^T` or `L D L^H` for symmetric or Hermitian matrices that need not be definite, with the
//! pivoting of J. R. Bunch and L. Kaufman, Some stable methods for calculating inertia and solving
//! symmetric linear systems, Math. Comp. 31, 1977 (Golub and Van Loan, section 4.4). `D` has blocks of
//! one or two rows. The pivots are those of LAPACK.

use super::field::{Field, Real};
use super::matrix::{Mat, View};
use super::vector::axpy;

/// How numbers on the other side of the diagonal look.
fn mirror<T: Field>(x: T, hermitian: bool) -> T {
    if hermitian { x.conj() } else { x }
}

/// The diagonal of a Hermitian matrix is real, whatever is in memory.
fn on_diagonal<T: Field>(x: T, hermitian: bool) -> T {
    if hermitian { T::from_real(x.re()) } else { x }
}

/// The place of the largest number, counted from `first`.
fn largest<T: Field>(numbers: impl Iterator<Item = T>, first: usize) -> (usize, T::Real) {
    let mut best = (first, T::Real::ZERO);
    for (i, x) in numbers.enumerate() {
        if x.abs1() > best.1 {
            best = (first + i, x.abs1());
        }
    }
    best
}

/// Factors the matrix in the lower triangle in place. A positive pivot is the row, counted from 1, with
/// which one row was exchanged. Two equal negative ones stand for a block of two rows, of which the
/// second was exchanged. Returns 0 or the index of the first block of `D` that is zero.
pub fn ldl_factor<T: Field>(mut a: Mat<'_, T>, pivots: &mut [i32], hermitian: bool) -> i32 {
    let n = a.rows();
    let alpha = (T::Real::ONE + T::Real::from_f64(17.0).sqrt()) / T::Real::from_f64(8.0);
    let mut info = 0;
    let mut k = 0;
    while k < n {
        let own = on_diagonal(a.at(k, k), hermitian);
        a.set(k, k, own);
        let size = own.abs1();
        let (row, column_max) = largest(a.column(k)[k + 1..].iter().copied(), k + 1);
        if size.max(column_max) == T::Real::ZERO || size.is_nan() {
            if info == 0 {
                info = k as i32 + 1;
            }
            pivots[k] = k as i32 + 1;
            k += 1;
            continue;
        }
        let (mut pivot, mut step) = (k, 1);
        if size < alpha * column_max {
            let (_, before) = largest((k..row).map(|j| a.at(row, j)), k);
            let (_, after) = largest(a.column(row)[row + 1..].iter().copied(), row + 1);
            let row_max = before.max(after);
            if size < alpha * column_max * (column_max / row_max) {
                pivot = row;
                if on_diagonal(a.at(row, row), hermitian).abs1() < alpha * row_max {
                    step = 2;
                }
            }
        }
        let last = k + step - 1;
        if pivot != last {
            exchange(&mut a, k, last, pivot, hermitian);
        }
        if step == 1 {
            eliminate_one(&mut a, k, hermitian);
            pivots[k] = pivot as i32 + 1;
        } else {
            if k + 2 < n {
                eliminate_two(&mut a, k, hermitian);
            }
            pivots[k] = -(pivot as i32 + 1);
            pivots[k + 1] = pivots[k];
        }
        k += step;
    }
    info
}

/// Exchanges the rows and columns `last` and `pivot` of the matrix that is left from column `k` on.
fn exchange<T: Field>(a: &mut Mat<'_, T>, k: usize, last: usize, pivot: usize, hermitian: bool) {
    let (x, y) = a.two_columns(last, pivot);
    x[pivot + 1..].swap_with_slice(&mut y[pivot + 1..]);
    for i in last + 1..pivot {
        let (x, y) = (a.at(i, last), a.at(pivot, i));
        a.set(i, last, mirror(y, hermitian));
        a.set(pivot, i, mirror(x, hermitian));
    }
    a.set(pivot, last, mirror(a.at(pivot, last), hermitian));
    let (x, y) = (a.at(last, last), a.at(pivot, pivot));
    a.set(last, last, on_diagonal(y, hermitian));
    a.set(pivot, pivot, on_diagonal(x, hermitian));
    if last > k {
        a.column_mut(k).swap(last, pivot);
    }
}

fn eliminate_one<T: Field>(a: &mut Mat<'_, T>, k: usize, hermitian: bool) {
    let n = a.rows();
    let inverse = T::ONE / a.at(k, k);
    for j in k + 1..n {
        let factor = -(inverse * mirror(a.at(j, k), hermitian));
        let (x, y) = a.two_columns(k, j);
        axpy(factor, &x[j..], &mut y[j..]);
        a.set(j, j, on_diagonal(a.at(j, j), hermitian));
    }
    for x in &mut a.column_mut(k)[k + 1..] {
        *x = *x * inverse;
    }
}

fn eliminate_two<T: Field>(a: &mut Mat<'_, T>, k: usize, hermitian: bool) {
    let n = a.rows();
    // The inverse of the block, scaled by the number beside the diagonal to avoid overflow.
    let below = a.at(k + 1, k);
    let size = if hermitian { T::from_real(below.modulus()) } else { below };
    let d11 = on_diagonal(a.at(k + 1, k + 1), hermitian) / size;
    let d22 = on_diagonal(a.at(k, k), hermitian) / size;
    let phase = below / size;
    let factor = T::ONE / (d11 * d22 - T::ONE) / size;
    for j in k + 2..n {
        let (x, y) = (a.at(j, k), a.at(j, k + 1));
        let first = factor * (d11 * x - phase * y);
        let second = factor * (d22 * y - mirror(phase, hermitian) * x);
        for (from, factor) in [(k, first), (k + 1, second)] {
            let (x, y) = a.two_columns(from, j);
            axpy(-mirror(factor, hermitian), &x[j..], &mut y[j..]);
        }
        a.set(j, k, first);
        a.set(j, k + 1, second);
        a.set(j, j, on_diagonal(a.at(j, j), hermitian));
    }
}

/// Whether these can be the pivots of a factorization: rows, counted from 1, and negative ones in pairs.
pub fn are_pivots(pivots: &[i32]) -> bool {
    let is_row = |pivot: i32| (1..=pivots.len() as u32).contains(&pivot.unsigned_abs());
    let mut k = 0;
    while k < pivots.len() {
        if !is_row(pivots[k]) || (pivots[k] < 0 && pivots.get(k + 1) != Some(&pivots[k])) {
            return false;
        }
        k += if pivots[k] > 0 { 1 } else { 2 };
    }
    true
}

/// `A X = B` from the factors, in place of `B`. The pivots must be those of a factorization.
pub fn ldl_solve<T: Field>(ld: View<'_, T>, pivots: &[i32], mut b: Mat<'_, T>, hermitian: bool) {
    let n = ld.rows();
    for j in 0..b.columns() {
        let x = b.column_mut(j);
        let mut k = 0;
        while k < n {
            if pivots[k] > 0 {
                x.swap(k, pivots[k] as usize - 1);
                for i in k + 1..n {
                    x[i] = x[i] - ld.at(i, k) * x[k];
                }
                x[k] = x[k] / on_diagonal(ld.at(k, k), hermitian);
                k += 1;
                continue;
            }
            x.swap(k + 1, -pivots[k] as usize - 1);
            for i in k + 2..n {
                x[i] = x[i] - ld.at(i, k) * x[k] - ld.at(i, k + 1) * x[k + 1];
            }
            let below = ld.at(k + 1, k);
            let above = mirror(below, hermitian);
            let d11 = on_diagonal(ld.at(k, k), hermitian) / above;
            let d22 = on_diagonal(ld.at(k + 1, k + 1), hermitian) / below;
            let determinant = d11 * d22 - T::ONE;
            let (first, second) = (x[k] / above, x[k + 1] / below);
            x[k] = (d22 * first - second) / determinant;
            x[k + 1] = (d11 * second - first) / determinant;
            k += 2;
        }
        while k > 0 {
            k -= 1;
            let first = if pivots[k] > 0 { k } else { k - 1 };
            for row in first..=k {
                let mut sum = T::ZERO;
                for (i, &value) in x[..n].iter().enumerate().skip(k + 1) {
                    sum = sum + mirror(ld.at(i, row), hermitian) * value;
                }
                x[row] = x[row] - sum;
            }
            x.swap(k, pivots[k].unsigned_abs() as usize - 1);
            k = first;
        }
    }
}
