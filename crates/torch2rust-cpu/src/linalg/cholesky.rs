// SPDX-License-Identifier: BSD-3-Clause

//! The Cholesky factorization of symmetric or Hermitian positive definite matrices, by halves
//! (Golub and Van Loan, section 4.2).

use super::field::{Field, Real};
use super::matrix::{Mat, Owned, View};
use super::triangular::{Triangle, solve_left, solve_right};
use super::vector::dot;

const BASE: usize = 32;

/// `A = L L^H`, or `U^H U` if `upper`, in place of that triangle. The other one is neither read nor
/// written. Returns 0 or the order of the first leading minor that is not positive.
pub fn cholesky<T: Field>(mut a: Mat<'_, T>, upper: bool) -> i32 {
    if !upper {
        return lower(a, 0);
    }
    // The factor of the lower triangle of the adjoint is the adjoint of `U`.
    let n = a.rows();
    let mut work = Owned::zeros(n, n);
    let mut l = work.as_mut();
    for i in 0..n {
        for j in 0..=i {
            l.set(i, j, a.at(j, i).conj());
        }
    }
    let info = lower(l.rb(), 0);
    for i in 0..n {
        for (j, to) in a.column_mut(i)[..=i].iter_mut().enumerate() {
            *to = l.at(i, j).conj();
        }
    }
    info
}

fn lower<T: Field>(a: Mat<'_, T>, offset: usize) -> i32 {
    let n = a.rows();
    if n <= BASE {
        return unblocked(a, offset);
    }
    let half = n / 2;
    let [mut a11, _, mut a21, mut a22] = a.split(half, half);
    let info = lower(a11.rb(), offset);
    if info != 0 {
        return info;
    }
    solve_right(a11.view().h(), Triangle { upper: true, unit: false }, a21.rb());
    subtract_square(a21.view(), a22.rb());
    lower(a22, offset + half)
}

/// The lower triangle of `C -= A A^H`.
fn subtract_square<T: Field>(a: View<'_, T>, mut c: Mat<'_, T>) {
    let n = c.rows();
    if n <= BASE {
        // A few products too many cost less than more calls. They must not change the other triangle.
        let mut square = [T::ZERO; BASE * BASE];
        T::multiply(T::Real::ONE, a, a.h(), Mat::new(&mut square, n, n, BASE));
        for (j, square) in square.as_chunks::<BASE>().0.iter().enumerate().take(n) {
            for (c, square) in c.column_mut(j)[j..].iter_mut().zip(&square[j..]) {
                *c = *c - *square;
            }
        }
        return;
    }
    let half = n / 2;
    let (first, last) =
        (a.block((0, 0), half, a.columns()), a.block((half, 0), n - half, a.columns()));
    let [c11, _, mut c21, c22] = c.split(half, half);
    subtract_square(first, c11);
    T::multiply(-T::Real::ONE, last, first.h(), c21.rb());
    subtract_square(last, c22);
}

fn unblocked<T: Field>(mut a: Mat<'_, T>, offset: usize) -> i32 {
    let n = a.rows();
    let mut row = [T::ZERO; BASE];
    for j in 0..n {
        for (k, row) in row[..j].iter_mut().enumerate() {
            *row = a.at(j, k).conj();
        }
        let pivot = a.at(j, j).re() - dot(&row[..j], &row[..j]).re();
        if pivot.is_nan() || pivot <= T::Real::ZERO {
            a.set(j, j, T::from_real(pivot));
            return (offset + j + 1) as i32;
        }
        let pivot = pivot.sqrt();
        a.set(j, j, T::from_real(pivot));
        for (k, factor) in row[..j].iter().enumerate() {
            let (from, to) = a.two_columns(k, j);
            for (to, from) in to[j + 1..].iter_mut().zip(&from[j + 1..]) {
                *to = *to - *factor * *from;
            }
        }
        let inverse = T::Real::ONE / pivot;
        for x in &mut a.column_mut(j)[j + 1..] {
            *x = x.times(inverse);
        }
    }
    0
}

/// The inverse of `L L^H` or `U^H U` in place of the factor, with both triangles. Returns 0 or the index
/// of the first zero on the diagonal.
pub fn cholesky_inverse<T: Field>(mut a: Mat<'_, T>, upper: bool) -> i32 {
    let n = a.rows();
    if let Some(zero) = (0..n).position(|i| a.at(i, i) == T::ZERO) {
        return zero as i32 + 1;
    }
    let mut work = Owned::identity(n);
    let mut inverse = work.as_mut();
    let factor = if upper { a.view().h() } else { a.view() };
    solve_left(factor, Triangle { upper: false, unit: false }, inverse.rb());
    // `A^-1 = L^-H L^-1`
    let inverse = inverse.view();
    let mut result = Owned::zeros(n, n);
    T::multiply(T::Real::ONE, inverse.h(), inverse, result.as_mut());
    let result = result.view();
    for j in 0..n {
        a.set(j, j, T::from_real(result.at(j, j).re()));
        for i in j + 1..n {
            let value = result.at(i, j);
            a.set(i, j, value);
            a.set(j, i, value.conj());
        }
    }
    0
}
