// SPDX-License-Identifier: BSD-3-Clause
//
// The estimate of singular values follows dlaic1 of LAPACK 3.12, and the order of the steps of `gelsy`
// dgelsy, with this notice:
//
//   Copyright (c) 1992-2023 The University of Tennessee and The University of Tennessee Research
//   Foundation. All rights reserved.
//   Copyright (c) 2000-2023 The University of California Berkeley. All rights reserved.
//   Copyright (c) 2006-2023 The University of Colorado Denver. All rights reserved.
//
// Its conditions are in the file NOTICE.

//! Least squares problems (Golub and Van Loan, chapter 5).

use super::bidiagonal::svd;
use super::field::{Field, Real};
use super::matrix::{Mat, Owned, View};
use super::qr::{apply_left, geqrf, ormqr, reflector};
use super::triangular::{Triangle, solve_left};
use super::tridiagonal::{largest_element, safe_scale};
use super::vector::{dot, norm};

/// How the solution is found.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Driver {
    /// For matrices of full rank: a QR factorization of the matrix or of its adjoint.
    Qr,
    /// A QR factorization with exchanged columns, which shows the rank.
    PivotedQr,
    /// Singular values, which show the rank.
    SingularValues,
}

const UPPER: Triangle = Triangle { upper: true, unit: false };
const LOWER: Triangle = Triangle { upper: false, unit: false };

/// Finds the shortest `X` that minimizes the norm of `B - A X`. `a` is used up. `b` has as many rows as the
/// longer side of `a`, of which the first ones get `X`. Singular values up to `rcond` times the largest one
/// count as zero. Returns the code of LAPACK and the rank.
pub fn least_squares<T: Field>(
    mut a: Mat<'_, T>,
    mut b: Mat<'_, T>,
    rcond: T::Real,
    singular_values: &mut [T::Real],
    driver: Driver,
) -> (i32, usize) {
    let (m, n) = (a.rows(), a.columns());
    let largest = largest_element(a.view());
    if largest == T::Real::ZERO || m == 0 || n == 0 {
        b.fill(T::ZERO);
        singular_values.fill(T::Real::ZERO);
        return (0, 0);
    }
    let factor = safe_scale(largest);
    if let Some(factor) = factor {
        scale_all(&mut a, factor);
    }
    let (info, rank) = match driver {
        Driver::Qr => (with_qr(a, b.rb()), m.min(n)),
        Driver::PivotedQr => (0, with_pivoted_qr(a, b.rb(), rcond)),
        Driver::SingularValues => with_singular_values(a, b.rb(), rcond, singular_values),
    };
    if let Some(factor) = factor {
        // The solution of a scaled matrix is too short or too long by the factor.
        scale_all(&mut b.split_rows(n).0, factor);
        singular_values.iter_mut().for_each(|s| *s = *s / factor);
    }
    (info, rank)
}

fn scale_all<T: Field>(a: &mut Mat<'_, T>, factor: T::Real) {
    for j in 0..a.columns() {
        a.column_mut(j).iter_mut().for_each(|x| *x = x.times(factor));
    }
}

fn with_qr<T: Field>(mut a: Mat<'_, T>, mut b: Mat<'_, T>) -> i32 {
    let (m, n) = (a.rows(), a.columns());
    let k = m.min(n);
    let mut tau = vec![T::ZERO; k];
    let find_zero =
        |r: View<'_, T>| (0..k).position(|i| r.at(i, i) == T::ZERO).map_or(0, |i| i as i32 + 1);
    if m >= n {
        geqrf(a.rb(), &mut tau);
        let (a, info) = (a.view(), find_zero(a.view()));
        ormqr(a, &tau, b.rb().split_rows(m).0, true, true);
        if info == 0 {
            solve_left(a.block((0, 0), n, n), UPPER, b.split_rows(n).0);
        }
        return info;
    }
    // `A = R^H Q^H`
    let mut adjoint = Owned::copy_of(a.view().h());
    geqrf(adjoint.as_mut(), &mut tau);
    let r = adjoint.view().block((0, 0), m, m);
    let info = find_zero(r);
    if info != 0 {
        return info;
    }
    let (mut y, mut rest) = b.rb().split_rows(m);
    solve_left(r.h(), LOWER, y.rb());
    rest.fill(T::ZERO);
    ormqr(adjoint.view(), &tau, b.split_rows(n).0, true, false);
    0
}

fn with_singular_values<T: Field>(
    mut a: Mat<'_, T>,
    mut b: Mat<'_, T>,
    rcond: T::Real,
    s: &mut [T::Real],
) -> (i32, usize) {
    let (m, n) = (a.rows(), a.columns());
    let k = m.min(n);
    let mut r;
    if m > n {
        // What is below the first rows afterwards is the residual.
        let mut tau = vec![T::ZERO; n];
        geqrf(a.rb(), &mut tau);
        ormqr(a.view(), &tau, b.rb().split_rows(m).0, true, true);
        r = Owned::zeros(n, n);
        let mut r = r.as_mut();
        for j in 0..n {
            r.column_mut(j)[..=j].copy_from_slice(&a.column(j)[..=j]);
        }
    } else {
        r = Owned::copy_of(a.view());
    }
    let (mut u, mut vh) = (Owned::zeros(k, k), Owned::zeros(k, n));
    let info = svd(r.view(), Some(u.as_mut()), s, Some(vh.as_mut()));
    if info != 0 {
        return (info, 0);
    }
    let rcond = if rcond < T::Real::ZERO { T::Real::EPSILON } else { rcond };
    let threshold = (rcond * s[0]).max(T::Real::SAFE_MIN);
    let rank = s.iter().filter(|s| **s > threshold).count();
    let columns = b.columns();
    let mut y = Owned::zeros(k, columns);
    T::multiply(T::Real::ONE, u.view().h(), b.view().block((0, 0), k, columns), y.as_mut());
    let mut scaled = y.as_mut();
    for j in 0..columns {
        for (i, y) in scaled.column_mut(j).iter_mut().enumerate() {
            *y = if i < rank { T::from_parts(y.re() / s[i], y.im() / s[i]) } else { T::ZERO };
        }
    }
    let mut x = b.rb().split_rows(n).0;
    x.fill(T::ZERO);
    T::multiply(T::Real::ONE, vh.view().h(), y.view(), x);
    (0, rank)
}

/// One more row and column of a triangular matrix change its largest or smallest singular value. `x` is
/// the singular vector so far, `w` the new column and `gamma` its number on the diagonal. Returns the new
/// value, and the factors for the old vector and the new component.
fn next_singular_value<T: Field>(
    wants_largest: bool,
    x: &[T],
    old: T::Real,
    w: &[T],
    gamma: T,
) -> (T::Real, T, T) {
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    let number = T::Real::from_f64;
    let eps = T::Real::EPSILON / number(2.0);
    let alpha = dot(x, w);
    let (size_alpha, size_gamma, old) = (Field::modulus(alpha), Field::modulus(gamma), old.abs());
    let unit = |s: T, c: T| {
        let length = Field::modulus(s).hypot(Field::modulus(c));
        (s.times(one / length), c.times(one / length))
    };
    if wants_largest {
        if old == zero {
            let size = size_gamma.max(size_alpha);
            if size == zero {
                return (zero, T::ZERO, T::ONE);
            }
            let (s, c) = (alpha.times(one / size), gamma.times(one / size));
            let length = Field::modulus(s).hypot(Field::modulus(c));
            return (size * length, s.times(one / length), c.times(one / length));
        }
        if size_gamma <= eps * old {
            return (old.hypot(size_alpha), T::ONE, T::ZERO);
        }
        if size_alpha <= eps * old {
            return if size_gamma <= old {
                (old, T::ONE, T::ZERO)
            } else {
                (size_gamma, T::ZERO, T::ONE)
            };
        }
        if old <= eps * size_alpha || old <= eps * size_gamma {
            let length = size_alpha.hypot(size_gamma);
            return (length, alpha.times(one / length), gamma.times(one / length));
        }
        let (p, q) = (size_alpha / old, size_gamma / old);
        let half = (one - p * p - q * q) * number(0.5);
        let c = p * p;
        let t = if half > zero {
            c / (half + (half * half + c).sqrt())
        } else {
            (half * half + c).sqrt() - half
        };
        let (s, c) = unit(
            -(alpha.times(one / old)).times(one / t),
            -(gamma.times(one / old)).times(one / (one + t)),
        );
        return ((t + one).sqrt() * old, s, c);
    }
    if old == zero {
        let (s, c) = if size_gamma.max(size_alpha) == zero {
            (T::ONE, T::ZERO)
        } else {
            (-gamma.conj(), alpha.conj())
        };
        let size = Field::modulus(s).max(Field::modulus(c));
        let (s, c) = unit(s.times(one / size), c.times(one / size));
        return (zero, s, c);
    }
    if size_gamma <= eps * old {
        return (size_gamma, T::ZERO, T::ONE);
    }
    if size_alpha <= eps * old {
        return if size_gamma <= old {
            (size_gamma, T::ZERO, T::ONE)
        } else {
            (old, T::ONE, T::ZERO)
        };
    }
    if old <= eps * size_alpha || old <= eps * size_gamma {
        let length = size_alpha.hypot(size_gamma);
        let (s, c) = (-gamma.conj(), alpha.conj());
        return (old * (size_gamma / length), s.times(one / length), c.times(one / length));
    }
    let (p, q) = (size_alpha / old, size_gamma / old);
    let norm_a = (one + p * p + p * q).max(p * q + q * q);
    let test = one + number(2.0) * (p - q) * (p + q);
    let (alpha, gamma) = (alpha.times(one / old), gamma.times(one / old));
    let four = number(4.0);
    if test >= zero {
        let half = (p * p + q * q + one) * number(0.5);
        let c = q * q;
        let t = c / (half + (half * half - c).abs().sqrt());
        let (s, c) = unit(alpha.times(one / (one - t)), -gamma.times(one / t));
        return ((t + four * eps * eps * norm_a).sqrt() * old, s, c);
    }
    let half = (q * q + p * p - one) * number(0.5);
    let c = p * p;
    let t = if half >= zero {
        -c / (half + (half * half + c).sqrt())
    } else {
        half - (half * half + c).sqrt()
    };
    let (s, c) = unit(-alpha.times(one / t), -gamma.times(one / (one + t)));
    ((one + t + four * eps * eps * norm_a).sqrt() * old, s, c)
}

/// `A P = Q R` with the longest column that is left first at each step. Returns `P` as a list of columns.
fn pivoted_qr<T: Field>(mut a: Mat<'_, T>, tau: &mut [T]) -> Vec<usize> {
    let (m, n) = (a.rows(), a.columns());
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    let mut columns: Vec<usize> = (0..n).collect();
    let mut lengths: Vec<T::Real> = (0..n).map(|j| norm(a.column(j))).collect();
    let mut exact = lengths.clone();
    let tolerance = (T::Real::EPSILON / T::Real::from_f64(2.0)).sqrt();
    let mut work = Vec::new();
    for i in 0..m.min(n) {
        let mut pivot = i;
        for j in i + 1..n {
            if lengths[j] > lengths[pivot] {
                pivot = j;
            }
        }
        if pivot != i {
            a.swap_columns(pivot, i);
            columns.swap(pivot, i);
            lengths[pivot] = lengths[i];
            exact[pivot] = exact[i];
        }
        let own = a.rb().split_rows(i).1.split_columns(i).1;
        let (mut first, rest) = own.split_columns(1);
        let column = first.column_mut(0);
        let (beta, factor) = reflector(column[0], &mut column[1..]);
        tau[i] = factor;
        column[0] = T::ONE;
        apply_left(column, factor, true, rest, &mut work);
        column[0] = T::from_real(beta);
        // The lengths without row `i`. They are computed anew when too many digits have gone.
        for j in i + 1..n {
            if lengths[j] == zero {
                continue;
            }
            let ratio = Field::modulus(a.at(i, j)) / lengths[j];
            let left = (one - ratio * ratio).max(zero);
            let quotient = lengths[j] / exact[j];
            if left * quotient * quotient <= tolerance {
                lengths[j] = norm(&a.column(j)[i + 1..]);
                exact[j] = lengths[j];
            } else {
                lengths[j] = lengths[j] * left.sqrt();
            }
        }
    }
    columns
}

fn with_pivoted_qr<T: Field>(mut a: Mat<'_, T>, mut b: Mat<'_, T>, rcond: T::Real) -> usize {
    let (m, n) = (a.rows(), a.columns());
    let k = m.min(n);
    let mut tau = vec![T::ZERO; k];
    let columns = pivoted_qr(a.rb(), &mut tau);
    // The rank is the size of the largest leading triangle that is not too close to a singular one.
    let mut rank = 0;
    let first = Field::modulus(a.at(0, 0));
    let (mut smallest, mut largest) = (first, first);
    let (mut for_smallest, mut for_largest) = (vec![T::ONE], vec![T::ONE]);
    if first == T::Real::ZERO {
        b.fill(T::ZERO);
        return 0;
    }
    rank += 1;
    while rank < k {
        let column = &a.column(rank)[..rank];
        let gamma = a.at(rank, rank);
        let (new_smallest, s1, c1) =
            next_singular_value(false, &for_smallest, smallest, column, gamma);
        let (new_largest, s2, c2) = next_singular_value(true, &for_largest, largest, column, gamma);
        if new_largest * rcond > new_smallest {
            break;
        }
        for_smallest.iter_mut().for_each(|x| *x = s1 * *x);
        for_largest.iter_mut().for_each(|x| *x = s2 * *x);
        for_smallest.push(c1);
        for_largest.push(c2);
        (smallest, largest) = (new_smallest, new_largest);
        rank += 1;
    }
    ormqr(a.view(), &tau, b.rb().split_rows(m).0, true, true);
    let r = a.view().block((0, 0), rank, n);
    if rank == n {
        solve_left(r, UPPER, b.rb().split_rows(n).0);
    } else {
        // `R = L^H Z^H` for the rows that count gives the shortest solution.
        let mut adjoint = Owned::zeros(n, rank);
        let mut to = adjoint.as_mut();
        for i in 0..rank {
            for j in i..n {
                to.set(j, i, r.at(i, j).conj());
            }
        }
        let mut tau = vec![T::ZERO; rank];
        geqrf(adjoint.as_mut(), &mut tau);
        let (mut y, mut rest) = b.rb().split_rows(rank);
        solve_left(adjoint.view().block((0, 0), rank, rank).h(), LOWER, y.rb());
        rest.rb().split_rows(n - rank).0.fill(T::ZERO);
        ormqr(adjoint.view(), &tau, b.rb().split_rows(n).0, true, false);
    }
    for j in 0..b.columns() {
        let column = &mut b.column_mut(j)[..n];
        let permuted = column.to_vec();
        for (x, to) in permuted.into_iter().zip(&columns) {
            column[*to] = x;
        }
    }
    rank
}
