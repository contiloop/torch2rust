// SPDX-License-Identifier: BSD-3-Clause
//
// The order of the steps, the tests for convergence and the choice of the shifts follow LAPACK 3.12
// (dsteqr, dlaev2, dlatrd), which has this notice:
//
//   Copyright (c) 1992-2023 The University of Tennessee and The University of Tennessee Research
//   Foundation. All rights reserved.
//   Copyright (c) 2000-2023 The University of California Berkeley. All rights reserved.
//   Copyright (c) 2006-2023 The University of Colorado Denver. All rights reserved.
//
// Its conditions are in the file NOTICE.

//! Eigenvalues and eigenvectors of symmetric and Hermitian matrices: a tridiagonal matrix with reflectors
//! (Golub and Van Loan, section 8.3), then implicit QL or QR steps on it.

use super::field::{Field, Real};
use super::matrix::{Mat, Owned, View};
use super::qr::{orgqr, reflector};
use super::rotations::{Sweeps, rotation};
use super::vector::{axpy, dot, gemv, gemv_adjoint, scale};

/// The number of columns after which the rest of the matrix is changed.
const BLOCK: usize = 32;

/// The number of steps for each eigenvalue before the iteration gives up.
const MAX_STEPS: usize = 30;

/// A power of two that brings the largest element of a matrix near 1, if its size could make squares overflow
/// or vanish.
pub(super) fn safe_scale<R: Real>(largest: R) -> Option<R> {
    let half = R::EPSILON / R::from_f64(2.0);
    let small = R::SAFE_MIN.sqrt() / (half * half);
    let large = R::ONE / (R::from_f64(3.0) * R::SAFE_MIN.sqrt());
    let is_safe =
        largest == R::ZERO || !largest.is_finite() || (largest >= small && largest <= large);
    if is_safe {
        return None;
    }
    let exponent = largest.to_f64().log2().round();
    // The factor itself and its reciprocal must be numbers of the type.
    let limit = -R::SAFE_MIN.to_f64().log2() - 1.0;
    Some(R::from_f64((-exponent).clamp(-limit, limit).exp2()))
}

/// The largest absolute value of an element, or NaN if there is one.
pub(super) fn largest_element<T: Field>(a: View<'_, T>) -> T::Real {
    let mut largest = T::Real::ZERO;
    for j in 0..a.columns() {
        for i in 0..a.rows() {
            let size = Field::modulus(a.at(i, j));
            if size.is_nan() {
                return size;
            }
            largest = largest.max(size);
        }
    }
    largest
}

/// The eigenvalues of the matrix in one triangle of `a`, in ascending order. If `vectors`, `a` holds the
/// eigenvectors afterwards. Returns 0 or how many numbers beside the diagonal have not converged.
pub fn eigh<T: Field>(
    mut a: Mat<'_, T>,
    values: &mut [T::Real],
    upper: bool,
    vectors: bool,
) -> i32 {
    let n = a.rows();
    // The algorithm uses both triangles.
    for j in 0..n {
        a.set(j, j, T::from_real(a.at(j, j).re()));
        for i in j + 1..n {
            if upper {
                a.set(i, j, a.at(j, i).conj());
            } else {
                a.set(j, i, a.at(i, j).conj());
            }
        }
    }
    let factor = safe_scale(largest_element(a.view()));
    if let Some(factor) = factor {
        for j in 0..n {
            a.column_mut(j).iter_mut().for_each(|x| *x = x.times(factor));
        }
    }
    let mut off = vec![T::Real::ZERO; n.saturating_sub(1)];
    let mut tau = vec![T::ZERO; n.saturating_sub(1)];
    tridiagonalize(a.rb(), values, &mut off, &mut tau);
    let mut z = vectors.then(|| {
        let mut z = Owned::identity(n);
        if n > 1 {
            expand_reflectors(a.view(), &tau, z.as_mut());
        }
        z
    });
    let info = iterate(values, &mut off, z.as_mut().map(Owned::as_mut));
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|i, j| values[*i].partial_cmp(&values[*j]).unwrap_or(std::cmp::Ordering::Equal));
    let unsorted = values.to_vec();
    let undo = factor.map_or(T::Real::ONE, |factor| T::Real::ONE / factor);
    for (value, from) in values.iter_mut().zip(&order) {
        *value = unsorted[*from] * undo;
    }
    if let Some(mut z) = z {
        let z = z.as_mut();
        for (j, from) in order.iter().enumerate() {
            a.column_mut(j).copy_from_slice(z.column(*from));
        }
    }
    info
}

/// The product of reflectors whose vectors begin one row below the diagonal of `a`. The first row and
/// column of `z` stay those of the identity.
pub(super) fn expand_reflectors<T: Field>(a: View<'_, T>, tau: &[T], z: Mat<'_, T>) {
    let n = z.rows();
    let mut q = z.block((1, 1), n - 1, n - 1);
    q.copy_from(a.block((1, 0), n - 1, n - 1));
    orgqr(q, tau);
}

/// `A = Q T Q^H`: the diagonal of `T`, the numbers beside it, and the reflectors of `Q`.
fn tridiagonalize<T: Field>(
    mut a: Mat<'_, T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tau: &mut [T],
) {
    let n = a.rows();
    let mut start = 0;
    while start + 1 < n {
        let count = BLOCK.min(n - 1 - start);
        // `A - V W^H - W V^H` is the current matrix, for the rows from `start` on.
        let rows = n - start;
        let (mut v, mut w) = (Owned::zeros(rows, count), Owned::zeros(rows, count));
        let (mut v, mut w) = (v.as_mut(), w.as_mut());
        let mut own = a.rb().block((start, start), rows, rows);
        for k in 0..count {
            let (v_row, w_row) = (conj_row(&v, k, k), conj_row(&w, k, k));
            let (mut left, right) = own.rb().split_columns(k + 1);
            let column = &mut left.column_mut(k)[k..];
            let below = (k, 0);
            gemv(v.view().block(below, rows - k, k), &negated(&w_row), column);
            gemv(w.view().block(below, rows - k, k), &negated(&v_row), column);
            d[start + k] = column[0].re();
            let (beta, factor) = {
                let (alpha, rest) = column[1..].split_first_mut().expect("not the last column");
                let result = reflector(*alpha, rest);
                *alpha = T::ONE;
                result
            };
            (e[start + k], tau[start + k]) = (beta, factor);
            // `w = tau (A v - V W^H v - W V^H v)`, made orthogonal enough to `v`.
            let x = &column[1..];
            let len = rows - k - 1;
            let mut y = vec![T::ZERO; len];
            gemv(right.view().block((k + 1, 0), len, len), x, &mut y);
            let (vb, wb) = (v.view().block((k + 1, 0), len, k), w.view().block((k + 1, 0), len, k));
            let (mut from_w, mut from_v) = (vec![T::ZERO; k], vec![T::ZERO; k]);
            gemv_adjoint(wb, x, &mut from_w);
            gemv_adjoint(vb, x, &mut from_v);
            gemv(vb, &negated(&from_w), &mut y);
            gemv(wb, &negated(&from_v), &mut y);
            scale(&mut y, factor);
            let half = T::from_real(T::Real::from_f64(-0.5)) * factor * dot(&y, x);
            axpy(half, x, &mut y);
            v.column_mut(k)[k + 1..].copy_from_slice(x);
            w.column_mut(k)[k + 1..].copy_from_slice(&y);
        }
        let rest = rows - count;
        let [_, _, _, mut trailing] = own.split(count, count);
        let (vb, wb) =
            (v.view().block((count, 0), rest, count), w.view().block((count, 0), rest, count));
        T::multiply(-T::Real::ONE, vb, wb.h(), trailing.rb());
        T::multiply(-T::Real::ONE, wb, vb.h(), trailing);
        start += count;
    }
    if n > 0 {
        d[n - 1] = a.at(n - 1, n - 1).re();
    }
}

fn negated<T: Field>(x: &[T]) -> Vec<T> {
    x.iter().map(|x| -*x).collect()
}

/// The conjugates of the first numbers of a row.
pub(super) fn conj_row<T: Field>(a: &Mat<'_, T>, row: usize, count: usize) -> Vec<T> {
    (0..count).map(|j| a.at(row, j).conj()).collect()
}

/// Eigenvalues of `[a, b; b, c]`, the larger one in absolute value first, and the rotation to it.
fn two_by_two<R: Real>(a: R, b: R, c: R) -> (R, R, R, R) {
    let (one, two, half) = (R::ONE, R::from_f64(2.0), R::from_f64(0.5));
    let (sum, difference, double) = (a + c, a - c, b + b);
    let (large, small) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let root = difference.abs().hypot(double.abs());
    let (first, second, sign) = if sum == R::ZERO {
        (half * root, -(half * root), one)
    } else {
        let sign = if sum < R::ZERO { -one } else { one };
        let first = half * (sum + sign * root);
        (first, (large / first) * small - (b / first) * b, sign)
    };
    let sign2 = if difference >= R::ZERO { one } else { -one };
    let shifted = difference + sign2 * root;
    let (mut c1, mut s1) = if shifted.abs() > double.abs() {
        let ratio = -double / shifted;
        let s = one / (one + ratio * ratio).sqrt();
        (ratio * s, s)
    } else if b == R::ZERO {
        (one, R::ZERO)
    } else {
        let ratio = -shifted / double;
        let c = one / (one + ratio * ratio).sqrt();
        (c, ratio * c)
    };
    if sign == sign2 {
        (c1, s1) = (-s1, c1);
    }
    let _ = two;
    (first, second, c1, s1)
}

/// Eigenvalues of a tridiagonal matrix, and `Z = Z S` for its eigenvectors `S`.
fn iterate<T: Field>(d: &mut [T::Real], e: &mut [T::Real], mut z: Option<Mat<'_, T>>) -> i32 {
    type R<T> = <T as Field>::Real;
    let n = d.len();
    let one = R::<T>::ONE;
    let zero = R::<T>::ZERO;
    let eps = R::<T>::EPSILON / R::<T>::from_f64(2.0);
    let eps_square = eps * eps;
    let mut sweeps = Sweeps::new();
    let mut rotations: Vec<(R<T>, R<T>)> = Vec::new();
    let mut steps = 0;
    let max_steps = MAX_STEPS * n;
    let mut next = 0;
    while next < n {
        if next > 0 {
            e[next - 1] = zero;
        }
        // A block ends where the number beside the diagonal is negligible.
        let mut end = next;
        while end + 1 < n {
            let size = e[end].abs();
            if size <= d[end].abs().sqrt() * d[end + 1].abs().sqrt() * eps {
                e[end] = zero;
                break;
            }
            end += 1;
        }
        let (mut l, mut last) = (next, end);
        next = end + 1;
        if l == last {
            continue;
        }
        // Start at the smaller end, so that graded matrices keep their small eigenvalues.
        if d[last].abs() < d[l].abs() {
            std::mem::swap(&mut l, &mut last);
        }
        let is_negligible = |d: &[R<T>], e: R<T>, i: usize| {
            e * e <= (eps_square * d[i].abs()) * d[i + 1].abs() + R::<T>::SAFE_MIN
        };
        if last > l {
            while l <= last {
                let m = (l..last).find(|i| is_negligible(d, e[*i], *i)).unwrap_or(last);
                if m < last {
                    e[m] = zero;
                }
                if m == l {
                    l += 1;
                    continue;
                }
                rotations.clear();
                if m == l + 1 {
                    let (first, second, c, s) = two_by_two(d[l], e[l], d[l + 1]);
                    (d[l], d[l + 1], e[l]) = (first, second, zero);
                    rotations.push((c, s));
                    sweeps.push(l, &rotations, true);
                    l += 2;
                    continue;
                }
                if steps == max_steps {
                    break;
                }
                steps += 1;
                let mut p = d[l];
                let mut g = (d[l + 1] - p) / (R::<T>::from_f64(2.0) * e[l]);
                let mut r = g.hypot(one);
                g = d[m] - p + e[l] / (g + r.copysign(g));
                let (mut c, mut s) = (one, one);
                p = zero;
                for i in (l..m).rev() {
                    let (f, b) = (s * e[i], c * e[i]);
                    (c, s, r) = rotation(g, f);
                    if i + 1 != m {
                        e[i + 1] = r;
                    }
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + R::<T>::from_f64(2.0) * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    rotations.push((c, -s));
                }
                rotations.reverse();
                sweeps.push(l, &rotations, true);
                d[l] = d[l] - p;
                e[l] = g;
                if let Some(z) = &mut z {
                    sweeps.apply_some(z.rb());
                } else {
                    sweeps = Sweeps::new();
                }
            }
        } else {
            let mut l = l as isize;
            let last = last as isize;
            while l >= last {
                let own = l as usize;
                let m = (last as usize + 1..=own)
                    .rev()
                    .find(|i| is_negligible(d, e[*i - 1], *i - 1))
                    .unwrap_or(last as usize);
                if m > last as usize {
                    e[m - 1] = zero;
                }
                if m == own {
                    l -= 1;
                    continue;
                }
                rotations.clear();
                if m + 1 == own {
                    let (first, second, c, s) = two_by_two(d[m], e[m], d[own]);
                    (d[m], d[own], e[m]) = (first, second, zero);
                    rotations.push((c, s));
                    sweeps.push(m, &rotations, false);
                    l -= 2;
                    continue;
                }
                if steps == max_steps {
                    break;
                }
                steps += 1;
                let mut p = d[own];
                let mut g = (d[own - 1] - p) / (R::<T>::from_f64(2.0) * e[own - 1]);
                let mut r = g.hypot(one);
                g = d[m] - p + e[own - 1] / (g + r.copysign(g));
                let (mut c, mut s) = (one, one);
                p = zero;
                for i in m..own {
                    let (f, b) = (s * e[i], c * e[i]);
                    (c, s, r) = rotation(g, f);
                    if i != m {
                        e[i - 1] = r;
                    }
                    g = d[i] - p;
                    r = (d[i + 1] - g) * s + R::<T>::from_f64(2.0) * c * b;
                    p = s * r;
                    d[i] = g + p;
                    g = c * r - b;
                    rotations.push((c, s));
                }
                sweeps.push(m, &rotations, false);
                d[own] = d[own] - p;
                e[own - 1] = g;
                if let Some(z) = &mut z {
                    sweeps.apply_some(z.rb());
                } else {
                    sweeps = Sweeps::new();
                }
            }
        }
        if steps >= max_steps {
            break;
        }
    }
    if let Some(z) = z {
        sweeps.apply(z);
    }
    if steps >= max_steps { e.iter().filter(|e| **e != zero).count() as i32 } else { 0 }
}
