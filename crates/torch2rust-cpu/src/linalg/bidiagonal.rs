// SPDX-License-Identifier: BSD-3-Clause
//
// The order of the steps, the tests for convergence and the choice of the shifts follow LAPACK 3.12
// (dbdsqr, dlasv2, dlas2, dlabrd), which has this notice:
//
//   Copyright (c) 1992-2023 The University of Tennessee and The University of Tennessee Research
//   Foundation. All rights reserved.
//   Copyright (c) 2000-2023 The University of California Berkeley. All rights reserved.
//   Copyright (c) 2006-2023 The University of Colorado Denver. All rights reserved.
//
// Its conditions are in the file NOTICE.

//! Singular values and vectors: a bidiagonal matrix with reflectors (Golub and Van Loan, section 5.4),
//! then implicit QR steps on it, without a shift where that keeps small singular values exact (J. Demmel
//! and W. Kahan, Accurate singular values of bidiagonal matrices, SIAM J. Sci. Stat. Comput. 11, 1990).

use super::field::{Field, Real};
use super::matrix::{Mat, Owned, View};
use super::qr::{geqrf, orgqr, ormqr, reflector};
use super::rotations::{Sweeps, rotation};
use super::tridiagonal::{conj_row, expand_reflectors, largest_element, safe_scale};
use super::vector::{gemv, gemv_adjoint, scale};

const BLOCK: usize = 32;

/// How often the iteration may pass over the matrix, for each singular value.
const MAX_STEPS: usize = 6;

/// `A = U S V^H` with the singular values in descending order. `u` can have as many columns as rows or as
/// singular values, and `vh` as many rows as columns or as singular values. Returns 0, or how many numbers
/// beside the diagonal have not converged, or -4 if the matrix has a NaN.
pub fn svd<T: Field>(
    a: View<'_, T>,
    u: Option<Mat<'_, T>>,
    s: &mut [T::Real],
    vh: Option<Mat<'_, T>>,
) -> i32 {
    let is_wide = a.rows() < a.columns();
    let tall = if is_wide { a.h() } else { a };
    let wants_vectors = u.is_some() || vh.is_some();
    // The factors of the adjoint are exchanged.
    let columns =
        if is_wide { vh.as_ref().map_or(0, Mat::rows) } else { u.as_ref().map_or(0, Mat::columns) };
    let (info, left, right) =
        svd_tall(tall, s, wants_vectors.then_some(columns.max(tall.columns())));
    if let (Some(left), Some(right)) = (left, right) {
        let (for_u, for_v) = if is_wide { (&right, &left) } else { (&left, &right) };
        if let Some(mut u) = u {
            let columns = u.columns();
            u.copy_from(for_u.view().block((0, 0), a.rows(), columns));
        }
        if let Some(mut vh) = vh {
            let rows = vh.rows();
            vh.copy_from(for_v.view().block((0, 0), a.columns(), rows).h());
        }
    }
    info
}

type Factors<T> = (i32, Option<Owned<T>>, Option<Owned<T>>);

/// `U` with so many columns, and `V`, of a matrix with at least as many rows as columns.
fn svd_tall<T: Field>(a: View<'_, T>, s: &mut [T::Real], columns: Option<usize>) -> Factors<T> {
    let (m, n) = (a.rows(), a.columns());
    let largest = largest_element(a);
    if largest.is_nan() {
        return (-4, None, None);
    }
    let mut work = Owned::copy_of(a);
    let factor = safe_scale(largest);
    if let Some(factor) = factor {
        let mut work = work.as_mut();
        for j in 0..n {
            work.column_mut(j).iter_mut().for_each(|x| *x = x.times(factor));
        }
    }
    // Only a square matrix is left after a QR factorization.
    let mut tau = vec![T::ZERO; n];
    let mut square;
    let is_square = m == n;
    if is_square {
        square = Owned::copy_of(work.view());
    } else {
        geqrf(work.as_mut(), &mut tau);
        square = Owned::zeros(n, n);
        let (from, mut to) = (work.view(), square.as_mut());
        for j in 0..n {
            for i in 0..=j {
                to.set(i, j, from.at(i, j));
            }
        }
    }
    let mut e = vec![T::Real::ZERO; n.saturating_sub(1)];
    let (tau_q, tau_p, p) = bidiagonalize(square.as_mut(), s, &mut e);
    let mut factors = columns.map(|_| {
        let mut left = square;
        orgqr(left.as_mut(), &tau_q);
        let mut right = Owned::identity(n);
        if n > 1 {
            expand_reflectors(p.view(), &tau_p, right.as_mut());
        }
        (left, right)
    });
    let info = {
        let factors = factors.as_mut().map(|(left, right)| (left.as_mut(), right.as_mut()));
        iterate(s, &mut e, factors)
    };
    if let Some(factor) = factor {
        let undo = T::Real::ONE / factor;
        s.iter_mut().for_each(|s| *s = *s * undo);
    }
    let (Some((left, right)), Some(columns)) = (factors, columns) else {
        return (info, None, None);
    };
    if is_square {
        return (info, Some(left), Some(right));
    }
    let mut u = Owned::zeros(m, columns);
    let mut full = u.as_mut();
    full.rb().block((0, 0), n, n).copy_from(left.view());
    for j in n..columns {
        full.set(j, j, T::ONE);
    }
    ormqr(work.view(), &tau, full, true, false);
    (info, Some(u), Some(right))
}

/// `A = Q B P^H` for a square matrix, with the diagonal of `B` and the numbers above it. Returns the
/// factors of the reflectors of `Q`, whose vectors are below the diagonal of `a`, and those of `P` with a
/// matrix that has their vectors one row below its diagonal.
fn bidiagonalize<T: Field>(
    mut a: Mat<'_, T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
) -> (Vec<T>, Vec<T>, Owned<T>) {
    let n = a.rows();
    let mut tau_q = vec![T::ZERO; n];
    let mut tau_p = vec![T::ZERO; n.saturating_sub(1)];
    let mut p = Owned::zeros(n, n);
    let mut start = 0;
    while start < n {
        let rows = n - start;
        let count = BLOCK.min(rows);
        // `A - V Y^H - X U^H` is the current matrix, from `start` on.
        let new = || Owned::<T>::zeros(rows, count);
        let (mut v, mut y, mut x, mut u) = (new(), new(), new(), new());
        let (mut v, mut y, mut x, mut u) = (v.as_mut(), y.as_mut(), x.as_mut(), u.as_mut());
        let mut own = a.rb().block((start, start), rows, rows);
        let minus = |list: Vec<T>| -> Vec<T> { list.into_iter().map(|x| -x).collect() };
        for k in 0..count {
            let len = rows - k;
            let (mut left, right) = own.rb().split_columns(k + 1);
            let column = &mut left.column_mut(k)[k..];
            gemv(v.view().block((k, 0), len, k), &minus(conj_row(&y, k, k)), column);
            gemv(x.view().block((k, 0), len, k), &minus(conj_row(&u, k, k)), column);
            let (beta, factor) = {
                let (alpha, rest) = column.split_first_mut().expect("it has its diagonal");
                let result = reflector(*alpha, rest);
                *alpha = T::ONE;
                result
            };
            (d[start + k], tau_q[start + k]) = (beta, factor);
            let reflected = &column[..];
            v.column_mut(k)[k..].copy_from_slice(reflected);
            if len == 1 {
                break;
            }
            // `y = tau A^H v` for the current matrix.
            let rest = len - 1;
            let mut sum = vec![T::ZERO; rest];
            gemv_adjoint(right.view().block((k, 0), len, rest), reflected, &mut sum);
            let (mut from_v, mut from_x) = (vec![T::ZERO; k], vec![T::ZERO; k]);
            gemv_adjoint(v.view().block((k, 0), len, k), reflected, &mut from_v);
            gemv_adjoint(x.view().block((k, 0), len, k), reflected, &mut from_x);
            gemv(y.view().block((k + 1, 0), rest, k), &minus(from_v), &mut sum);
            gemv(u.view().block((k + 1, 0), rest, k), &minus(from_x), &mut sum);
            scale(&mut sum, factor);
            y.column_mut(k)[k + 1..].copy_from_slice(&sum);
            // The adjoint of the row beside the diagonal.
            let mut row: Vec<T> = (0..rest).map(|j| right.at(k, j).conj()).collect();
            gemv(y.view().block((k + 1, 0), rest, k + 1), &minus(conj_row(&v, k, k + 1)), &mut row);
            gemv(u.view().block((k + 1, 0), rest, k), &minus(conj_row(&x, k, k)), &mut row);
            let (beta, factor) = {
                let (alpha, rest) = row.split_first_mut().expect("it is not empty");
                let result = reflector(*alpha, rest);
                *alpha = T::ONE;
                result
            };
            (e[start + k], tau_p[start + k]) = (beta, factor);
            u.column_mut(k)[k + 1..].copy_from_slice(&row);
            p.as_mut().column_mut(start + k)[start + k + 1..].copy_from_slice(&row);
            // `x = tau A u`
            let mut sum = vec![T::ZERO; rest];
            gemv(right.view().block((k + 1, 0), rest, rest), &row, &mut sum);
            let (mut from_y, mut from_u) = (vec![T::ZERO; k + 1], vec![T::ZERO; k]);
            gemv_adjoint(y.view().block((k + 1, 0), rest, k + 1), &row, &mut from_y);
            gemv_adjoint(u.view().block((k + 1, 0), rest, k), &row, &mut from_u);
            gemv(v.view().block((k + 1, 0), rest, k + 1), &minus(from_y), &mut sum);
            gemv(x.view().block((k + 1, 0), rest, k), &minus(from_u), &mut sum);
            scale(&mut sum, factor);
            x.column_mut(k)[k + 1..].copy_from_slice(&sum);
        }
        let rest = rows - count;
        let [_, _, _, mut trailing] = own.split(count, count);
        let [v, y, x, u] = [&v, &y, &x, &u].map(|m| m.view().block((count, 0), rest, count));
        T::multiply(-T::Real::ONE, v, y.h(), trailing.rb());
        T::multiply(-T::Real::ONE, x, u.h(), trailing);
        start += count;
    }
    (tau_q, tau_p, p)
}

/// The smaller and the larger singular value of `[f, g; 0, h]`.
fn two_by_two_values<R: Real>(f: R, g: R, h: R) -> (R, R) {
    let (one, two) = (R::ONE, R::from_f64(2.0));
    let (f, g, h) = (f.abs(), g.abs(), h.abs());
    let (small, large) = (f.min(h), f.max(h));
    if small == R::ZERO {
        let max = if large == R::ZERO { g } else { large.hypot(g) };
        return (R::ZERO, max);
    }
    let sum = one + small / large;
    let difference = (large - small) / large;
    if g < large {
        let square = (g / large) * (g / large);
        let c = two / ((sum * sum + square).sqrt() + (difference * difference + square).sqrt());
        return (small * c, large / c);
    }
    let ratio = large / g;
    if ratio == R::ZERO {
        return ((small * large) / g, g);
    }
    let (p, q) = (sum * ratio, difference * ratio);
    let c = one / ((one + p * p).sqrt() + (one + q * q).sqrt());
    let min = (small * c) * ratio;
    (min + min, g / (c + c))
}

/// The singular value decomposition of `[f, g; 0, h]`.
struct TwoByTwo<R> {
    min: R,
    max: R,
    left: (R, R),
    right: (R, R),
}

impl<R: Real> TwoByTwo<R> {
    fn new(f: R, g: R, h: R) -> TwoByTwo<R> {
        let (zero, one, two) = (R::ZERO, R::ONE, R::from_f64(2.0));
        let is_swapped = h.abs() > f.abs();
        let (ft, ht) = if is_swapped { (h, f) } else { (f, h) };
        let (fa, ha, ga) = (ft.abs(), ht.abs(), g.abs());
        // Which element is the largest one.
        let mut place = if is_swapped { 3 } else { 1 };
        let (min, max, clt, slt, crt, srt);
        if ga == zero {
            (min, max, clt, slt, crt, srt) = (ha, fa, one, zero, one, zero);
        } else {
            if ga > fa {
                place = 2;
            }
            if ga > fa && fa / ga < R::EPSILON / two {
                max = ga;
                min = if ha > one { fa / (ga / ha) } else { (fa / ga) * ha };
                (clt, slt, crt, srt) = (one, ht / g, ft / g, one);
            } else {
                let d = fa - ha;
                let l = if d == fa { one } else { d / fa };
                let m = g / ft;
                let t = two - l;
                let (mm, tt) = (m * m, t * t);
                let s = (tt + mm).sqrt();
                let r = if l == zero { m.abs() } else { (l * l + mm).sqrt() };
                let a = (s + r) / two;
                (min, max) = (ha / a, fa * a);
                let t = if mm == zero {
                    if l == zero {
                        two.copysign(ft) * one.copysign(g)
                    } else {
                        g / d.copysign(ft) + m / t
                    }
                } else {
                    (m / (s + t) + m / (r + l)) * (one + a)
                };
                let l = (t * t + R::from_f64(4.0)).sqrt();
                (crt, srt) = (two / l, t / l);
                clt = (crt + srt * m) / a;
                slt = (ht / ft) * srt / a;
            }
        }
        let (left, right) =
            if is_swapped { ((srt, crt), (slt, clt)) } else { ((clt, slt), (crt, srt)) };
        let sign = |x: R| one.copysign(x);
        let direction = match place {
            1 => sign(right.0) * sign(left.0) * sign(f),
            2 => sign(right.1) * sign(left.0) * sign(g),
            _ => sign(right.1) * sign(left.1) * sign(h),
        };
        TwoByTwo {
            max: max.copysign(direction),
            min: min.copysign(direction * sign(f) * sign(h)),
            left,
            right,
        }
    }
}

/// Singular values of an upper bidiagonal matrix `B = Q S P^T`, with `U = U Q` and `V = V P`.
fn iterate<T: Field>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    mut factors: Option<(Mat<'_, T>, Mat<'_, T>)>,
) -> i32 {
    type R<T> = <T as Field>::Real;
    let n = d.len();
    if n == 0 {
        return 0;
    }
    let (zero, one) = (R::<T>::ZERO, R::<T>::ONE);
    let number = R::<T>::from_f64;
    let eps = R::<T>::EPSILON / number(2.0);
    let tolerance = number(eps.to_f64().powf(-0.125).clamp(10.0, 100.0)) * eps;
    // Below this, a number beside the diagonal is negligible in any case.
    let threshold = {
        let mut smallest = d[0].abs();
        let mut mu = smallest;
        for i in 1..n {
            if smallest == zero {
                break;
            }
            mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
            smallest = smallest.min(mu);
        }
        let floor = number((MAX_STEPS * n * n) as f64) * R::<T>::SAFE_MIN;
        (tolerance * (smallest / number(n as f64).sqrt())).max(floor)
    };
    let (mut for_u, mut for_v) = (Sweeps::new(), Sweeps::new());
    let (mut left, mut right) = (Vec::new(), Vec::new());
    let max_steps = MAX_STEPS * n * n;
    let mut steps = 0;
    let mut previous: Option<(usize, usize)> = None;
    let mut is_downward = true;
    let mut m = n - 1;
    let mut converged = true;
    'blocks: while m > 0 {
        if steps > max_steps {
            converged = false;
            break;
        }
        // The last block without a negligible number beside the diagonal.
        let mut first = 0;
        let mut largest = d[m].abs();
        for i in (0..m).rev() {
            let (own, beside) = (d[i].abs(), e[i].abs());
            if beside <= threshold {
                e[i] = zero;
                if i + 1 == m {
                    m -= 1;
                    continue 'blocks;
                }
                first = i + 1;
                break;
            }
            largest = largest.max(own).max(beside);
        }
        if first + 1 == m {
            let two = TwoByTwo::new(d[m - 1], e[m - 1], d[m]);
            (d[m - 1], e[m - 1], d[m]) = (two.max, zero, two.min);
            for_u.push(m - 1, &[two.left], false);
            for_v.push(m - 1, &[two.right], false);
            if m < 2 {
                break;
            }
            m -= 2;
            continue;
        }
        // A new block is swept from its larger end.
        if previous.is_none_or(|(old_first, old_last)| first > old_last || m < old_first) {
            is_downward = d[first].abs() >= d[m].abs();
        }
        // Tests that keep the relative accuracy, and an estimate of the smallest singular value.
        let mut smallest;
        if is_downward {
            if e[m - 1].abs() <= tolerance * d[m].abs() {
                e[m - 1] = zero;
                continue;
            }
            let mut mu = d[first].abs();
            smallest = mu;
            for i in first..m {
                if e[i].abs() <= tolerance * mu {
                    e[i] = zero;
                    continue 'blocks;
                }
                mu = d[i + 1].abs() * (mu / (mu + e[i].abs()));
                smallest = smallest.min(mu);
            }
        } else {
            if e[first].abs() <= tolerance * d[first].abs() {
                e[first] = zero;
                continue;
            }
            let mut mu = d[m].abs();
            smallest = mu;
            for i in (first..m).rev() {
                if e[i].abs() <= tolerance * mu {
                    e[i] = zero;
                    continue 'blocks;
                }
                mu = d[i].abs() * (mu / (mu + e[i].abs()));
                smallest = smallest.min(mu);
            }
        }
        previous = Some((first, m));

        let spread = number(n as f64) * tolerance * (smallest / largest);
        let mut shift = zero;
        if spread > eps.max(number(0.01) * tolerance) {
            let end;
            if is_downward {
                end = d[first].abs();
                shift = two_by_two_values(d[m - 1], e[m - 1], d[m]).0;
            } else {
                end = d[m].abs();
                shift = two_by_two_values(d[first], e[first], d[first + 1]).0;
            }
            if end > zero && (shift / end) * (shift / end) < eps {
                shift = zero;
            }
        }
        steps += m - first;
        left.clear();
        right.clear();
        if shift == zero {
            let (mut c, mut s);
            c = one;
            let (mut old_c, mut old_s) = (one, zero);
            let mut r;
            if is_downward {
                for i in first..m {
                    (c, s, r) = rotation(d[i] * c, e[i]);
                    if i > first {
                        e[i - 1] = old_s * r;
                    }
                    (old_c, old_s, d[i]) = rotation(old_c * r, d[i + 1] * s);
                    right.push((c, s));
                    left.push((old_c, old_s));
                }
                let h = d[m] * c;
                (d[m], e[m - 1]) = (h * old_c, h * old_s);
            } else {
                for i in (first + 1..=m).rev() {
                    (c, s, r) = rotation(d[i] * c, e[i - 1]);
                    if i < m {
                        e[i] = old_s * r;
                    }
                    (old_c, old_s, d[i]) = rotation(old_c * r, d[i - 1] * s);
                    left.push((c, -s));
                    right.push((old_c, -old_s));
                }
                let h = d[first] * c;
                (d[first], e[first]) = (h * old_c, h * old_s);
            }
        } else if is_downward {
            let mut f = (d[first].abs() - shift) * (one.copysign(d[first]) + shift / d[first]);
            let mut g = e[first];
            for i in first..m {
                let (c, s, r) = rotation(f, g);
                if i > first {
                    e[i - 1] = r;
                }
                f = c * d[i] + s * e[i];
                e[i] = c * e[i] - s * d[i];
                g = s * d[i + 1];
                d[i + 1] = c * d[i + 1];
                right.push((c, s));
                let (c, s, r) = rotation(f, g);
                d[i] = r;
                f = c * e[i] + s * d[i + 1];
                d[i + 1] = c * d[i + 1] - s * e[i];
                if i + 1 < m {
                    g = s * e[i + 1];
                    e[i + 1] = c * e[i + 1];
                }
                left.push((c, s));
            }
            e[m - 1] = f;
        } else {
            let mut f = (d[m].abs() - shift) * (one.copysign(d[m]) + shift / d[m]);
            let mut g = e[m - 1];
            for i in (first + 1..=m).rev() {
                let (c, s, r) = rotation(f, g);
                if i < m {
                    e[i] = r;
                }
                f = c * d[i] + s * e[i - 1];
                e[i - 1] = c * e[i - 1] - s * d[i];
                g = s * d[i - 1];
                d[i - 1] = c * d[i - 1];
                left.push((c, -s));
                let (c, s, r) = rotation(f, g);
                d[i] = r;
                f = c * e[i - 1] + s * d[i - 1];
                d[i - 1] = c * d[i - 1] - s * e[i - 1];
                if i > first + 1 {
                    g = s * e[i - 2];
                    e[i - 2] = c * e[i - 2];
                }
                right.push((c, -s));
            }
            e[first] = f;
        }
        if is_downward {
            if e[m - 1].abs() <= threshold {
                e[m - 1] = zero;
            }
        } else {
            left.reverse();
            right.reverse();
            if e[first].abs() <= threshold {
                e[first] = zero;
            }
        }
        if let Some((u, v)) = &mut factors {
            for_u.push(first, &left, !is_downward);
            for_v.push(first, &right, !is_downward);
            for_u.apply_some(u.rb());
            for_v.apply_some(v.rb());
        }
    }

    // Positive and in descending order.
    let negative: Vec<bool> = d.iter().map(|d| *d < zero).collect();
    d.iter_mut().for_each(|d| *d = d.abs());
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|i, j| d[*j].partial_cmp(&d[*i]).unwrap_or(std::cmp::Ordering::Equal));
    if let Some((mut u, mut v)) = factors {
        for_u.apply(u.rb());
        for_v.apply(v.rb());
        for (j, is_negative) in negative.iter().enumerate() {
            if *is_negative {
                v.column_mut(j).iter_mut().for_each(|x| *x = -*x);
            }
        }
        reorder(u, &order);
        reorder(v, &order);
    }
    let unsorted = d.to_vec();
    for (d, from) in d.iter_mut().zip(&order) {
        *d = unsorted[*from];
    }
    if converged { 0 } else { e.iter().filter(|e| **e != zero).count().max(1) as i32 }
}

fn reorder<T: Field>(mut a: Mat<'_, T>, order: &[usize]) {
    let copy = Owned::copy_of(a.view());
    for (j, from) in order.iter().enumerate() {
        if j != *from {
            let from = copy.view().column_slice(*from).expect("it is stored by columns");
            a.column_mut(j).copy_from_slice(from);
        }
    }
}
