// SPDX-License-Identifier: BSD-3-Clause

//! Eigenvalues and eigenvectors of matrices without symmetry: balancing, the Hessenberg form with
//! reflectors (Golub and Van Loan, section 7.4), implicit QR steps to the Schur form (section 7.5), and
//! substitution for the eigenvectors (section 7.6).
//!
//! The order of the steps for real matrices follows `balanc`, `hqr2` and `cdiv` of EISPACK, which is in
//! the public domain. They come from J. H. Wilkinson and C. Reinsch, Handbook for Automatic Computation,
//! volume 2, 1971.

use super::field::{Field, Real};
use super::matrix::{Mat, Owned, View};
use super::qr::{apply_left, reflector};
use super::tridiagonal::{expand_reflectors, largest_element, safe_scale};
use super::vector::{axpy, gemv, norm, rank_one};
use crate::native::cpu::vec::{Isa, Kernel, with_isa};
use torch2rust_c10::Complex;

/// The number of steps for each eigenvalue before the iteration gives up, on average.
const MAX_STEPS: usize = 30;

/// Numbers with a complex counterpart, which eigenvalues need.
pub trait EigenField: Field {
    /// The eigenvalues of `a`, which is used up, and eigenvectors of length 1 whose largest component is
    /// real. Returns 0 or the index, from 1, of the last eigenvalue that was not found.
    fn eig(
        a: Mat<'_, Self>,
        values: &mut [Complex<Self::Real>],
        vectors: Option<Mat<'_, Complex<Self::Real>>>,
    ) -> i32;

    /// Eigenvalues of a Hessenberg matrix `h`, and its Schur form with `z = z Q` if there is a `z`.
    /// Returns 0 or the index, from 1, of the last eigenvalue that was not found.
    #[doc(hidden)]
    fn schur(
        h: Mat<'_, Self>,
        z: Option<Mat<'_, Self>>,
        range: (usize, usize),
        values: &mut [Complex<Self::Real>],
    ) -> i32
    where
        Complex<Self::Real>: Field<Real = Self::Real>;

    /// The eigenvectors of the Schur form `t`, multiplied by `z`.
    #[doc(hidden)]
    fn vectors(
        t: Mat<'_, Self>,
        z: View<'_, Self>,
        values: &[Complex<Self::Real>],
        out: Mat<'_, Complex<Self::Real>>,
    ) where
        Complex<Self::Real>: Field<Real = Self::Real>;
}

fn eig<T: EigenField>(
    mut a: Mat<'_, T>,
    values: &mut [Complex<T::Real>],
    vectors: Option<Mat<'_, Complex<T::Real>>>,
) -> i32
where
    Complex<T::Real>: Field<Real = T::Real>,
{
    let n = a.rows();
    if n == 0 {
        return 0;
    }
    let factor = safe_scale(largest_element(a.view()));
    if let Some(factor) = factor {
        for j in 0..n {
            a.column_mut(j).iter_mut().for_each(|x| *x = x.times(factor));
        }
    }
    let (range, scales) = balance(&mut a);
    let mut tau = vec![T::ZERO; n.saturating_sub(1)];
    reduce(a.rb(), range, &mut tau);
    let mut z = vectors.is_some().then(|| {
        let mut z = Owned::identity(n);
        if n > 1 {
            expand_reflectors(a.view(), &tau, z.as_mut());
        }
        z
    });
    for j in 0..n {
        a.column_mut(j)[(j + 2).min(n)..].fill(T::ZERO);
    }
    let info = T::schur(a.rb(), z.as_mut().map(Owned::as_mut), range, values);
    if let (Some(mut out), Some(z), 0) = (vectors, &z, info) {
        T::vectors(a, z.view(), values, out.rb());
        undo_balance(&mut out, range, &scales);
        for (j, value) in values[..n].iter().enumerate() {
            normalize(out.column_mut(j), T::IS_COMPLEX || value.im != T::Real::ZERO);
        }
    }
    if let Some(factor) = factor {
        let undo = T::Real::ONE / factor;
        values.iter_mut().for_each(|value| *value = value.times(undo));
    }
    info
}

/// Gives a vector the length 1, and turns it until its largest component is real.
fn normalize<C: Field>(x: &mut [C], turns: bool) {
    let length = norm(x);
    if length > C::Real::ZERO {
        for x in x.iter_mut() {
            *x = C::from_parts(x.re() / length, x.im() / length);
        }
    }
    if !turns {
        return;
    }
    let mut best = (0, C::Real::ZERO);
    for (i, x) in x.iter().enumerate() {
        let size = x.re() * x.re() + x.im() * x.im();
        if size > best.1 {
            best = (i, size);
        }
    }
    let largest = x[best.0];
    let size = Field::modulus(largest);
    if size > C::Real::ZERO {
        let turn = largest.conj().times(C::Real::ONE / size);
        for x in x.iter_mut() {
            *x = *x * turn;
        }
        x[best.0] = C::from_real(x[best.0].re());
    }
}

/// Exchanges rows and columns until eigenvalues that can be read off are at the ends, and scales the rest
/// so that its rows and columns have norms of similar size. Returns the first and the last index of the
/// rest, and for each index the factor or the row with which it was exchanged.
fn balance<T: Field>(a: &mut Mat<'_, T>) -> ((usize, usize), Vec<T::Real>) {
    let n = a.rows();
    let mut scales = vec![T::Real::ONE; n];
    if n == 0 {
        return ((0, 0), scales);
    }
    let (mut low, mut high) = (0, n - 1);
    let mut exchange = |a: &mut Mat<'_, T>, from: usize, to: usize| {
        scales[to] = T::Real::from_f64(from as f64);
        a.swap_columns(from, to);
        a.swap_rows(from, to);
    };
    // Rows whose other elements are zero go to the end.
    'rows: loop {
        for j in (0..=high).rev() {
            if (0..=high).all(|i| i == j || a.at(j, i) == T::ZERO) {
                exchange(a, j, high);
                if high == 0 {
                    // The last row is the rest, with nothing to scale.
                    scales[0] = T::Real::ONE;
                    return ((0, 0), scales);
                }
                high -= 1;
                continue 'rows;
            }
        }
        break;
    }
    // Columns whose other elements are zero go to the beginning.
    while let Some(j) =
        (low..=high).find(|&j| (low..=high).all(|i| i == j || a.at(i, j) == T::ZERO))
    {
        exchange(a, j, low);
        low += 1;
    }
    scales[low..=high].fill(T::Real::ONE);
    let number = T::Real::from_f64;
    let (radix, square) = (number(2.0), number(4.0));
    let smallest = T::Real::SAFE_MIN / T::Real::EPSILON;
    let largest = T::Real::ONE / smallest;
    let mut has_changed = true;
    while has_changed {
        has_changed = false;
        for i in low..=high {
            let mut column = norm(&a.column(i)[low..=high]);
            let row_values: Vec<T> = (low..=high).map(|j| a.at(i, j)).collect();
            let mut row = norm(&row_values);
            if column == T::Real::ZERO || row == T::Real::ZERO {
                continue;
            }
            if !(column + row).is_finite() {
                return ((low, high), scales);
            }
            let sum = column + row;
            let mut factor = T::Real::ONE;
            while column < row / radix && factor < largest && column < largest && row > smallest {
                factor = factor * radix;
                column = column * square / radix;
                row = row / radix;
            }
            while column >= row * radix && factor > smallest && column > smallest && row < largest {
                factor = factor / radix;
                column = column / radix;
                row = row * radix;
            }
            if column + row >= number(0.95) * sum {
                continue;
            }
            has_changed = true;
            scales[i] = scales[i] * factor;
            let inverse = T::Real::ONE / factor;
            for j in low..n {
                let value = a.at(i, j).times(inverse);
                a.set(i, j, value);
            }
            for x in &mut a.column_mut(i)[..=high] {
                *x = x.times(factor);
            }
        }
    }
    ((low, high), scales)
}

/// Turns eigenvectors of the balanced matrix into those of the given one.
fn undo_balance<C: Field>(v: &mut Mat<'_, C>, (low, high): (usize, usize), scales: &[C::Real]) {
    let n = v.rows();
    for j in 0..v.columns() {
        let column = v.column_mut(j);
        for i in low..=high.min(n.wrapping_sub(1)) {
            column[i] = column[i].times(scales[i]);
        }
        for i in (0..low).rev() {
            column.swap(i, scales[i].to_f64() as usize);
        }
        for (i, scale) in scales[..n].iter().enumerate().skip(high + 1) {
            column.swap(i, scale.to_f64() as usize);
        }
    }
}

/// `A = Q H Q^H` with zeros more than one row below the diagonal of `H`. The vectors of the reflectors are
/// in their place.
fn reduce<T: Field>(mut a: Mat<'_, T>, (low, high): (usize, usize), tau: &mut [T]) {
    let n = a.rows();
    let mut work = Vec::new();
    for (k, t) in tau.iter_mut().enumerate().take(high).skip(low) {
        let (mut left, mut right) = a.rb().split_columns(k + 1);
        let column = &mut left.column_mut(k)[k + 1..=high];
        let (beta, factor) = reflector(column[0], &mut column[1..]);
        *t = factor;
        column[0] = T::ONE;
        if factor != T::ZERO {
            // `A H` for all rows, then `H^H A` for the columns that are left.
            let mut sums = vec![T::ZERO; high + 1];
            let mut own = right.rb().block((0, 0), high + 1, high - k);
            gemv(own.view(), column, &mut sums);
            sums.iter_mut().for_each(|x| *x = -(*x * factor));
            rank_one(own.rb(), &sums, column);
            let below = right.rb().block((k + 1, 0), high - k, n - k - 1);
            apply_left(column, factor, true, below, &mut work);
        }
        column[0] = T::from_real(beta);
    }
}

/// `[x, y, z] = [x, y, z] (I - [p, q, r]^T [1, q', r'])` for three columns.
struct ThreeColumns<'a, R> {
    columns: [&'a mut [R]; 3],
    factors: [R; 3],
    vector: [R; 2],
}

impl<R: Real> Kernel for ThreeColumns<'_, R> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let [x, y, z] = self.columns;
        let ([p, q, r], [v, w]) = (self.factors, self.vector);
        for ((x, y), z) in x.iter_mut().zip(y).zip(z) {
            let sum = p * *x + q * *y + r * *z;
            *x = *x - sum;
            *y = *y - sum * v;
            *z = *z - sum * w;
        }
    }
}

/// Three neighbouring columns from `k` on, up to a row. The last one can be missing.
fn change_columns<R: Real>(
    a: &mut Mat<'_, R>,
    k: usize,
    rows: usize,
    factors: [R; 3],
    vector: [R; 2],
    has_third: bool,
) {
    let (first, rest) = a.rb().split_columns(k + 1);
    let (mut first, mut rest) = (first.split_columns(k).1, rest);
    let x = &mut first.column_mut(0)[..rows];
    if has_third {
        let (y, z) = rest.two_columns(0, 1);
        let columns = [x, &mut y[..rows], &mut z[..rows]];
        with_isa(ThreeColumns { columns, factors, vector });
    } else {
        let y = &mut rest.column_mut(0)[..rows];
        let columns = [x, y, &mut vec![R::ZERO; rows][..]];
        with_isa(ThreeColumns { columns, factors, vector });
    }
}

macro_rules! real_eigenvalues {
    ($T:ident) => {
        impl EigenField for $T {
            fn eig(
                a: Mat<'_, $T>,
                values: &mut [Complex<$T>],
                vectors: Option<Mat<'_, Complex<$T>>>,
            ) -> i32 {
                eig(a, values, vectors)
            }

            fn schur(
                h: Mat<'_, $T>,
                z: Option<Mat<'_, $T>>,
                range: (usize, usize),
                values: &mut [Complex<$T>],
            ) -> i32 {
                real_schur(h, z, range, values)
            }

            fn vectors(
                t: Mat<'_, $T>,
                z: View<'_, $T>,
                values: &[Complex<$T>],
                out: Mat<'_, Complex<$T>>,
            ) {
                real_vectors(t, z, values, out);
            }
        }

        impl EigenField for Complex<$T> {
            fn eig(a: Mat<'_, Self>, values: &mut [Self], vectors: Option<Mat<'_, Self>>) -> i32 {
                eig(a, values, vectors)
            }

            fn schur(
                h: Mat<'_, Self>,
                z: Option<Mat<'_, Self>>,
                range: (usize, usize),
                values: &mut [Self],
            ) -> i32 {
                complex_schur(h, z, range, values)
            }

            fn vectors(t: Mat<'_, Self>, z: View<'_, Self>, values: &[Self], out: Mat<'_, Self>) {
                complex_vectors(t, z, values, out);
            }
        }
    };
}

real_eigenvalues!(f32);
real_eigenvalues!(f64);

/// Two steps at once with conjugate shifts, so that a real matrix stays real. Blocks of two rows stay on
/// the diagonal for pairs of complex eigenvalues.
fn real_schur<R: Real>(
    mut h: Mat<'_, R>,
    mut z: Option<Mat<'_, R>>,
    (low, high): (usize, usize),
    values: &mut [Complex<R>],
) -> i32 {
    let nn = h.rows();
    let wants_schur = z.is_some();
    let zero = R::ZERO;
    let number = R::from_f64;
    let eps = R::EPSILON;
    let mut size = zero;
    for (i, value) in values[..nn].iter_mut().enumerate() {
        if i < low || i > high {
            *value = Complex { re: h.at(i, i), im: zero };
        }
        for j in i.saturating_sub(1)..nn {
            size = size + Real::abs(h.at(i, j));
        }
    }
    // As in DLAHQR, keep a floor on the relative split test. In a rank-deficient
    // block both diagonals can be so small that eps * s underflows.
    let small = R::SAFE_MIN * (number((high + 1 - low) as f64) / eps);
    let mut n = high as isize;
    // The sum of the shifts that were subtracted from the diagonal.
    let mut shifted = zero;
    let mut iteration = 0;
    let mut budget = MAX_STEPS * (high + 1 - low).max(10);
    while n >= low as isize {
        let last = n as usize;
        // A single small number below the diagonal.
        let mut l = last;
        while l > low {
            let mut s = Real::abs(h.at(l - 1, l - 1)) + Real::abs(h.at(l, l));
            if s == zero {
                s = size;
            }
            if Real::abs(h.at(l, l - 1)) <= (eps * s).max(small) {
                h.set(l, l - 1, zero);
                break;
            }
            l -= 1;
        }
        if l == last {
            h.set(last, last, h.at(last, last) + shifted);
            values[last] = Complex { re: h.at(last, last), im: zero };
            n -= 1;
            iteration = 0;
            continue;
        }
        let first_row = if wants_schur { 0 } else { l };
        let end_column = if wants_schur { nn } else { last + 1 };
        if l + 1 == last {
            finish_pair(&mut h, z.as_mut(), last, shifted, values, end_column);
            n -= 2;
            iteration = 0;
            continue;
        }
        if budget == 0 {
            return last as i32 + 1;
        }
        budget -= 1;
        let mut x = h.at(last, last);
        let mut y = h.at(last - 1, last - 1);
        let mut factors = (h.at(last, last - 1), h.at(last - 1, last));
        // Unusual shifts, where the usual ones go round in a circle.
        if iteration == 10 {
            shifted = shifted + x;
            for i in low..=last {
                h.set(i, i, h.at(i, i) - x);
            }
            let s = Real::abs(h.at(last, last - 1)) + Real::abs(h.at(last - 1, last - 2));
            x = number(0.75) * s;
            y = x;
            factors = (number(-0.4375) * s, s);
        }
        if iteration == 30 {
            let w = factors.0 * factors.1;
            let mut s = (y - x) / number(2.0);
            s = s * s + w;
            if s > zero {
                s = s.sqrt();
                if y < x {
                    s = -s;
                }
                s = x - w / ((y - x) / number(2.0) + s);
                for i in low..=last {
                    h.set(i, i, h.at(i, i) - s);
                }
                shifted = shifted + s;
                x = number(0.964);
                y = x;
                factors = (x, R::ONE);
            }
        }
        iteration = if iteration == 40 { 0 } else { iteration + 1 };

        // Two small numbers in a row.
        let mut m = last - 2;
        let (mut p, mut q, mut r);
        loop {
            let own = h.at(m, m);
            r = x - own;
            let s = y - own;
            // A rank-deficient matrix can leave a tiny trailing block even after
            // scaling the input. When both products underflow, divide first to
            // preserve the direction of the double-shift reflector. The split
            // test above bounds the divisor away from zero.
            let below = h.at(m + 1, m);
            let (u, v) = factors;
            let w = u * v;
            let rs = r * s;
            let quotient = if Real::abs(rs).max(Real::abs(w)) < R::SAFE_MIN {
                let ratio = |a: R, b: R| {
                    if Real::abs(a) < Real::abs(b) { (a / below) * b } else { (b / below) * a }
                };
                ratio(r, s) - ratio(u, v)
            } else {
                (rs - w) / below
            };
            p = quotient + h.at(m, m + 1);
            q = h.at(m + 1, m + 1) - own - r - s;
            r = h.at(m + 2, m + 1);
            let sum = Real::abs(p) + Real::abs(q) + Real::abs(r);
            (p, q, r) = (p / sum, q / sum, r / sum);
            if m == l {
                break;
            }
            let left = Real::abs(h.at(m, m - 1)) * (Real::abs(q) + Real::abs(r));
            let around =
                Real::abs(h.at(m - 1, m - 1)) + Real::abs(own) + Real::abs(h.at(m + 1, m + 1));
            if left < eps * (Real::abs(p) * around) {
                break;
            }
            m -= 1;
        }
        for i in m + 2..=last {
            h.set(i, i - 2, zero);
            if i > m + 2 {
                h.set(i, i - 3, zero);
            }
        }
        for k in m..last {
            let has_third = k + 1 != last;
            if k != m {
                p = h.at(k, k - 1);
                q = h.at(k + 1, k - 1);
                r = if has_third { h.at(k + 2, k - 1) } else { zero };
                x = Real::abs(p) + Real::abs(q) + Real::abs(r);
                if x == zero {
                    continue;
                }
                (p, q, r) = (p / x, q / x, r / x);
            }
            let s = (p * p + q * q + r * r).sqrt().copysign(p);
            if s == zero {
                continue;
            }
            if k != m {
                h.set(k, k - 1, -s * x);
            } else if l != m {
                h.set(k, k - 1, -h.at(k, k - 1));
            }
            p = p + s;
            x = p / s;
            y = q / s;
            let third = r / s;
            q = q / p;
            r = r / p;
            for j in k..end_column {
                let column = h.column_mut(j);
                let mut sum = column[k] + q * column[k + 1];
                if has_third {
                    sum = sum + r * column[k + 2];
                    column[k + 2] = column[k + 2] - sum * third;
                }
                column[k] = column[k] - sum * x;
                column[k + 1] = column[k + 1] - sum * y;
            }
            let rows = last.min(k + 3) + 1;
            let factors = [x, y, third];
            let start = first_row;
            {
                let mut part = h.rb().split_rows(start).1;
                change_columns(&mut part, k, rows - start, factors, [q, r], has_third);
            }
            if let Some(z) = &mut z {
                change_columns(z, k, nn, factors, [q, r], has_third);
            }
        }
    }
    0
}

/// Brings the block of the rows `n - 1` and `n` to triangular form if its eigenvalues are real.
fn finish_pair<R: Real>(
    h: &mut Mat<'_, R>,
    z: Option<&mut Mat<'_, R>>,
    n: usize,
    shifted: R,
    values: &mut [Complex<R>],
    end_column: usize,
) {
    let zero = R::ZERO;
    let two = R::from_f64(2.0);
    let w = h.at(n, n - 1) * h.at(n - 1, n);
    let mut p = (h.at(n - 1, n - 1) - h.at(n, n)) / two;
    let mut q = p * p + w;
    let mut root = Real::abs(q).sqrt();
    h.set(n, n, h.at(n, n) + shifted);
    h.set(n - 1, n - 1, h.at(n - 1, n - 1) + shifted);
    let mut x = h.at(n, n);
    if q < zero {
        values[n - 1] = Complex { re: x + p, im: root };
        values[n] = Complex { re: x + p, im: -root };
        return;
    }
    root = if p >= zero { p + root } else { p - root };
    let first = x + root;
    let second = if root == zero { first } else { x - w / root };
    values[n - 1] = Complex { re: first, im: zero };
    values[n] = Complex { re: second, im: zero };
    x = h.at(n, n - 1);
    let sum = Real::abs(x) + Real::abs(root);
    (p, q) = (x / sum, root / sum);
    let length = p.hypot(q);
    (p, q) = (p / length, q / length);
    for j in n - 1..end_column {
        let column = h.column_mut(j);
        let (a, b) = (column[n - 1], column[n]);
        column[n - 1] = q * a + p * b;
        column[n] = q * b - p * a;
    }
    let turn = |a: &mut Mat<'_, R>, rows: usize| {
        let (x, y) = a.two_columns(n - 1, n);
        for (x, y) in x[..rows].iter_mut().zip(&mut y[..rows]) {
            let (a, b) = (*x, *y);
            *x = q * a + p * b;
            *y = q * b - p * a;
        }
    };
    turn(h, n + 1);
    h.set(n, n - 1, zero);
    if let Some(z) = z {
        let rows = z.rows();
        turn(z, rows);
    }
}

/// `(a + i b) / (c + i d)`
fn divide<R: Real>(a: R, b: R, c: R, d: R) -> (R, R)
where
    Complex<R>: Field<Real = R>,
{
    let result = Complex { re: a, im: b } / Complex { re: c, im: d };
    (result.re, result.im)
}

fn real_vectors<R: Real>(
    mut h: Mat<'_, R>,
    z: View<'_, R>,
    values: &[Complex<R>],
    mut out: Mat<'_, Complex<R>>,
) where
    Complex<R>: Field<Real = R>,
{
    let nn = h.rows();
    let (zero, one, two) = (R::ZERO, R::ONE, R::from_f64(2.0));
    let eps = R::EPSILON;
    let mut size = zero;
    for j in 0..nn {
        for i in 0..=(j + 1).min(nn - 1) {
            size = size + Real::abs(h.at(i, j));
        }
    }
    if size == zero {
        size = one;
    }
    // Numbers that would overflow at the next step are scaled down.
    let shrink = |h: &mut Mat<'_, R>, columns: &[usize], from: usize, to: usize, largest: R| {
        if (eps * largest) * largest > one {
            for j in columns {
                for x in &mut h.column_mut(*j)[from..=to] {
                    *x = *x / largest;
                }
            }
        }
    };
    let abs = |x: R| Real::abs(x);
    for n in (0..nn).rev() {
        let (p, q) = (values[n].re, values[n].im);
        if q == zero {
            let mut l = n;
            h.set(n, n, one);
            let (mut kept_z, mut kept_s) = (zero, zero);
            for i in (0..n).rev() {
                let w = h.at(i, i) - p;
                let mut r = zero;
                for j in l..=n {
                    r = r + h.at(i, j) * h.at(j, n);
                }
                if values[i].im < zero {
                    (kept_z, kept_s) = (w, r);
                    continue;
                }
                l = i;
                if values[i].im == zero {
                    let pivot = if w == zero { eps * size } else { w };
                    h.set(i, n, -r / pivot);
                } else {
                    // Two equations for a pair.
                    let (x, y) = (h.at(i, i + 1), h.at(i + 1, i));
                    let own = values[i];
                    let q = (own.re - p) * (own.re - p) + own.im * own.im;
                    let t = (x * kept_s - kept_z * r) / q;
                    h.set(i, n, t);
                    let next = if abs(x) > abs(kept_z) {
                        (-r - w * t) / x
                    } else {
                        (-kept_s - y * t) / kept_z
                    };
                    h.set(i + 1, n, next);
                }
                let t = abs(h.at(i, n));
                shrink(&mut h, &[n], i, n, t);
            }
        } else if q < zero {
            let mut l = n - 1;
            // The last component is imaginary, so that the matrix of the vectors is triangular.
            if abs(h.at(n, n - 1)) > abs(h.at(n - 1, n)) {
                h.set(n - 1, n - 1, q / h.at(n, n - 1));
                h.set(n - 1, n, -(h.at(n, n) - p) / h.at(n, n - 1));
            } else {
                let (re, im) = divide(zero, -h.at(n - 1, n), h.at(n - 1, n - 1) - p, q);
                h.set(n - 1, n - 1, re);
                h.set(n - 1, n, im);
            }
            h.set(n, n - 1, zero);
            h.set(n, n, one);
            let (mut kept_z, mut kept_r, mut kept_s) = (zero, zero, zero);
            for i in (0..n - 1).rev() {
                let (mut ra, mut sa) = (zero, zero);
                for j in l..=n {
                    ra = ra + h.at(i, j) * h.at(j, n - 1);
                    sa = sa + h.at(i, j) * h.at(j, n);
                }
                let w = h.at(i, i) - p;
                if values[i].im < zero {
                    (kept_z, kept_r, kept_s) = (w, ra, sa);
                    continue;
                }
                l = i;
                if values[i].im == zero {
                    let (re, im) = divide(-ra, -sa, w, q);
                    h.set(i, n - 1, re);
                    h.set(i, n, im);
                } else {
                    let (x, y) = (h.at(i, i + 1), h.at(i + 1, i));
                    let own = values[i];
                    let mut vr = (own.re - p) * (own.re - p) + own.im * own.im - q * q;
                    let vi = (own.re - p) * two * q;
                    if vr == zero && vi == zero {
                        vr = eps * size * (abs(w) + abs(q) + abs(x) + abs(y) + abs(kept_z));
                    }
                    let (re, im) = divide(
                        x * kept_r - kept_z * ra + q * sa,
                        x * kept_s - kept_z * sa - q * ra,
                        vr,
                        vi,
                    );
                    h.set(i, n - 1, re);
                    h.set(i, n, im);
                    if abs(x) > abs(kept_z) + abs(q) {
                        h.set(i + 1, n - 1, (-ra - w * re + q * im) / x);
                        h.set(i + 1, n, (-sa - w * im - q * re) / x);
                    } else {
                        let (re, im) = divide(-kept_r - y * re, -kept_s - y * im, kept_z, q);
                        h.set(i + 1, n - 1, re);
                        h.set(i + 1, n, im);
                    }
                }
                let t = abs(h.at(i, n - 1)).max(abs(h.at(i, n)));
                shrink(&mut h, &[n - 1, n], i, n, t);
            }
        }
    }
    for (j, value) in values[..nn].iter().enumerate() {
        // What is below belongs to no vector.
        let last = if value.im > zero { j + 1 } else { j };
        h.column_mut(j)[last + 1..].fill(zero);
    }
    let mut product = Owned::zeros(nn, nn);
    R::multiply(one, z, h.view(), product.as_mut());
    let product = product.view();
    for (j, value) in values[..nn].iter().enumerate() {
        let (re, im, sign) = if value.im == zero {
            (j, None, one)
        } else if value.im > zero {
            (j, Some(j + 1), one)
        } else {
            (j - 1, Some(j), -one)
        };
        for (i, to) in out.column_mut(j).iter_mut().enumerate() {
            let im = im.map_or(zero, |im| sign * product.at(i, im));
            *to = Complex { re: product.at(i, re), im };
        }
    }
}

/// `x' = c x + s y`, `y' = c y - conj(s) x`
fn turn<C: Field>(x: &mut [C], y: &mut [C], c: C::Real, s: C) {
    struct Turn<'a, C: Field>(&'a mut [C], &'a mut [C], C::Real, C);
    impl<C: Field> Kernel for Turn<'_, C> {
        type Output = ();

        #[inline(always)]
        fn run<I: Isa>(self) {
            let Turn(x, y, c, s) = self;
            for (x, y) in x.iter_mut().zip(y) {
                let (a, b) = (*x, *y);
                *x = a.times(c) + s * b;
                *y = b.times(c) - s.conj() * a;
            }
        }
    }
    with_isa(Turn(x, y, c, s));
}

/// Single steps with the shift of Wilkinson, chased down with rotations.
fn complex_schur<C: Field>(
    mut h: Mat<'_, C>,
    mut z: Option<Mat<'_, C>>,
    (low, high): (usize, usize),
    values: &mut [C],
) -> i32 {
    let n = h.rows();
    let wants_schur = z.is_some();
    let number = C::Real::from_f64;
    let eps = C::Real::EPSILON;
    let mut size = C::Real::ZERO;
    for j in 0..n {
        for i in 0..=(j + 1).min(n - 1) {
            size = size.max(h.at(i, j).abs1());
        }
    }
    let mut last = high;
    let mut iteration = 0;
    let mut budget = MAX_STEPS * (high + 1 - low).max(10);
    while last > low {
        let mut l = last;
        while l > low {
            let below = h.at(l, l - 1);
            let mut around = h.at(l - 1, l - 1).abs1() + h.at(l, l).abs1();
            if around == C::Real::ZERO {
                around = size;
            }
            if below.abs1() <= eps * around || below.abs1() <= C::Real::SAFE_MIN {
                h.set(l, l - 1, C::ZERO);
                break;
            }
            l -= 1;
        }
        if l == last {
            last -= 1;
            iteration = 0;
            continue;
        }
        if budget == 0 {
            (last + 1..n).chain(0..low).for_each(|i| values[i] = h.at(i, i));
            return last as i32 + 1;
        }
        budget -= 1;
        iteration += 1;
        let corner = h.at(last, last);
        let shift = if iteration % 10 == 0 {
            corner + C::from_real(number(0.75) * h.at(last, last - 1).abs1())
        } else {
            // The eigenvalue of the last block that is closer to its corner.
            let product = h.at(last - 1, last) * h.at(last, last - 1);
            let half = (h.at(last - 1, last - 1) - corner).times(number(0.5));
            let root = square_root(half * half + product);
            let same = half.re() * root.re() + half.im() * root.im();
            let sum = if same < C::Real::ZERO { half - root } else { half + root };
            if sum == C::ZERO { corner } else { corner - product / sum }
        };
        let end_column = if wants_schur { n } else { last + 1 };
        let first_row = if wants_schur { 0 } else { l };
        let mut x = h.at(l, l) - shift;
        let mut y = h.at(l + 1, l);
        for k in l..last {
            if k > l {
                (x, y) = (h.at(k, k - 1), h.at(k + 1, k - 1));
            }
            // `[c, s; -conj(s), c] [x, y] = [r, 0]`
            let (size_x, size_y) = (Field::modulus(x), Field::modulus(y));
            let length = size_x.hypot(size_y);
            if length == C::Real::ZERO {
                continue;
            }
            let c = size_x / length;
            let phase =
                if size_x == C::Real::ZERO { C::ONE } else { x.times(C::Real::ONE / size_x) };
            let s = phase * y.conj().times(C::Real::ONE / length);
            if k > l {
                h.set(k, k - 1, phase.times(length));
                h.set(k + 1, k - 1, C::ZERO);
            }
            for j in k..end_column {
                let column = h.column_mut(j);
                let (a, b) = (column[k], column[k + 1]);
                column[k] = a.times(c) + s * b;
                column[k + 1] = b.times(c) - s.conj() * a;
            }
            let rows = (k + 2).min(last) + 1;
            let (a, b) = h.two_columns(k, k + 1);
            turn(&mut a[first_row..rows], &mut b[first_row..rows], c, s.conj());
            if let Some(z) = &mut z {
                let (a, b) = z.two_columns(k, k + 1);
                turn(a, b, c, s.conj());
            }
        }
    }
    for (i, value) in values.iter_mut().enumerate() {
        *value = h.at(i, i);
    }
    0
}

fn square_root<C: Field>(x: C) -> C {
    let half = C::Real::from_f64(0.5);
    let size = Field::modulus(x);
    if size == C::Real::ZERO {
        return C::ZERO;
    }
    let first = (half * (size + x.re().abs())).sqrt();
    let second = half * x.im() / first;
    if x.re() >= C::Real::ZERO {
        C::from_parts(first, second)
    } else {
        C::from_parts(second.abs(), first.copysign(x.im()))
    }
}

fn complex_vectors<C: Field>(t: Mat<'_, C>, z: View<'_, C>, values: &[C], out: Mat<'_, C>) {
    let n = t.rows();
    let mut size = C::Real::ZERO;
    for j in 0..n {
        for x in &t.column(j)[..=j] {
            size = size.max(x.abs1());
        }
    }
    let small = (C::Real::EPSILON * size).max(C::Real::SAFE_MIN);
    let large = C::Real::ONE / (C::Real::SAFE_MIN / C::Real::EPSILON).sqrt();
    let mut vectors = Owned::zeros(n, n);
    let mut x = vectors.as_mut();
    for (k, value) in values.iter().enumerate() {
        let x = x.column_mut(k);
        x[k] = C::ONE;
        for (x, t) in x[..k].iter_mut().zip(t.column(k)) {
            *x = -*t;
        }
        for i in (0..k).rev() {
            let mut pivot = t.at(i, i) - *value;
            if pivot.abs1() < small {
                pivot = C::from_real(small);
            }
            x[i] = x[i] / pivot;
            let largest = x[i].abs1();
            if largest > large {
                x[..=k].iter_mut().for_each(|x| *x = x.times(C::Real::ONE / largest));
            }
            let factor = -x[i];
            axpy(factor, &t.column(i)[..i], &mut x[..i]);
        }
    }
    let mut out = out;
    out.fill(C::ZERO);
    C::multiply(C::Real::ONE, z, vectors.view(), out);
}
