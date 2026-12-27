// SPDX-License-Identifier: BSD-3-Clause

//! QR factorizations with reflectors `H = I - tau v v^H` (Golub and Van Loan, sections 5.1 and 5.2).
//! Blocks of them are applied as `I - V T V^H` (R. Schreiber and C. Van Loan, A storage-efficient WY
//! representation for products of Householder transformations, SIAM J. Sci. Stat. Comput. 10, 1989).

use super::field::{Field, Real};
use super::matrix::{Mat, Owned, View};
use super::vector::{gemv_adjoint, norm, rank_one, scale};

/// The number of reflectors that are applied together.
const BLOCK: usize = 32;

/// Finds `H` with `H^H [alpha, x] = [beta, 0]` and a real `beta`. The vector is `[1, x]` afterwards.
/// Returns `beta` and `tau`.
pub(super) fn reflector<T: Field>(alpha: T, x: &mut [T]) -> (T::Real, T) {
    let mut length = norm(x);
    let (mut re, mut im) = (alpha.re(), alpha.im());
    if length == T::Real::ZERO && im == T::Real::ZERO {
        return (re, T::ZERO);
    }
    let size = |re: T::Real, im: T::Real, length: T::Real| -re.hypot(im).hypot(length).copysign(re);
    let mut beta = size(re, im, length);
    // Tiny numbers are enlarged first, or their reciprocals would overflow.
    let small = T::Real::SAFE_MIN / T::Real::EPSILON;
    let mut steps = 0;
    while beta.abs() < small && steps < 20 {
        let factor = T::Real::ONE / small;
        for x in x.iter_mut() {
            *x = x.times(factor);
        }
        (re, im, beta) = (re * factor, im * factor, beta * factor);
        steps += 1;
    }
    if steps > 0 {
        length = norm(x);
        beta = size(re, im, length);
    }
    let tau = T::from_parts((beta - re) / beta, -im / beta);
    scale(x, T::ONE / (T::from_parts(re, im) - T::from_real(beta)));
    for _ in 0..steps {
        beta = beta * small;
    }
    (beta, tau)
}

/// `A = H^H A` or `H A` for one reflector whose vector is complete.
pub(super) fn apply_left<T: Field>(
    v: &[T],
    tau: T,
    adjoint: bool,
    a: Mat<'_, T>,
    work: &mut Vec<T>,
) {
    if tau == T::ZERO || a.columns() == 0 {
        return;
    }
    let factor = -if adjoint { tau.conj() } else { tau };
    work.clear();
    work.resize(a.columns() + v.len(), T::ZERO);
    let (sums, scaled) = work.split_at_mut(a.columns());
    gemv_adjoint(a.view(), v, sums);
    for (scaled, v) in scaled.iter_mut().zip(v) {
        *scaled = factor * *v;
    }
    rank_one(a, scaled, sums);
}

/// Some reflectors as `I - V T V^H`.
pub(super) struct Block<T> {
    v: Owned<T>,
    t: Owned<T>,
}

impl<T: Field> Block<T> {
    /// `a` has the vectors below its diagonal, without their ones.
    pub fn new(a: View<'_, T>, tau: &[T]) -> Block<T> {
        let (m, k) = (a.rows(), tau.len());
        let mut v = Owned::zeros(m, k);
        let mut columns = v.as_mut();
        for j in 0..k {
            let column = columns.column_mut(j);
            match a.column_slice(j) {
                Some(from) => column[j + 1..].copy_from_slice(&from[j + 1..]),
                None => (j + 1..m).for_each(|i| column[i] = a.at(i, j)),
            }
            column[j] = T::ONE;
        }
        // The products of the vectors, of which the upper triangle is needed.
        let mut products = Owned::zeros(k, k);
        T::multiply(T::Real::ONE, v.view().h(), v.view(), products.as_mut());
        let products = products.view();
        let mut t = Owned::zeros(k, k);
        let mut factor = t.as_mut();
        for (i, &t) in tau[..k].iter().enumerate() {
            for row in 0..i {
                let mut sum = T::ZERO;
                for j in row..i {
                    sum = sum + factor.at(row, j) * products.at(j, i);
                }
                factor.set(row, i, -(t * sum));
            }
            factor.set(i, i, t);
        }
        Block { v, t }
    }

    fn t(&self, adjoint: bool) -> View<'_, T> {
        if adjoint { self.t.view().h() } else { self.t.view() }
    }

    /// `C = Q C`, or `Q^H C`.
    pub fn apply_left(&self, adjoint: bool, c: Mat<'_, T>) {
        let (k, n) = (self.t.view().rows(), c.columns());
        let (mut w, mut tw) = (Owned::zeros(k, n), Owned::zeros(k, n));
        T::multiply(T::Real::ONE, self.v.view().h(), c.view(), w.as_mut());
        T::multiply(T::Real::ONE, self.t(adjoint), w.view(), tw.as_mut());
        T::multiply(-T::Real::ONE, self.v.view(), tw.view(), c);
    }

    /// `C = C Q`, or `C Q^H`.
    pub fn apply_right(&self, adjoint: bool, c: Mat<'_, T>) {
        let (k, m) = (self.t.view().rows(), c.rows());
        let (mut w, mut wt) = (Owned::zeros(m, k), Owned::zeros(m, k));
        T::multiply(T::Real::ONE, c.view(), self.v.view(), w.as_mut());
        T::multiply(T::Real::ONE, w.view(), self.t(adjoint), wt.as_mut());
        T::multiply(-T::Real::ONE, wt.view(), self.v.view().h(), c);
    }
}

/// `A = Q R` in place: `R` in the upper triangle, and below it the vectors of the reflectors whose
/// product is `Q`.
pub fn geqrf<T: Field>(mut a: Mat<'_, T>, tau: &mut [T]) {
    let (m, n) = (a.rows(), a.columns());
    let k = m.min(n);
    assert!(tau.len() == k);
    let mut work = Vec::new();
    for (index, tau) in tau.chunks_mut(BLOCK).enumerate() {
        let (start, count) = (index * BLOCK, tau.len());
        let [_, _, _, rest] = a.rb().split(start, start);
        let (mut panel, right) = rest.split_columns(count);
        for (i, t) in tau.iter_mut().enumerate() {
            let (_, own) = panel.rb().split_rows(i);
            let (_, own) = own.split_columns(i);
            let (mut first, others) = own.split_columns(1);
            let column = first.column_mut(0);
            let (beta, factor) = reflector(column[0], &mut column[1..]);
            *t = factor;
            column[0] = T::ONE;
            apply_left(column, factor, true, others, &mut work);
            column[0] = T::from_real(beta);
        }
        if right.columns() > 0 {
            Block::new(panel.view(), tau).apply_left(true, right);
        }
    }
}

/// The first columns of the product of the reflectors, in place of their vectors.
pub fn orgqr<T: Field>(mut a: Mat<'_, T>, tau: &[T]) {
    let (m, n) = (a.rows(), a.columns());
    let k = tau.len();
    assert!(k <= n && n <= m);
    for j in k..n {
        let column = a.column_mut(j);
        column.fill(T::ZERO);
        column[j] = T::ONE;
    }
    for (index, tau) in tau.chunks(BLOCK).enumerate().rev() {
        let (start, count) = (index * BLOCK, tau.len());
        let [_, mut above, _, rest] = a.rb().split(start, start);
        above.rb().split_columns(count).0.fill(T::ZERO);
        let (mut panel, right) = rest.split_columns(count);
        let block = Block::new(panel.view(), tau);
        if right.columns() > 0 {
            block.apply_left(false, right);
        }
        panel.fill(T::ZERO);
        for i in 0..count {
            panel.set(i, i, T::ONE);
        }
        block.apply_left(false, panel);
    }
}

/// `C = op(Q) C` or `C op(Q)` for the product `Q` of reflectors, whose vectors are below the diagonal of
/// `a`. `op` is the identity or the adjoint.
pub fn ormqr<T: Field>(a: View<'_, T>, tau: &[T], mut c: Mat<'_, T>, left: bool, adjoint: bool) {
    let length = if left { c.rows() } else { c.columns() };
    assert!(a.rows() == length && tau.len() <= length.min(a.columns()));
    let blocks = tau.len().div_ceil(BLOCK);
    for step in 0..blocks {
        // The reflector that is next to `C` comes first.
        let index = if left == adjoint { step } else { blocks - 1 - step };
        let start = index * BLOCK;
        let tau = &tau[start..tau.len().min(start + BLOCK)];
        let block = Block::new(a.block((start, start), length - start, tau.len()), tau);
        if left {
            block.apply_left(adjoint, c.rb().split_rows(start).1);
        } else {
            block.apply_right(adjoint, c.rb().split_columns(start).1);
        }
    }
}
