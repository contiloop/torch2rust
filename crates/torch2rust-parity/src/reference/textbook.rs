// SPDX-License-Identifier: BSD-3-Clause

//! Factorizations as a textbook writes them, for small matrices of complex numbers in `float64`: one loop
//! for each index, no blocks, and Jacobi's rotations where the kernels have reflectors and QR steps.

use torch2rust_c10::Complex;

pub type C = Complex<f64>;

pub const ZERO: C = Complex::new(0.0, 0.0);
pub const ONE: C = Complex::new(1.0, 0.0);

pub fn real(x: f64) -> C {
    Complex::new(x, 0.0)
}

fn abs(x: C) -> f64 {
    x.re.hypot(x.im)
}

fn abs1(x: C) -> f64 {
    x.re.abs() + x.im.abs()
}

/// A matrix as a list of rows.
#[derive(Clone, Debug)]
pub struct Matrix {
    pub rows: usize,
    pub columns: usize,
    pub data: Vec<C>,
}

impl std::ops::Index<(usize, usize)> for Matrix {
    type Output = C;
    fn index(&self, (i, j): (usize, usize)) -> &C {
        &self.data[i * self.columns + j]
    }
}

impl std::ops::IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut C {
        &mut self.data[i * self.columns + j]
    }
}

impl Matrix {
    pub fn new(rows: usize, columns: usize, f: impl Fn(usize, usize) -> C) -> Matrix {
        let places = (0..rows).flat_map(|i| (0..columns).map(move |j| (i, j)));
        Matrix { rows, columns, data: places.map(|(i, j)| f(i, j)).collect() }
    }

    pub fn identity(n: usize) -> Matrix {
        Matrix::new(n, n, |i, j| if i == j { ONE } else { ZERO })
    }

    pub fn t(&self) -> Matrix {
        Matrix::new(self.columns, self.rows, |i, j| self[(j, i)])
    }

    pub fn conj(&self) -> Matrix {
        Matrix::new(self.rows, self.columns, |i, j| self[(i, j)].conj())
    }

    pub fn h(&self) -> Matrix {
        self.t().conj()
    }

    pub fn times(&self, other: &Matrix) -> Matrix {
        Matrix::new(self.rows, other.columns, |i, j| {
            (0..self.columns).fold(ZERO, |sum, k| sum + self[(i, k)] * other[(k, j)])
        })
    }

    pub fn swap_rows(&mut self, a: usize, b: usize) {
        for j in 0..self.columns {
            self.data.swap(a * self.columns + j, b * self.columns + j);
        }
    }

    fn swap_columns(&mut self, a: usize, b: usize) {
        for i in 0..self.rows {
            self.data.swap(i * self.columns + a, i * self.columns + b);
        }
    }

    fn column_norm(&self, j: usize) -> f64 {
        (0..self.rows)
            .map(|i| self[(i, j)].re.powi(2) + self[(i, j)].im.powi(2))
            .sum::<f64>()
            .sqrt()
    }
}

/// `A = L L^H` for the lower triangle of the result.
pub fn cholesky(a: &Matrix) -> (Matrix, i32) {
    let n = a.rows;
    let mut l = a.clone();
    for j in 0..n {
        let own = a[(j, j)].re - (0..j).map(|k| abs(l[(j, k)]).powi(2)).sum::<f64>();
        if own.is_nan() || own <= 0.0 {
            return (l, j as i32 + 1);
        }
        l[(j, j)] = real(own.sqrt());
        for i in j + 1..n {
            let sum = (0..j).fold(a[(i, j)], |sum, k| sum - l[(i, k)] * l[(j, k)].conj());
            l[(i, j)] = sum / l[(j, j)];
        }
    }
    (l, 0)
}

/// `A X = B` by substitution.
pub fn solve_triangular(a: &Matrix, b: &Matrix, upper: bool, unit: bool) -> Matrix {
    let n = a.rows;
    let mut x = b.clone();
    for j in 0..b.columns {
        for step in 0..n {
            let i = if upper { n - 1 - step } else { step };
            let known = if upper { i + 1..n } else { 0..i };
            let sum = known.fold(b[(i, j)], |sum, k| sum - a[(i, k)] * x[(k, j)]);
            x[(i, j)] = if unit { sum } else { sum / a[(i, i)] };
        }
    }
    x
}

pub fn lu(a: &Matrix) -> (Matrix, Vec<i32>, i32) {
    let mut lu = a.clone();
    let (mut pivots, mut info) = (Vec::new(), 0);
    for k in 0..a.rows.min(a.columns) {
        let mut best = k;
        for i in k + 1..a.rows {
            if abs1(lu[(i, k)]) > abs1(lu[(best, k)]) {
                best = i;
            }
        }
        pivots.push(best as i32 + 1);
        lu.swap_rows(k, best);
        if lu[(k, k)] == ZERO {
            info = if info == 0 { k as i32 + 1 } else { info };
            continue;
        }
        for i in k + 1..a.rows {
            lu[(i, k)] = lu[(i, k)] / lu[(k, k)];
            for j in k + 1..a.columns {
                lu[(i, j)] = lu[(i, j)] - lu[(i, k)] * lu[(k, j)];
            }
        }
    }
    (lu, pivots, info)
}

/// Applies `I - tau v v^H` or its adjoint from the left, where `v` is column `k` of the reflectors.
fn reflect(a: &Matrix, k: usize, tau: C, c: &mut Matrix) {
    let v = |i: usize| if i == k { ONE } else { a[(i, k)] };
    for j in 0..c.columns {
        let sum = (k..c.rows).fold(ZERO, |sum, i| sum + v(i).conj() * c[(i, j)]);
        for i in k..c.rows {
            c[(i, j)] = c[(i, j)] - tau * v(i) * sum;
        }
    }
}

pub fn geqrf(a: &Matrix) -> (Matrix, Vec<C>) {
    let mut qr = a.clone();
    let mut taus = Vec::new();
    for k in 0..a.rows.min(a.columns) {
        let alpha = qr[(k, k)];
        let rest: f64 = (k + 1..a.rows).map(|i| abs(qr[(i, k)]).powi(2)).sum();
        if rest == 0.0 && alpha.im == 0.0 {
            taus.push(ZERO);
            continue;
        }
        let beta = -(abs(alpha).powi(2) + rest).sqrt().copysign(alpha.re);
        let tau = Complex::new((beta - alpha.re) / beta, -alpha.im / beta);
        for i in k + 1..a.rows {
            qr[(i, k)] = qr[(i, k)] / (alpha - real(beta));
        }
        let vectors = qr.clone();
        let mut right = Matrix::new(a.rows, a.columns - k - 1, |i, j| qr[(i, k + 1 + j)]);
        reflect(&vectors, k, tau.conj(), &mut right);
        for i in 0..a.rows {
            for j in k + 1..a.columns {
                qr[(i, j)] = right[(i, j - k - 1)];
            }
        }
        qr[(k, k)] = real(beta);
        taus.push(tau);
    }
    (qr, taus)
}

/// `Q C` or `Q^H C`.
pub fn apply_q(reflectors: &Matrix, tau: &[C], c: &Matrix, adjoint: bool) -> Matrix {
    let mut result = c.clone();
    let mut order: Vec<usize> = (0..tau.len()).collect();
    if !adjoint {
        order.reverse();
    }
    for k in order {
        let tau = if adjoint { tau[k].conj() } else { tau[k] };
        reflect(reflectors, k, tau, &mut result);
    }
    result
}

/// `A = L D L^H` or `L D L^T` with the pivots of Bunch and Kaufman, on the whole matrix.
pub fn ldl(a: &Matrix, hermitian: bool) -> (Matrix, Vec<i32>, i32) {
    let n = a.rows;
    let mirror = |x: C| if hermitian { x.conj() } else { x };
    let diagonal = |x: C| if hermitian { real(x.re) } else { x };
    let mut s = Matrix::new(n, n, |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Greater => a[(i, j)],
        std::cmp::Ordering::Less => mirror(a[(j, i)]),
        std::cmp::Ordering::Equal => diagonal(a[(i, i)]),
    });
    let alpha = (1.0 + 17.0_f64.sqrt()) / 8.0;
    let (mut l, mut pivots, mut info) = (Matrix::new(n, n, |_, _| ZERO), vec![0; n], 0);
    let mut k = 0;
    while k < n {
        let mut row = k;
        for i in k + 1..n {
            if row == k || abs1(s[(i, k)]) > abs1(s[(row, k)]) {
                row = i;
            }
        }
        let below = if row == k { 0.0 } else { abs1(s[(row, k)]) };
        let own = abs1(s[(k, k)]);
        if own.max(below) == 0.0 {
            info = if info == 0 { k as i32 + 1 } else { info };
            pivots[k] = k as i32 + 1;
            k += 1;
            continue;
        }
        let (mut pivot, mut step) = (k, 1);
        if own < alpha * below {
            let others = (k..n).filter(|j| *j != row).map(|j| abs1(s[(row, j)]));
            let row_max = others.fold(0.0, f64::max);
            if own < alpha * below * (below / row_max) {
                pivot = row;
                step = if abs1(s[(row, row)]) < alpha * row_max { 2 } else { 1 };
            }
        }
        let last = k + step - 1;
        s.swap_rows(last, pivot);
        s.swap_columns(last, pivot);
        let rest = k + step..n;
        if step == 1 {
            pivots[k] = pivot as i32 + 1;
            for i in rest.clone() {
                l[(i, k)] = s[(i, k)] / s[(k, k)];
            }
        } else {
            pivots[k] = -(pivot as i32 + 1);
            pivots[k + 1] = pivots[k];
            let (p, q, r) = (s[(k, k)], s[(k, k + 1)], s[(k + 1, k + 1)]);
            let determinant = p * r - q * s[(k + 1, k)];
            for i in rest.clone() {
                let (x, y) = (s[(i, k)], s[(i, k + 1)]);
                l[(i, k)] = (x * r - y * s[(k + 1, k)]) / determinant;
                l[(i, k + 1)] = (y * p - x * q) / determinant;
            }
            l[(k + 1, k)] = s[(k + 1, k)];
        }
        for (i, j) in rest.clone().flat_map(|i| rest.clone().map(move |j| (i, j))) {
            let change = (k..k + step).fold(ZERO, |sum, m| sum + l[(i, m)] * s[(m, j)]);
            s[(i, j)] = s[(i, j)] - change;
        }
        for i in k..k + step {
            l[(i, i)] = diagonal(s[(i, i)]);
        }
        k += step;
    }
    (l, pivots, info)
}

/// `A X = B` with the matrix that the factors stand for, solved by elimination.
pub fn ldl_solve(ld: &Matrix, pivots: &[i32], b: &Matrix, hermitian: bool) -> Matrix {
    let n = ld.rows;
    let mut product = Matrix::identity(n);
    let mut d = Matrix::new(n, n, |i, j| if i == j { ld[(i, i)] } else { ZERO });
    let mut k = 0;
    while k < n {
        let step = if pivots[k] > 0 { 1 } else { 2 };
        let last = k + step - 1;
        let mut exchange = Matrix::identity(n);
        exchange.swap_rows(last, pivots[k].unsigned_abs() as usize - 1);
        let factor = Matrix::new(n, n, |i, j| {
            if i == j {
                ONE
            } else if i > last && (k..=last).contains(&j) {
                ld[(i, j)]
            } else {
                ZERO
            }
        });
        if step == 2 {
            d[(k + 1, k)] = ld[(k + 1, k)];
            d[(k, k + 1)] = if hermitian { ld[(k + 1, k)].conj() } else { ld[(k + 1, k)] };
        }
        product = product.times(&exchange).times(&factor);
        k += step;
    }
    let other = if hermitian { product.h() } else { product.t() };
    solve(&product.times(&d).times(&other), b)
}

pub fn solve(a: &Matrix, b: &Matrix) -> Matrix {
    let (lu, pivots, _) = lu(a);
    let mut x = b.clone();
    for (i, pivot) in pivots.iter().enumerate() {
        x.swap_rows(i, *pivot as usize - 1);
    }
    solve_triangular(&lu, &solve_triangular(&lu, &x, false, true), true, false)
}

/// Eigenvalues in ascending order and eigenvectors, by rotations that make one pair of elements zero after
/// the other.
pub fn eigh(a: &Matrix) -> (Vec<f64>, Matrix) {
    let n = a.rows;
    let (mut a, mut v) = (a.clone(), Matrix::identity(n));
    for _ in 0..60 {
        for p in 0..n {
            for q in p + 1..n {
                let beside = a[(p, q)];
                if abs(beside) == 0.0 {
                    continue;
                }
                let phase = beside / real(abs(beside));
                let theta = (a[(q, q)].re - a[(p, p)].re) / (2.0 * abs(beside));
                let t = 1.0_f64.copysign(theta) / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = real(t * c) * phase;
                let mut j = Matrix::identity(n);
                (j[(p, p)], j[(q, q)]) = (real(c), real(c));
                (j[(p, q)], j[(q, p)]) = (s, -s.conj());
                a = j.h().times(&a).times(&j);
                v = v.times(&j);
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|i, j| a[(*i, *i)].re.total_cmp(&a[(*j, *j)].re));
    (order.iter().map(|i| a[(*i, *i)].re).collect(), Matrix::new(n, n, |i, j| v[(i, order[j])]))
}

/// `A = U S V^H` with square `U` and `V`.
pub fn svd(a: &Matrix) -> (Matrix, Vec<f64>, Matrix) {
    if a.rows < a.columns {
        let (u, s, v) = svd(&a.h());
        return (v, s, u);
    }
    let (m, n) = (a.rows, a.columns);
    // Rotate the columns until each pair is orthogonal.
    let (mut w, mut v) = (a.clone(), Matrix::identity(n));
    for _ in 0..60 {
        for p in 0..n {
            for q in p + 1..n {
                let (x, y) = (w.column_norm(p).powi(2), w.column_norm(q).powi(2));
                let beside = (0..m).fold(ZERO, |sum, i| sum + w[(i, p)].conj() * w[(i, q)]);
                if abs(beside) <= 1e-300 || abs(beside) <= 1e-17 * (x * y).sqrt() {
                    continue;
                }
                let phase = beside / real(abs(beside));
                let theta = (y - x) / (2.0 * abs(beside));
                let t = 1.0_f64.copysign(theta) / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                for a in [&mut w, &mut v] {
                    for i in 0..a.rows {
                        let (x, y) = (a[(i, p)], a[(i, q)]);
                        a[(i, p)] = real(c) * x - real(t * c) * phase.conj() * y;
                        a[(i, q)] = real(t * c) * phase * x + real(c) * y;
                    }
                }
            }
        }
    }
    let lengths: Vec<f64> = (0..n).map(|j| w.column_norm(j)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|i, j| lengths[*j].total_cmp(&lengths[*i]));
    let largest = order.first().map_or(0.0, |i| lengths[*i]);
    // Unit vectors complete the basis where a singular value is zero or there are more rows.
    let mut u: Vec<Vec<C>> = Vec::new();
    let columns = order.iter().map(|j| {
        let is_zero = lengths[*j] <= largest * 1e-15;
        (!is_zero).then(|| (0..m).map(|i| w[(i, *j)] / real(lengths[*j])).collect::<Vec<C>>())
    });
    let columns: Vec<_> = columns.chain(std::iter::repeat_n(None, m - n)).collect();
    for column in columns {
        let candidates = (0..m).map(|k| (0..m).map(|i| real(f64::from(i == k))).collect());
        u.push(column.unwrap_or_else(|| {
            candidates
                .map(|mut x: Vec<C>| {
                    for _ in 0..2 {
                        for other in &u {
                            let dot =
                                other.iter().zip(&x).fold(ZERO, |sum, (a, b)| sum + a.conj() * *b);
                            for (x, a) in x.iter_mut().zip(other) {
                                *x = *x - dot * *a;
                            }
                        }
                    }
                    let length = x.iter().map(|x| abs(*x).powi(2)).sum::<f64>().sqrt();
                    (length, x.into_iter().map(|x| x / real(length)).collect::<Vec<C>>())
                })
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .expect("there is a row")
                .1
        }));
    }
    (
        Matrix::new(m, m, |i, j| u[j][i]),
        order.iter().map(|i| lengths[*i]).collect(),
        Matrix::new(n, n, |i, j| v[(i, order[j])]),
    )
}

/// Eigenvalues and eigenvectors of length 1, by QR factorizations of the shifted matrix.
pub fn eig(a: &Matrix) -> (Vec<C>, Matrix) {
    let n = a.rows;
    let (mut t, mut z) = (a.clone(), Matrix::identity(n));
    let size: f64 = a.data.iter().map(|x| abs(*x)).sum();
    let mut last = n;
    let mut steps = 0;
    while last > 1 && steps < 10_000 {
        steps += 1;
        let k = last - 1;
        let rest: f64 = (0..k).map(|j| abs(t[(k, j)])).sum();
        if rest <= 1e-17 * size {
            (0..k).for_each(|j| t[(k, j)] = ZERO);
            last -= 1;
            continue;
        }
        // Now and then another shift, for matrices that go round in a circle.
        let mut shift = t[(k, k)];
        if steps % 11 == 0 {
            shift = shift + Complex::new(rest, 0.3 * rest);
        }
        let block = Matrix::new(last, last, |i, j| t[(i, j)] - if i == j { shift } else { ZERO });
        let (qr, tau) = geqrf(&block);
        let mut q = Matrix::identity(n);
        let small = apply_q(&qr, &tau, &Matrix::identity(last), false);
        for i in 0..last {
            for j in 0..last {
                q[(i, j)] = small[(i, j)];
            }
        }
        t = q.h().times(&t).times(&q);
        z = z.times(&q);
    }
    let values: Vec<C> = (0..n).map(|i| t[(i, i)]).collect();
    let mut x = Matrix::identity(n);
    for (k, value) in values.iter().enumerate() {
        for i in (0..k).rev() {
            let sum = (i + 1..=k).fold(ZERO, |sum, j| sum - t[(i, j)] * x[(j, k)]);
            let mut pivot = t[(i, i)] - *value;
            if abs(pivot) < 1e-16 * size {
                pivot = real(1e-16 * size);
            }
            x[(i, k)] = sum / pivot;
        }
    }
    let v = z.times(&x);
    let lengths: Vec<f64> = (0..n).map(|j| v.column_norm(j)).collect();
    (values, Matrix::new(n, n, |i, j| v[(i, j)] / real(lengths[j])))
}
