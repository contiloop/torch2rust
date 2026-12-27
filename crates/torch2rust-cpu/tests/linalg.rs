// SPDX-License-Identifier: BSD-3-Clause

//! The factorizations of `linalg` by what defines them: the product of the factors, orthogonality, and the
//! order and signs that LAPACK promises. The suites compare the operators with PyTorch.

use torch2rust_c10::Complex;
use torch2rust_cpu::linalg::{
    self, Driver, EigenField, Field, Mat, Owned, Real, Triangle, View, solve_left, solve_right,
};

/// Numbers that repeat for a seed.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> f64 {
        // The generator `splitmix64`.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }

    fn matrix<T: Field>(&mut self, rows: usize, columns: usize) -> Owned<T> {
        let mut result = Owned::zeros(rows, columns);
        let mut m = result.as_mut();
        for j in 0..columns {
            for i in 0..rows {
                let (re, im) = (T::Real::from_f64(self.next()), T::Real::from_f64(self.next()));
                m.set(i, j, T::from_parts(re, im));
            }
        }
        result
    }
}

fn product<T: Field>(a: View<'_, T>, b: View<'_, T>) -> Owned<T> {
    let mut result = Owned::zeros(a.rows(), b.columns());
    T::multiply(T::Real::ONE, a, b, result.as_mut());
    result
}

/// The largest distance of two elements, in units of the precision, the size and the largest element.
fn error<T: Field>(a: View<'_, T>, b: View<'_, T>, size: f64) -> f64 {
    assert_eq!((a.rows(), a.columns()), (b.rows(), b.columns()));
    let mut worst = 0.0_f64;
    for j in 0..a.columns() {
        for i in 0..a.rows() {
            let distance = (a.at(i, j) - b.at(i, j)).modulus().to_f64();
            assert!(!distance.is_nan(), "NaN at {i}, {j}");
            worst = worst.max(distance);
        }
    }
    let n = a.rows().max(a.columns()).max(1) as f64;
    worst / (T::Real::EPSILON.to_f64() * n * size.max(1e-300))
}

fn largest<T: Field>(a: View<'_, T>) -> f64 {
    let mut result = 0.0_f64;
    for j in 0..a.columns() {
        for i in 0..a.rows() {
            result = result.max(a.at(i, j).modulus().to_f64());
        }
    }
    result
}

#[track_caller]
fn assert_close<T: Field>(a: View<'_, T>, b: View<'_, T>, what: &str) {
    let e = error(a, b, largest(b));
    assert!(e < 30.0, "{what}, {}x{}: {e:.1}", a.rows(), a.columns());
}

#[track_caller]
fn assert_orthogonal<T: Field>(q: View<'_, T>, what: &str) {
    let identity = Owned::identity(q.columns());
    let e = error(
        product(q.h(), q).view(),
        identity.view(),
        q.rows().max(1) as f64 / q.columns().max(1) as f64,
    );
    assert!(e < 30.0, "{what} is not orthogonal, {}x{}: {e:.1}", q.rows(), q.columns());
}

const SIZES: [usize; 14] = [0, 1, 2, 3, 5, 8, 24, 25, 32, 33, 65, 100, 129, 200];

fn shapes() -> impl Iterator<Item = (usize, usize)> {
    let other = [(3, 1), (1, 3), (40, 7), (7, 40), (100, 33), (33, 100), (130, 129), (2, 200)];
    SIZES.into_iter().map(|n| (n, n)).chain(other)
}

fn triangle<T: Field>(a: View<'_, T>, upper: bool, rows: usize, columns: usize) -> Owned<T> {
    let mut result = Owned::zeros(rows, columns);
    let mut m = result.as_mut();
    for j in 0..columns {
        for i in 0..rows {
            if if upper { i <= j } else { i >= j } {
                m.set(i, j, a.at(i, j));
            }
        }
    }
    result
}

fn hermitian<T: Field>(numbers: &mut Numbers, n: usize) -> Owned<T> {
    let a = numbers.matrix::<T>(n, n);
    let mut result = Owned::copy_of(a.view());
    let mut m = result.as_mut();
    for j in 0..n {
        for i in 0..n {
            m.set(i, j, a.view().at(i, j) + a.view().at(j, i).conj());
        }
    }
    result
}

fn check_triangular<T: Field>() {
    let mut numbers = Numbers(1);
    for n in SIZES {
        for columns in [1, 3, 40] {
            for bits in 0..8 {
                let (upper, unit, left) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
                let a = numbers.matrix::<T>(n, n);
                let mut a = triangle(a.view(), upper, n, n);
                for i in 0..n {
                    let size = T::Real::from_f64(if unit { 1.0 } else { n as f64 });
                    a.as_mut().set(i, i, T::from_real(size));
                    if unit {
                        for j in (0..n).filter(|j| *j != i) {
                            let small = a.view().at(i, j).times(T::Real::from_f64(1.0 / n as f64));
                            a.as_mut().set(i, j, small);
                        }
                    }
                }
                let (rows, columns) = if left { (n, columns) } else { (columns, n) };
                let b = numbers.matrix::<T>(rows, columns);
                let triangle = Triangle { upper, unit };
                let mut x = Owned::copy_of(b.view());
                if left {
                    solve_left(a.view(), triangle, x.as_mut());
                    assert_close(product(a.view(), x.view()).view(), b.view(), "A X");
                } else {
                    solve_right(a.view(), triangle, x.as_mut());
                    assert_close(product(x.view(), a.view()).view(), b.view(), "X A");
                }
                // Through the adjoint.
                let mut x = Owned::copy_of(b.view());
                let flipped = Triangle { upper: !upper, unit };
                if left {
                    solve_left(a.view().h(), flipped, x.as_mut());
                    assert_close(product(a.view().h(), x.view()).view(), b.view(), "A^H X");
                } else {
                    solve_right(a.view().h(), flipped, x.as_mut());
                    assert_close(product(x.view(), a.view().h()).view(), b.view(), "X A^H");
                }
            }
        }
    }
}

fn check_cholesky<T: Field>() {
    let mut numbers = Numbers(2);
    for n in SIZES {
        let g = numbers.matrix::<T>(n, n + 5);
        let a = product(g.view(), g.view().h());
        for upper in [false, true] {
            let mut work = Owned::copy_of(a.view());
            assert_eq!(linalg::cholesky(work.as_mut(), upper), 0);
            let factor = triangle(work.view(), upper, n, n);
            let l = if upper { factor.view().h() } else { factor.view() };
            assert_close(product(l, l.h()).view(), a.view(), "L L^H");
            assert!((0..n).all(|i| l.at(i, i).re() > T::Real::ZERO));
            if n > 0 && n < 40 {
                let mut inverse = Owned::copy_of(factor.view());
                assert_eq!(linalg::cholesky_inverse(inverse.as_mut(), upper), 0);
                let identity = product(inverse.view(), a.view());
                let scale = largest(inverse.view()) * largest(a.view()) * n as f64;
                assert!(error(identity.view(), Owned::identity(n).view(), scale) < 30.0);
            }
        }
        // The first minor that is not positive.
        for bad in [0, n / 2, n.saturating_sub(1)] {
            if bad < n {
                let mut work = Owned::copy_of(a.view());
                work.as_mut().set(bad, bad, -T::ONE);
                assert_eq!(linalg::cholesky(work.as_mut(), false), bad as i32 + 1);
            }
        }
    }
}

fn permute<T: Field>(pivots: &[i32], a: &mut Owned<T>) {
    for (i, pivot) in pivots.iter().enumerate() {
        a.as_mut().swap_rows(i, *pivot as usize - 1);
    }
}

fn check_lu<T: Field>() {
    let mut numbers = Numbers(3);
    for (m, n) in shapes() {
        let a = numbers.matrix::<T>(m, n);
        let k = m.min(n);
        let mut lu = Owned::copy_of(a.view());
        let mut pivots = vec![0; k];
        assert_eq!(linalg::lu_factor(lu.as_mut(), &mut pivots), 0);
        let mut l = triangle(lu.view(), false, m, k);
        for i in 0..k {
            l.as_mut().set(i, i, T::ONE);
        }
        assert!(largest(l.view()) <= 2.0_f64.sqrt() + 1e-3);
        let u = triangle(lu.view(), true, k, n);
        let mut pa = Owned::copy_of(a.view());
        permute(&pivots, &mut pa);
        assert_close(product(l.view(), u.view()).view(), pa.view(), "L U");
        if m == n {
            let b = numbers.matrix::<T>(n, 3);
            for (transpose, conjugate) in [(false, false), (true, false), (true, true)] {
                let mut x = Owned::copy_of(b.view());
                linalg::lu_solve(lu.view(), &pivots, x.as_mut(), transpose, conjugate);
                let a = match (transpose, conjugate) {
                    (false, _) => a.view(),
                    (true, false) => a.view().t(),
                    (true, true) => a.view().h(),
                };
                let scale = largest(x.view()) * largest(a);
                let e = error(product(a, x.view()).view(), b.view(), scale);
                assert!(e < 30.0, "A X = B, {n}: {e}");
            }
        }
    }
    let mut zeros = Owned::<T>::zeros(3, 3);
    assert_eq!(linalg::lu_factor(zeros.as_mut(), &mut [0; 3]), 1);
}

fn check_qr<T: Field>() {
    let mut numbers = Numbers(4);
    for (m, n) in shapes() {
        let a = numbers.matrix::<T>(m, n);
        let k = m.min(n);
        let mut qr = Owned::copy_of(a.view());
        let mut tau = vec![T::ZERO; k];
        linalg::geqrf(qr.as_mut(), &mut tau);
        let r = triangle(qr.view(), true, k, n);
        assert!((0..k).all(|i| r.view().at(i, i).im() == T::Real::ZERO));
        let mut q = Owned::zeros(m, k);
        q.as_mut().copy_from(qr.view().block((0, 0), m, k));
        linalg::orgqr(q.as_mut(), &tau);
        assert_orthogonal(q.view(), "Q");
        assert_close(product(q.view(), r.view()).view(), a.view(), "Q R");
        // The same product, applied to other matrices from both sides.
        let mut full = Owned::zeros(m, m);
        full.as_mut().block((0, 0), m, k).copy_from(qr.view().block((0, 0), m, k));
        linalg::orgqr(full.as_mut(), &tau);
        for bits in 0..4 {
            let (left, adjoint) = (bits & 1 != 0, bits & 2 != 0);
            let c = if left { numbers.matrix::<T>(m, 5) } else { numbers.matrix::<T>(5, m) };
            let mut result = Owned::copy_of(c.view());
            linalg::ormqr(qr.view(), &tau, result.as_mut(), left, adjoint);
            let q = if adjoint { full.view().h() } else { full.view() };
            let expected = if left { product(q, c.view()) } else { product(c.view(), q) };
            assert_close(result.view(), expected.view(), "op(Q) C");
        }
    }
}

fn check_ldl<T: Field>() {
    let mut numbers = Numbers(5);
    for n in SIZES {
        for is_hermitian in [false, true] {
            let a = if is_hermitian {
                hermitian::<T>(&mut numbers, n)
            } else {
                let a = numbers.matrix::<T>(n, n);
                let mut s = Owned::zeros(n, n);
                for j in 0..n {
                    for i in 0..n {
                        s.as_mut().set(i, j, a.view().at(i, j) + a.view().at(j, i));
                    }
                }
                s
            };
            let mut ld = triangle(a.view(), false, n, n);
            let mut pivots = vec![0; n];
            assert_eq!(linalg::ldl_factor(ld.as_mut(), &mut pivots, is_hermitian), 0);
            assert!(linalg::are_ldl_pivots(&pivots));
            let b = numbers.matrix::<T>(n, 2);
            let mut x = Owned::copy_of(b.view());
            linalg::ldl_solve(ld.view(), &pivots, x.as_mut(), is_hermitian);
            let scale = largest(x.view()) * largest(a.view());
            let e = error(product(a.view(), x.view()).view(), b.view(), scale);
            assert!(e < 30.0, "A X = B, {n}: {e}");
        }
    }
}

/// Matrices that are hard for iterations.
fn special<T: Field>(n: usize) -> Vec<(&'static str, Owned<T>)> {
    let build = |f: &dyn Fn(usize, usize) -> f64| {
        let mut result = Owned::<T>::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                result.as_mut().set(i, j, T::from_real(T::Real::from_f64(f(i, j))));
            }
        }
        result
    };
    let diagonal = |i: usize, j: usize, x: f64| if i == j { x } else { 0.0 };
    vec![
        ("zero", build(&|_, _| 0.0)),
        ("identity", build(&|i, j| diagonal(i, j, 1.0))),
        ("ones", build(&|_, _| 1.0)),
        ("hilbert", build(&|i, j| 1.0 / (i + j + 1) as f64)),
        ("graded", build(&|i, j| 0.5_f64.powi((i + j) as i32))),
        ("reversed", build(&|i, j| 0.5_f64.powi((2 * n - i - j) as i32))),
        ("diagonal", build(&|i, j| diagonal(i, j, i as f64 - 2.0))),
        ("large", build(&|i, j| (1.0 / (i + j + 1) as f64) * 1e30)),
        ("small", build(&|i, j| (1.0 / (i + j + 1) as f64) * 1e-30)),
        (
            "tridiagonal",
            build(&|i, j| {
                if i == j {
                    2.0
                } else if i.abs_diff(j) == 1 {
                    -1.0
                } else {
                    0.0
                }
            }),
        ),
        ("exchange", build(&|i, j| if i + j + 1 == n { 1.0 } else { 0.0 })),
    ]
}

fn check_eigh_of<T: Field>(a: &Owned<T>, what: &str) {
    let n = a.view().rows();
    for upper in [false, true] {
        let mut v = Owned::copy_of(a.view());
        // The other triangle must not matter.
        for j in 0..n {
            for i in 0..n {
                if if upper { i > j } else { i < j } {
                    v.as_mut().set(i, j, T::from_real(T::Real::NAN));
                }
            }
        }
        let mut only_values = Owned::copy_of(v.view());
        let mut values = vec![T::Real::ZERO; n];
        assert_eq!(linalg::eigh(v.as_mut(), &mut values, upper, true), 0, "{what} {n}");
        assert!(values.is_sorted(), "{what}");
        assert_orthogonal(v.view(), what);
        let mut scaled = Owned::copy_of(v.view());
        for (j, value) in values.iter().enumerate() {
            scaled.as_mut().column_mut(j).iter_mut().for_each(|x| *x = x.times(*value));
        }
        assert_close(product(scaled.view(), v.view().h()).view(), a.view(), what);
        let mut again = vec![T::Real::ZERO; n];
        assert_eq!(linalg::eigh(only_values.as_mut(), &mut again, upper, false), 0);
        let scale = values.iter().fold(0.0, |max, x| x.to_f64().abs().max(max));
        for (x, y) in values.iter().zip(&again) {
            let distance = (*x - *y).to_f64().abs();
            assert!(distance <= 30.0 * n as f64 * T::Real::EPSILON.to_f64() * scale, "{what}");
        }
    }
}

fn check_eigh<T: Field>() {
    let mut numbers = Numbers(6);
    for n in SIZES {
        check_eigh_of(&hermitian::<T>(&mut numbers, n), "random");
    }
    for n in [1, 2, 3, 20, 70] {
        for (name, a) in special::<T>(n) {
            check_eigh_of(&a, name);
        }
    }
}

fn check_svd_of<T: Field>(a: &Owned<T>, what: &str) {
    let (m, n) = (a.view().rows(), a.view().columns());
    let k = m.min(n);
    for full in [false, true] {
        let mut u = Owned::<T>::zeros(m, if full { m } else { k });
        let mut vh = Owned::<T>::zeros(if full { n } else { k }, n);
        let mut s = vec![T::Real::ZERO; k];
        let info = linalg::svd(a.view(), Some(u.as_mut()), &mut s, Some(vh.as_mut()));
        assert_eq!(info, 0, "{what} {m}x{n}");
        assert!(s.iter().rev().is_sorted() && s.iter().all(|s| *s >= T::Real::ZERO), "{what}");
        assert_orthogonal(u.view(), what);
        assert_orthogonal(vh.view().h(), what);
        let mut scaled = Owned::zeros(m, k);
        scaled.as_mut().copy_from(u.view().block((0, 0), m, k));
        for (j, s) in s.iter().enumerate() {
            scaled.as_mut().column_mut(j).iter_mut().for_each(|x| *x = x.times(*s));
        }
        let vh = vh.view().block((0, 0), k, n);
        assert_close(product(scaled.view(), vh).view(), a.view(), what);
        let mut again = vec![T::Real::ZERO; k];
        assert_eq!(linalg::svd(a.view(), None, &mut again, None), 0);
        for (x, y) in s.iter().zip(&again) {
            let distance = (*x - *y).to_f64().abs();
            assert!(distance <= 30.0 * k as f64 * T::Real::EPSILON.to_f64() * s[0].to_f64());
        }
    }
}

fn check_svd<T: Field>() {
    let mut numbers = Numbers(7);
    for (m, n) in shapes() {
        check_svd_of(&numbers.matrix::<T>(m, n), "random");
        if m.min(n) > 2 {
            let low = product(numbers.matrix::<T>(m, 2).view(), numbers.matrix::<T>(2, n).view());
            check_svd_of(&low, "rank 2");
        }
    }
    for n in [1, 2, 3, 20, 70] {
        for (name, a) in special::<T>(n) {
            check_svd_of(&a, name);
        }
    }
}

fn check_eig_of<T: EigenField>(a: &Owned<T>, what: &str, limit: f64)
where
    Complex<T::Real>: Field<Real = T::Real>,
{
    let n = a.view().rows();
    let mut work = Owned::copy_of(a.view());
    let mut values = vec![Complex::<T::Real>::ZERO; n];
    let mut v = Owned::<Complex<T::Real>>::zeros(n, n);
    let info = T::eig(work.as_mut(), &mut values, Some(v.as_mut()));
    assert_eq!(info, 0, "{what} {n}");
    let mut wide = Owned::<Complex<T::Real>>::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            let x = a.view().at(i, j);
            wide.as_mut().set(i, j, Complex { re: x.re(), im: x.im() });
        }
        let length: f64 = (0..n).map(|i| v.view().at(i, j).modulus().to_f64().powi(2)).sum();
        assert!((length - 1.0).abs() < 1e-4, "{what}: a vector has the length {length}");
    }
    let mut scaled = Owned::copy_of(v.view());
    for (j, value) in values.iter().enumerate() {
        scaled.as_mut().column_mut(j).iter_mut().for_each(|x| *x = *x * *value);
    }
    let av = product(wide.view(), v.view());
    let e = error(av.view(), scaled.view(), largest(a.view()));
    assert!(e < limit, "A V = V L, {what} {n}: {e}");
    if !T::IS_COMPLEX {
        // Complex eigenvalues come in pairs, the one with the positive imaginary part first.
        let mut j = 0;
        while j < n {
            if values[j].im != T::Real::ZERO {
                assert!(values[j].im > T::Real::ZERO && values[j + 1] == values[j].conj());
                j += 1;
            }
            j += 1;
        }
    }
    let mut work = Owned::copy_of(a.view());
    let mut again = vec![Complex::<T::Real>::ZERO; n];
    assert_eq!(T::eig(work.as_mut(), &mut again, None), 0);
}

fn check_eig<T: EigenField>()
where
    Complex<T::Real>: Field<Real = T::Real>,
{
    // With f64 on ARM, the nearly zero trailing block can stall the double shift.
    let mut ones = Owned::<T>::zeros(35, 35);
    ones.as_mut().fill(T::ONE);
    check_eig_of(&ones, "ones", 100.0);
    let mut numbers = Numbers(8);
    for n in SIZES {
        check_eig_of(&numbers.matrix::<T>(n, n), "random", 100.0);
    }
    for n in [1, 2, 3, 20, 70] {
        for (name, a) in special::<T>(n) {
            check_eig_of(&a, name, 100.0);
        }
        // Without a basis of eigenvectors.
        let mut jordan = Owned::<T>::zeros(n, n);
        let mut cycle = Owned::<T>::zeros(n, n);
        for i in 0..n {
            jordan.as_mut().set(i, i, T::from_real(T::Real::from_f64(3.0)));
            cycle.as_mut().set((i + 1) % n, i, T::ONE);
            if i + 1 < n {
                jordan.as_mut().set(i, i + 1, T::ONE);
            }
        }
        check_eig_of(&jordan, "jordan", 100.0);
        check_eig_of(&cycle, "cycle", 100.0);
        let transposed = Owned::copy_of(jordan.view().t());
        check_eig_of(&transposed, "transposed jordan", 100.0);
    }
}

fn check_least_squares<T: Field>() {
    let mut numbers = Numbers(9);
    for (m, n) in shapes().filter(|(m, n)| m.min(n) > &0) {
        for driver in [Driver::Qr, Driver::PivotedQr, Driver::SingularValues] {
            for rank in [m.min(n), m.min(n) / 2] {
                if rank == 0 || (driver == Driver::Qr && rank < m.min(n)) {
                    continue;
                }
                let a = if rank == m.min(n) {
                    numbers.matrix::<T>(m, n)
                } else {
                    let (l, r) = (numbers.matrix::<T>(m, rank), numbers.matrix::<T>(rank, n));
                    product(l.view(), r.view())
                };
                let b = numbers.matrix::<T>(m, 2);
                let mut x = Owned::zeros(m.max(n), 2);
                x.as_mut().block((0, 0), m, 2).copy_from(b.view());
                let mut s = vec![T::Real::ZERO; m.min(n)];
                let rcond = T::Real::EPSILON * T::Real::from_f64(10.0 * m.max(n) as f64);
                let mut work = Owned::copy_of(a.view());
                let (info, found) =
                    linalg::least_squares(work.as_mut(), x.as_mut(), rcond, &mut s, driver);
                assert_eq!((info, found), (0, rank), "{m}x{n}");
                let x = Owned::copy_of(x.view().block((0, 0), n, 2));
                // The residual is orthogonal to the columns of A, and X to its null space.
                let mut residual = product(a.view(), x.view());
                T::multiply(-T::Real::ONE, b.view(), Owned::identity(2).view(), residual.as_mut());
                let normal = product(a.view().h(), residual.view());
                let zero = Owned::zeros(n, 2);
                let scale = largest(a.view()).powi(2) * largest(x.view()).max(1.0) * m as f64;
                let e = error(normal.view(), zero.view(), scale);
                assert!(e < 50.0, "A^H (A X - B), {m}x{n}: {e}");
            }
        }
    }
}

macro_rules! tests {
    ($($name:ident: $check:ident;)*) => { $(
        #[test]
        fn $name() {
            $check::<f32>();
            $check::<f64>();
            $check::<Complex<f32>>();
            $check::<Complex<f64>>();
        }
    )* };
}

tests! {
    triangular_systems: check_triangular;
    cholesky: check_cholesky;
    lu: check_lu;
    qr: check_qr;
    ldl: check_ldl;
    symmetric_eigenvalues: check_eigh;
    singular_values: check_svd;
    eigenvalues: check_eig;
    least_squares: check_least_squares;
}

/// A NaN must not make an iteration run for ever.
#[test]
fn nan_ends() {
    let n = 40;
    let mut numbers = Numbers(10);
    let mut a = hermitian::<f64>(&mut numbers, n);
    a.as_mut().set(7, 3, f64::NAN);
    let mut values = vec![0.0; n];
    linalg::eigh(Owned::copy_of(a.view()).as_mut(), &mut values, false, true);
    assert_eq!(linalg::svd(a.view(), None, &mut values, None), -4);
    let mut values = vec![Complex::new(0.0, 0.0); n];
    f64::eig(Owned::copy_of(a.view()).as_mut(), &mut values, None);
    let _: Mat<'_, f64> = a.as_mut();
}

/// The public eig operator rejects NaNs. At the Schur layer, an unreducible block
/// still has to exhaust its budget and identify the last unconverged row.
#[test]
fn schur_reports_nonconvergence() {
    fn check<T: EigenField>()
    where
        Complex<T::Real>: Field<Real = T::Real>,
    {
        let mut h = Owned::<T>::identity(4);
        for row in 1..3 {
            h.as_mut().set(row, row - 1, T::from_real(T::Real::NAN));
        }
        let mut values = [Complex::<T::Real>::ZERO; 4];
        assert_eq!(T::schur(h.as_mut(), None, (0, 3), &mut values), 3);
        assert_eq!(values[3], Complex::<T::Real>::ONE);
    }
    check::<f32>();
    check::<f64>();
    check::<Complex<f32>>();
    check::<Complex<f64>>();
}
