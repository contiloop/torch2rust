// SPDX-License-Identifier: BSD-3-Clause

mod textbook;

use batch_linear_algebra::{LinalgKernels, LstsqDriver};
use distance::DistanceKernels;
use linear_algebra_utils::TransposeType;
use textbook::Matrix;

/// The matrices of a batch.
fn matrices(tensor: &Tensor) -> Result<Vec<Matrix>> {
    let sizes = tensor.sizes();
    let [.., rows, columns] = sizes[..] else { panic!("a batch of matrices") };
    let (rows, columns) = (rows as usize, columns as usize);
    if rows * columns == 0 {
        return Ok(Vec::new());
    }
    let values: Vec<Complex> = read(tensor)?.into_iter().map(Complex::from_scalar).collect();
    let matrix = |data: &[Complex]| Matrix { rows, columns, data: data.to_vec() };
    Ok(values.chunks(rows * columns).map(matrix).collect())
}

fn lists(tensor: &Tensor) -> Result<Vec<Vec<Scalar>>> {
    let length = tensor.try_size(-1)?.max(1) as usize;
    Ok(read(tensor)?.chunks(length).map(<[Scalar]>::to_vec).collect())
}

/// Writes complex numbers. A real tensor gets their real parts.
fn write_complex(tensor: &Tensor, values: impl IntoIterator<Item = Complex>) -> Result<()> {
    let is_complex = tensor.is_complex();
    let number = |x: Complex| if is_complex { x.into() } else { Scalar::Double(x.re) };
    write(tensor, &values.into_iter().map(number).collect::<Vec<_>>())
}

fn write_matrices(tensor: &Tensor, matrices: Vec<Matrix>) -> Result<()> {
    write_complex(tensor, matrices.into_iter().flat_map(|matrix| matrix.data))
}

fn write_integers(tensor: &Tensor, values: impl IntoIterator<Item = i64>) -> Result<()> {
    write(tensor, &values.into_iter().map(Scalar::Long).collect::<Vec<_>>())
}

fn write_reals(tensor: &Tensor, values: impl IntoIterator<Item = f64>) -> Result<()> {
    write(tensor, &values.into_iter().map(Scalar::Double).collect::<Vec<_>>())
}

fn check_lapack(tensor: &Tensor, name: &str) -> Result<()> {
    if linear_algebra_utils::is_lapack_type(tensor.dtype()) {
        return Ok(());
    }
    Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(name, tensor.dtype()))
}

struct Textbook;

impl LinalgKernels for Textbook {
    fn cholesky(a: &Tensor, infos: &Tensor, upper: bool) -> Result<()> {
        check_lapack(a, "cholesky_cpu")?;
        let (mut results, mut codes) = (Vec::new(), Vec::new());
        for a in matrices(a)? {
            let (l, info) = textbook::cholesky(&if upper { a.h() } else { a.clone() });
            let factor = if upper { l.h() } else { l };
            results.push(Matrix::new(a.rows, a.rows, |i, j| {
                if if upper { i <= j } else { i >= j } { factor[(i, j)] } else { a[(i, j)] }
            }));
            codes.push(info.into());
        }
        write_matrices(a, results)?;
        write_integers(infos, codes)
    }

    fn cholesky_inverse(a: &Tensor, infos: &Tensor, upper: bool) -> Result<()> {
        check_lapack(a, "cholesky_inverse_out_cpu")?;
        let (mut results, mut codes) = (Vec::new(), Vec::new());
        for a in matrices(a)? {
            let n = a.rows;
            let a = if upper { a.h() } else { a };
            let l = Matrix::new(n, n, |i, j| if i >= j { a[(i, j)] } else { textbook::ZERO });
            let zero = (0..n).position(|i| l[(i, i)] == textbook::ZERO);
            codes.push(zero.map_or(0, |i| i as i64 + 1));
            results.push(textbook::solve(&l.times(&l.h()), &Matrix::identity(n)));
        }
        write_matrices(a, results)?;
        write_integers(infos, codes)
    }

    fn triangular_solve(
        a: &Tensor,
        b: &Tensor,
        left: bool,
        upper: bool,
        transpose: TransposeType,
        unitriangular: bool,
    ) -> Result<()> {
        check_lapack(a, "triangular_solve_cpu")?;
        let solutions = matrices(a)?.into_iter().zip(matrices(b)?).map(|(a, b)| {
            let (a, upper) = match transpose {
                TransposeType::NoTranspose => (a, upper),
                TransposeType::Transpose => (a.t(), !upper),
                TransposeType::ConjTranspose => (a.h(), !upper),
            };
            if left {
                textbook::solve_triangular(&a, &b, upper, unitriangular)
            } else {
                textbook::solve_triangular(&a.t(), &b.t(), !upper, unitriangular).t()
            }
        });
        write_matrices(b, solutions.collect())
    }

    fn lu_factor(a: &Tensor, pivots: &Tensor, infos: &Tensor, pivot: bool) -> Result<()> {
        torch_check!(pivot, "linalg.lu_factor: LU without pivoting is not implemented on the CPU");
        check_lapack(a, "lu_cpu")?;
        let results: Vec<_> = matrices(a)?.iter().map(textbook::lu).collect();
        write_integers(infos, results.iter().map(|(_, _, info)| i64::from(*info)))?;
        write_integers(
            pivots,
            results.iter().flat_map(|(_, p, _)| p.iter().map(|p| i64::from(*p))),
        )?;
        write_matrices(a, results.into_iter().map(|(lu, _, _)| lu).collect())
    }

    fn lu_solve(lu: &Tensor, pivots: &Tensor, b: &Tensor, transpose: TransposeType) -> Result<()> {
        check_lapack(lu, "linalg_lu_solve_cpu")?;
        let mut results = Vec::new();
        for ((lu, pivots), b) in matrices(lu)?.into_iter().zip(lists(pivots)?).zip(matrices(b)?) {
            let n = lu.rows;
            let part = |upper: bool| {
                Matrix::new(n, n, |i, j| match i.cmp(&j) {
                    std::cmp::Ordering::Equal if upper => lu[(i, i)],
                    std::cmp::Ordering::Equal => textbook::ONE,
                    std::cmp::Ordering::Less if upper => lu[(i, j)],
                    std::cmp::Ordering::Greater if !upper => lu[(i, j)],
                    _ => textbook::ZERO,
                })
            };
            let mut a = part(false).times(&part(true));
            for (i, pivot) in pivots.into_iter().map(i64::from_scalar).enumerate().rev() {
                torch_check!(
                    (1..=n as i64).contains(&pivot),
                    "Pivots given to lu_solve must all be greater or equal to 1"
                );
                a.swap_rows(i, pivot as usize - 1);
            }
            let a = match transpose {
                TransposeType::NoTranspose => a,
                TransposeType::Transpose => a.t(),
                TransposeType::ConjTranspose => a.h(),
            };
            results.push(textbook::solve(&a, &b));
        }
        write_matrices(b, results)
    }

    fn unpack_pivots(permutation: &Tensor, pivots: &Tensor) -> Result<()> {
        let mut results = Vec::new();
        for (mut rows, pivots) in lists(permutation)?.into_iter().zip(lists(pivots)?) {
            for (i, pivot) in pivots.into_iter().map(i64::from_scalar).enumerate() {
                torch_check!(
                    (1..=rows.len() as i64).contains(&pivot),
                    "pivots passed to lu_unpack must be between 1 and LU.size(-2) inclusive"
                );
                rows.swap(i, pivot as usize - 1);
            }
            results.extend(rows);
        }
        write(permutation, &results)
    }

    fn ldl_factor(a: &Tensor, pivots: &Tensor, infos: &Tensor, hermitian: bool) -> Result<()> {
        check_lapack(a, "ldl_factor_kernel_cpu")?;
        let results: Vec<_> = matrices(a)?.iter().map(|a| textbook::ldl(a, hermitian)).collect();
        write_integers(infos, results.iter().map(|(_, _, info)| i64::from(*info)))?;
        write_integers(
            pivots,
            results.iter().flat_map(|(_, p, _)| p.iter().map(|p| i64::from(*p))),
        )?;
        write_matrices(a, results.into_iter().map(|(ld, _, _)| ld).collect())
    }

    fn ldl_solve(ld: &Tensor, pivots: &Tensor, b: &Tensor, hermitian: bool) -> Result<()> {
        check_lapack(ld, "ldl_solve_kernel_cpu")?;
        let mut results = Vec::new();
        for ((ld, pivots), b) in matrices(ld)?.into_iter().zip(lists(pivots)?).zip(matrices(b)?) {
            let pivots: Vec<i32> = pivots.into_iter().map(|p| i64::from_scalar(p) as i32).collect();
            results.push(textbook::ldl_solve(&ld, &pivots, &b, hermitian));
        }
        write_matrices(b, results)
    }

    fn geqrf(a: &Tensor, tau: &Tensor) -> Result<()> {
        check_lapack(a, "geqrf_cpu")?;
        if a.numel() == 0 {
            return Ok(());
        }
        let results: Vec<_> = matrices(a)?.iter().map(textbook::geqrf).collect();
        write_complex(tau, results.iter().flat_map(|(_, tau)| tau.iter().copied()))?;
        write_matrices(a, results.into_iter().map(|(qr, _)| qr).collect())
    }

    fn orgqr(a: &Tensor, tau: &Tensor) -> Result<()> {
        check_lapack(a, "orgqr_cpu")?;
        let mut results = Vec::new();
        let taus =
            if tau.numel() == 0 { vec![Vec::new(); a.numel() as usize] } else { lists(tau)? };
        for (a, tau) in matrices(a)?.into_iter().zip(taus) {
            let tau: Vec<Complex> = tau.into_iter().map(Complex::from_scalar).collect();
            let start = Matrix::new(a.rows, a.columns, |i, j| textbook::real(f64::from(i == j)));
            results.push(textbook::apply_q(&a, &tau, &start, false));
        }
        write_matrices(a, results)
    }

    fn ormqr(
        reflectors: &Tensor,
        tau: &Tensor,
        c: &Tensor,
        left: bool,
        transpose: bool,
    ) -> Result<()> {
        check_lapack(c, "ormqr_cpu")?;
        let mut results = Vec::new();
        for ((a, tau), c) in matrices(reflectors)?.into_iter().zip(lists(tau)?).zip(matrices(c)?) {
            let tau: Vec<Complex> = tau.into_iter().map(Complex::from_scalar).collect();
            results.push(if left {
                textbook::apply_q(&a, &tau, &c, transpose)
            } else {
                // `C Q` is the adjoint of `Q^H C^H`.
                textbook::apply_q(&a, &tau, &c.h(), !transpose).h()
            });
        }
        write_matrices(c, results)
    }

    fn eigh(
        values: &Tensor,
        a: &Tensor,
        infos: &Tensor,
        upper: bool,
        compute_vectors: bool,
    ) -> Result<()> {
        check_lapack(a, "linalg_eigh_cpu")?;
        let results: Vec<_> = matrices(a)?
            .iter()
            .map(|a| {
                textbook::eigh(&Matrix::new(a.rows, a.rows, |i, j| {
                    if i == j {
                        textbook::real(a[(i, i)].re)
                    } else if (i < j) == upper {
                        a[(i, j)]
                    } else {
                        a[(j, i)].conj()
                    }
                }))
            })
            .collect();
        write_reals(values, results.iter().flat_map(|(values, _)| values.iter().copied()))?;
        write_integers(infos, vec![0; results.len()])?;
        if compute_vectors {
            write_matrices(a, results.into_iter().map(|(_, vectors)| vectors).collect())?;
        }
        Ok(())
    }

    fn eig(values: &Tensor, vectors: Option<&Tensor>, infos: &Tensor, a: &Tensor) -> Result<()> {
        check_lapack(a, "linalg_eig_out_cpu")?;
        let results: Vec<_> = matrices(a)?.iter().map(textbook::eig).collect();
        write_complex(values, results.iter().flat_map(|(values, _)| values.iter().copied()))?;
        write_integers(infos, vec![0; results.len()])?;
        if let Some(vectors) = vectors {
            write_matrices(vectors, results.into_iter().map(|(_, vectors)| vectors).collect())?;
        }
        Ok(())
    }

    fn svd(
        a: &Tensor,
        u: Option<&Tensor>,
        s: &Tensor,
        vh: Option<&Tensor>,
        infos: &Tensor,
        _driver: Option<&str>,
    ) -> Result<()> {
        check_lapack(a, "linalg_svd_cpu")?;
        let results: Vec<_> = matrices(a)?.iter().map(textbook::svd).collect();
        write_reals(s, results.iter().flat_map(|(_, s, _)| s.iter().copied()))?;
        write_integers(infos, vec![0; results.len()])?;
        if let Some(u) = u {
            let columns = u.try_size(-1)? as usize;
            let part = |u: &Matrix| Matrix::new(u.rows, columns, |i, j| u[(i, j)]);
            write_matrices(u, results.iter().map(|(u, _, _)| part(u)).collect())?;
        }
        if let Some(vh) = vh {
            let rows = vh.try_size(-2)? as usize;
            let part = |v: &Matrix| Matrix::new(rows, v.rows, |i, j| v[(j, i)].conj());
            write_matrices(vh, results.iter().map(|(_, _, v)| part(v)).collect())?;
        }
        Ok(())
    }

    fn lstsq(
        a: &Tensor,
        b: &Tensor,
        rank: Option<&Tensor>,
        singular_values: Option<&Tensor>,
        infos: &Tensor,
        rcond: f64,
        driver: LstsqDriver,
    ) -> Result<()> {
        check_lapack(a, "linalg_lstsq_cpu")?;
        if a.numel() == 0 || b.numel() == 0 {
            ops::zero_::call(b)?;
            return Ok(());
        }
        let (mut solutions, mut ranks, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for (a, b) in matrices(a)?.into_iter().zip(matrices(b)?) {
            let (m, n) = (a.rows, a.columns);
            let (u, s, v) = textbook::svd(&a);
            let limit = if driver.finds_rank() { rcond * s[0] } else { 0.0 };
            let count = s.iter().filter(|s| **s > limit).count();
            let part = u.h().times(&Matrix::new(m, b.columns, |i, j| b[(i, j)]));
            let x = v.times(&Matrix::new(n, b.columns, |i, j| {
                if i < count { part[(i, j)] / textbook::real(s[i]) } else { textbook::ZERO }
            }));
            // Behind the solution is what no solution can reach.
            solutions.push(Matrix::new(b.rows, b.columns, |i, j| {
                if i < n { x[(i, j)] } else { part[(i, j)] }
            }));
            ranks.push(count as i64);
            values.extend(s);
        }
        write_integers(infos, vec![0; ranks.len()])?;
        write_matrices(b, solutions)?;
        if let Some(rank) = rank {
            write_integers(rank, ranks)?;
        }
        if let Some(singular_values) = singular_values {
            write_reals(singular_values, values)?;
        }
        Ok(())
    }
}

fn distance_of(a: &[f64], b: &[f64], p: f64) -> f64 {
    let differences = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    if p == 0.0 {
        differences.filter(|x| *x != 0.0).count() as f64
    } else if p.is_infinite() {
        differences.fold(0.0, f64::max)
    } else {
        differences.map(|x| x.powf(p)).sum::<f64>().powf(1.0 / p)
    }
}

/// The gradient of a distance for the first row.
fn distance_backward(a: &[f64], b: &[f64], p: f64, grad: f64) -> Vec<f64> {
    let dist = distance_of(a, b, p);
    let pairs = a.iter().zip(b).map(|(a, b)| a - b);
    pairs
        .map(|x| {
            if x == 0.0 || dist == 0.0 {
                0.0
            } else if p.is_infinite() {
                if x.abs() == dist { grad * x.signum() } else { 0.0 }
            } else {
                grad * x.signum() * (x.abs() / dist).powf(p - 1.0)
            }
        })
        .collect()
}

fn rows_of(x: &Tensor) -> Result<Vec<Vec<f64>>> {
    let rows = lists(x)?.into_iter();
    Ok(rows.map(|row| row.into_iter().map(f64::from_scalar).collect()).collect())
}

fn check_floating(x: &Tensor, name: &str) -> Result<()> {
    at_dispatch_floating_types!(x.dtype(), name, T => Ok(()))
}

impl DistanceKernels for Textbook {
    fn cdist(out: &Tensor, x1: &Tensor, x2: &Tensor, p: f64) -> Result<()> {
        check_floating(out, "cdist")?;
        let (rows1, rows2) = (x1.try_size(1)? as usize, x2.try_size(1)? as usize);
        let (x1, x2) = (rows_of(x1)?, rows_of(x2)?);
        let batches = x1.chunks(rows1).zip(x2.chunks(rows2));
        let distances = batches.flat_map(|(x1, x2)| {
            x1.iter().flat_map(move |a| x2.iter().map(move |b| distance_of(a, b, p)))
        });
        write_reals(out, distances)
    }

    fn cdist_backward(
        out: &Tensor,
        grad: &Tensor,
        x1: &Tensor,
        x2: &Tensor,
        p: f64,
        _dist: &Tensor,
    ) -> Result<()> {
        check_floating(out, "cdist_backward")?;
        let (rows1, rows2) = (x1.try_size(1)? as usize, x2.try_size(1)? as usize);
        let (x1, x2, grad) = (rows_of(x1)?, rows_of(x2)?, rows_of(grad)?);
        let mut result = Vec::new();
        for (i, a) in x1.iter().enumerate() {
            let mut sum = vec![0.0; a.len()];
            for (j, grad) in grad[i].iter().enumerate() {
                let part = distance_backward(a, &x2[i / rows1 * rows2 + j], p, *grad);
                sum.iter_mut().zip(part).for_each(|(sum, x)| *sum += x);
            }
            result.extend(sum);
        }
        write_reals(out, result)
    }

    fn pdist(out: &Tensor, x: &Tensor, p: f64) -> Result<()> {
        check_floating(out, "pdist")?;
        let x = rows_of(x)?;
        let pairs = (0..x.len()).flat_map(|i| (i + 1..x.len()).map(move |j| (i, j)));
        write_reals(out, pairs.map(|(i, j)| distance_of(&x[i], &x[j], p)))
    }

    fn pdist_backward(
        out: &Tensor,
        grad: &Tensor,
        x: &Tensor,
        p: f64,
        _dist: &Tensor,
    ) -> Result<()> {
        check_floating(out, "pdist_backward")?;
        let x = rows_of(x)?;
        let mut result = vec![vec![0.0; x[0].len()]; x.len()];
        let pairs = (0..x.len()).flat_map(|i| (i + 1..x.len()).map(move |j| (i, j)));
        for ((i, j), grad) in pairs.zip(read(grad)?) {
            let part = distance_backward(&x[i], &x[j], p, f64::from_scalar(grad));
            for (k, x) in part.into_iter().enumerate() {
                result[i][k] += x;
                result[j][k] -= x;
            }
        }
        write_reals(out, result.concat())
    }
}

fn dot_kernel(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    let products = read(a)?.into_iter().zip(read(b)?).map(|(a, b)| mul(a, b));
    write(out, &[products.fold(Scalar::Long(0), add)])
}

torch2rust_aten::linalg_family! {
    CpuKernels<Textbook, Textbook> {
        addmm_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        addmv_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        baddbmm_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        bmm_out: |a, b, out| matmul(None, a, b, Scalar::Long(1), out),
        dot: |self_, tensor| linear_algebra::dot(self_, tensor, dot_kernel),
        vdot: |self_, tensor| linear_algebra::vdot(self_, tensor, dot_kernel),
        mm_out: |a, b, out| matmul(None, a, b, Scalar::Long(1), out),
        _addmm_activation_out: |self_, a, b, beta, alpha, use_gelu, out| {
            matmul(Some((self_, beta)), a, b, alpha, out)?;
            linear_algebra::activate(out, use_gelu)
        },
    }
}
