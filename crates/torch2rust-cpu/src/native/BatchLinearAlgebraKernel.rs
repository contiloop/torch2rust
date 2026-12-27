// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/BatchLinearAlgebraKernel.cpp

//! Factorizations for batches of matrices. The algorithms are in [`crate::linalg`].

use crate::engine::{get_num_threads, parallel_for};
use crate::linalg::{self, Driver, EigenField, Field, Mat, Owned, Triangle, View};
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust_aten::native::batch_linear_algebra::{LinalgKernels, LstsqDriver};
use torch2rust_aten::native::linear_algebra_utils::TransposeType;
use torch2rust_aten::{KernelOperands, LockedOperands, Tensor, at_dispatch};
use torch2rust_c10::{Access, Complex, Result, SharedPtr, TensorMeta, torch_check};

use Access::{Read, Write};

/// The four types of LAPACK.
macro_rules! dispatch {
    ($dtype:expr, $name:expr, $T:ident => $body:expr) => {
        at_dispatch!($dtype, $name, [
            Float: f32,
            Double: f64,
            ComplexFloat: Complex<f32>,
            ComplexDouble: Complex<f64>,
        ], $T => $body)
    };
}

type Real<T> = <T as Field>::Real;

/// The operands of a kernel for one matrix of the batch.
struct Item<'a> {
    locked: &'a [(&'a TensorMeta, SharedPtr)],
    /// The index in the batch.
    index: usize,
}

impl Item<'_> {
    /// The sizes and strides behind those of the batch, and the address.
    fn operand(&self, arg: usize, dims: usize) -> (&[i64], &[i64], *mut u8) {
        let (meta, start) = self.locked[arg];
        let batch = meta.sizes().len() - dims;
        let (batch_sizes, sizes) = meta.sizes().split_at(batch);
        let (batch_strides, strides) = meta.strides().split_at(batch);
        let (mut index, mut offset) = (self.index as i64, 0);
        for (size, stride) in batch_sizes.iter().zip(batch_strides).rev() {
            offset += index % size * stride;
            index /= size;
        }
        (sizes, strides, start.byte_offset(offset * meta.itemsize() as i64).get())
    }

    /// # Safety
    /// The operand has this type, and nothing writes to it meanwhile.
    unsafe fn view<T: Field>(&self, arg: usize) -> View<'_, T> {
        let (sizes, strides, data) = self.operand(arg, 2);
        // SAFETY: locking has checked that the elements are in the storage.
        unsafe {
            View::from_raw(
                data.cast_const().cast(),
                sizes[0] as usize,
                sizes[1] as usize,
                strides[0] as isize,
                strides[1] as isize,
            )
        }
    }

    /// A matrix that is stored by columns.
    ///
    /// # Safety
    /// The operand has this type, was locked for writing, and this is the only use of the matrix.
    unsafe fn matrix<T: Field>(&self, arg: usize) -> Mat<'_, T> {
        let (sizes, strides, data) = self.operand(arg, 2);
        assert!(is_by_columns(sizes, strides));
        // SAFETY: as above. The rows of a column are neighbours.
        unsafe {
            Mat::from_raw(
                data.cast(),
                sizes[0] as usize,
                sizes[1] as usize,
                (strides[1] as usize).max(sizes[0] as usize),
            )
        }
    }

    /// A contiguous vector. As for [`Item::matrix`], the caller must ensure
    /// exclusive write access and the correct type before dereferencing it.
    fn vector_ptr<T>(&self, arg: usize) -> *mut [T] {
        let (sizes, strides, data) = self.operand(arg, 1);
        assert!(sizes[0] <= 1 || strides[0] == 1);
        std::ptr::slice_from_raw_parts_mut(data.cast(), sizes[0] as usize)
    }

    /// A copy of a vector with any stride.
    ///
    /// # Safety
    /// As for [`Item::view`].
    unsafe fn values<T: Copy>(&self, arg: usize) -> Vec<T> {
        let (sizes, strides, data) = self.operand(arg, 1);
        let data = data.cast_const().cast::<T>();
        // SAFETY: as above.
        (0..sizes[0]).map(|i| unsafe { *data.offset((i * strides[0]) as isize) }).collect()
    }

    /// One number for the matrix.
    ///
    /// # Safety
    /// The operand has this type and was locked for writing.
    unsafe fn set<T>(&self, arg: usize, value: T) {
        let (_, _, data) = self.operand(arg, 0);
        // SAFETY: each matrix has a number of its own.
        unsafe { data.cast::<T>().write(value) };
    }
}

fn is_by_columns(sizes: &[i64], strides: &[i64]) -> bool {
    let (rows, columns) = (sizes[0], sizes[1]);
    (rows <= 1 || strides[0] == 1) && (columns <= 1 || strides[1] >= rows.max(1))
}

/// Calls a function for each matrix of a batch. `work` is about how many multiplications one takes.
///
/// Threads share small matrices, and work together on a large one.
fn for_each(
    operands: &KernelOperands,
    count: usize,
    work: usize,
    f: impl Fn(&Item<'_>) + Sync,
) -> Result<()> {
    let locked = operands.lock()?;
    let locked: Vec<_> = addresses(&locked);
    let run = |index: usize| f(&Item { locked: &locked, index });
    let is_large = work > 1 << 22 && count < get_num_threads();
    if count == 1 || is_large {
        (0..count).for_each(run);
    } else {
        parallel_for(0..count, (1 << 15) / work.max(1), |part| part.for_each(run));
    }
    Ok(())
}

fn addresses<'a>(locked: &LockedOperands<'a>) -> Vec<(&'a TensorMeta, SharedPtr)> {
    (0..locked.len()).map(|arg| (locked.meta(arg), locked.ptr(arg))).collect()
}

/// The number of matrices in a batch, and the lengths of one.
fn shape(a: &Tensor) -> (usize, usize, usize) {
    let sizes = a.sizes();
    let (batch, matrix) = sizes.split_at(sizes.len() - 2);
    (batch.iter().product::<i64>() as usize, matrix[0] as usize, matrix[1] as usize)
}

/// The algorithms of [`crate::linalg`] as kernels.
pub(super) struct Lapack;

impl LinalgKernels for Lapack {
    fn cholesky(a: &Tensor, infos: &Tensor, upper: bool) -> Result<()> {
        let (count, n, _) = shape(a);
        let operands = KernelOperands::new([(a, Write), (infos, Write)]);
        dispatch!(a.dtype(), "cholesky_cpu", T => for_each(&operands, count, n * n * n / 3, |item| {
            // SAFETY: the types were chosen by those of the operands, and each matrix is used once.
            unsafe { item.set(1, linalg::cholesky(item.matrix::<T>(0), upper)) };
        }))
    }

    fn cholesky_inverse(a: &Tensor, infos: &Tensor, upper: bool) -> Result<()> {
        let (count, n, _) = shape(a);
        let operands = KernelOperands::new([(a, Write), (infos, Write)]);
        let name = "cholesky_inverse_out_cpu";
        dispatch!(a.dtype(), name, T => for_each(&operands, count, 2 * n * n * n, |item| {
            // SAFETY: as in `cholesky`.
            unsafe { item.set(1, linalg::cholesky_inverse(item.matrix::<T>(0), upper)) };
        }))
    }

    fn triangular_solve(
        a: &Tensor,
        b: &Tensor,
        left: bool,
        upper: bool,
        transpose: TransposeType,
        unitriangular: bool,
    ) -> Result<()> {
        let (count, rows, columns) = shape(b);
        let n = if left { rows } else { columns };
        let operands = KernelOperands::new([(a, Read), (b, Write)]);
        let name = "triangular_solve_cpu";
        let is_transposed = transpose != TransposeType::NoTranspose;
        let triangle = Triangle { upper: upper != is_transposed, unit: unitriangular };
        dispatch!(a.dtype(), name, T => for_each(&operands, count, n * rows * columns, |item| {
            // SAFETY: as in `cholesky`, and the two operands share no memory.
            let a = unsafe { item.view::<T>(0) };
            let a = match transpose {
                TransposeType::NoTranspose => a,
                TransposeType::Transpose => a.t(),
                TransposeType::ConjTranspose => a.h(),
            };
            let (sizes, strides, data) = item.operand(1, 2);
            if is_by_columns(sizes, strides) {
                // SAFETY: as above.
                let b = unsafe { item.matrix::<T>(1) };
                solve(a, triangle, b, left);
            } else if is_by_columns(&[sizes[1], sizes[0]], &[strides[1], strides[0]]) {
                // The transposed system has the same solution.
                let stride = (strides[0] as usize).max(columns);
                // SAFETY: as above, with rows and columns exchanged.
                let b = unsafe { Mat::from_raw(data.cast::<T>(), columns, rows, stride) };
                solve(a.t(), Triangle { upper: !triangle.upper, ..triangle }, b, !left);
            } else {
                let place = |i: usize, j: usize| {
                    data.cast::<T>().wrapping_offset(
                        i as isize * strides[0] as isize + j as isize * strides[1] as isize,
                    )
                };
                // SAFETY: as above.
                let mut copy = Owned::copy_of(unsafe { item.view::<T>(1) });
                solve(a, triangle, copy.as_mut(), left);
                for j in 0..columns {
                    for i in 0..rows {
                        // SAFETY: the element is in the matrix, which nobody else uses.
                        unsafe { *place(i, j) = copy.view().at(i, j) };
                    }
                }
            }
        }))
    }

    fn lu_factor(a: &Tensor, pivots: &Tensor, infos: &Tensor, pivot: bool) -> Result<()> {
        torch_check!(pivot, "linalg.lu_factor: LU without pivoting is not implemented on the CPU");
        let (count, m, n) = shape(a);
        let work = m * n * m.min(n);
        let operands = KernelOperands::new([(a, Write), (pivots, Write), (infos, Write)]);
        dispatch!(a.dtype(), "lu_cpu", T => for_each(&operands, count, work, |item| {
            // SAFETY: as in `cholesky`.
            unsafe { item.set(2, linalg::lu_factor(item.matrix::<T>(0), &mut *item.vector_ptr(1))) };
        }))
    }

    fn lu_solve(lu: &Tensor, pivots: &Tensor, b: &Tensor, transpose: TransposeType) -> Result<()> {
        let (count, n, columns) = shape(b);
        let operands = KernelOperands::new([(lu, Read), (pivots, Read), (b, Write)]);
        let is_transposed = transpose != TransposeType::NoTranspose;
        let is_conjugated = transpose == TransposeType::ConjTranspose;
        let is_wrong = AtomicBool::new(false);
        let work = 2 * n * n * columns;
        dispatch!(lu.dtype(), "linalg_lu_solve_cpu", T => for_each(&operands, count, work, |item| {
            // SAFETY: as in `cholesky`.
            let (lu, pivots, b) =
                unsafe { (item.view::<T>(0), item.values::<i32>(1), item.matrix::<T>(2)) };
            if are_rows(&pivots, n) {
                linalg::lu_solve(lu, &pivots, b, is_transposed, is_conjugated);
            } else {
                is_wrong.store(true, Ordering::Relaxed);
            }
        }))?;
        torch_check!(
            !is_wrong.into_inner(),
            "Pivots given to lu_solve must all be greater or equal to 1 and not exceed the number of \
             rows. Did you properly pass the result of lu_factor?"
        );
        Ok(())
    }

    fn unpack_pivots(permutation: &Tensor, pivots: &Tensor) -> Result<()> {
        let sizes = permutation.sizes();
        let (rows, batch) = sizes.split_last().expect("a list of rows");
        let count = batch.iter().product::<i64>() as usize;
        let operands = KernelOperands::new([(permutation, Write), (pivots, Read)]);
        let is_wrong = AtomicBool::new(false);
        for_each(&operands, count, *rows as usize, |item| {
            // SAFETY: the operator makes a list of `int64` and has checked that the pivots are `int32`.
            let (rows, pivots) =
                unsafe { (&mut *item.vector_ptr::<i64>(0), item.values::<i32>(1)) };
            if !are_rows(&pivots, rows.len()) {
                return is_wrong.store(true, Ordering::Relaxed);
            }
            for (i, pivot) in pivots.iter().enumerate() {
                rows.swap(i, *pivot as usize - 1);
            }
        })?;
        torch_check!(
            !is_wrong.into_inner(),
            "pivots passed to lu_unpack must be between 1 and LU.size(-2) inclusive.Did you properly \
             pass the result of lu_factor?"
        );
        Ok(())
    }

    fn ldl_factor(a: &Tensor, pivots: &Tensor, infos: &Tensor, hermitian: bool) -> Result<()> {
        let (count, n, _) = shape(a);
        let operands = KernelOperands::new([(a, Write), (pivots, Write), (infos, Write)]);
        let work = n * n * n / 3;
        dispatch!(a.dtype(), "ldl_factor_kernel_cpu", T => for_each(&operands, count, work, |item| {
            // SAFETY: as in `cholesky`.
            unsafe {
                let info = linalg::ldl_factor(item.matrix::<T>(0), &mut *item.vector_ptr(1), hermitian);
                item.set(2, info);
            }
        }))
    }

    fn ldl_solve(ld: &Tensor, pivots: &Tensor, b: &Tensor, hermitian: bool) -> Result<()> {
        let (count, n, columns) = shape(b);
        let operands = KernelOperands::new([(ld, Read), (pivots, Read), (b, Write)]);
        let is_wrong = AtomicBool::new(false);
        let work = 2 * n * n * columns;
        dispatch!(ld.dtype(), "ldl_solve_kernel_cpu", T => for_each(&operands, count, work, |item| {
            // SAFETY: as in `cholesky`.
            let (ld, pivots, b) =
                unsafe { (item.view::<T>(0), item.values::<i32>(1), item.matrix::<T>(2)) };
            if linalg::are_ldl_pivots(&pivots) {
                linalg::ldl_solve(ld, &pivots, b, hermitian);
            } else {
                is_wrong.store(true, Ordering::Relaxed);
            }
        }))?;
        torch_check!(
            !is_wrong.into_inner(),
            "torch.linalg.ldl_solve: the pivots are not those of torch.linalg.ldl_factor"
        );
        Ok(())
    }

    fn geqrf(a: &Tensor, tau: &Tensor) -> Result<()> {
        let (count, m, n) = shape(a);
        let operands = KernelOperands::new([(a, Write), (tau, Write)]);
        dispatch!(a.dtype(), "geqrf_cpu", T => {
            if a.numel() == 0 {
                return Ok(());
            }
            for_each(&operands, count, 2 * m * n * m.min(n), |item| {
                // SAFETY: as in `cholesky`.
                unsafe { linalg::geqrf(item.matrix::<T>(0), &mut *item.vector_ptr(1)) };
            })
        })
    }

    fn orgqr(a: &Tensor, tau: &Tensor) -> Result<()> {
        let (count, m, n) = shape(a);
        let operands = KernelOperands::new([(a, Write), (tau, Read)]);
        dispatch!(a.dtype(), "orgqr_cpu", T => for_each(&operands, count, 2 * m * n * n, |item| {
            // SAFETY: as in `cholesky`.
            unsafe { linalg::orgqr(item.matrix::<T>(0), &item.values(1)) };
        }))
    }

    fn ormqr(
        reflectors: &Tensor,
        tau: &Tensor,
        c: &Tensor,
        left: bool,
        transpose: bool,
    ) -> Result<()> {
        let (count, m, n) = shape(c);
        let operands = KernelOperands::new([(reflectors, Read), (tau, Read), (c, Write)]);
        let work = 4 * m * n * if left { m } else { n };
        dispatch!(c.dtype(), "ormqr_cpu", T => for_each(&operands, count, work, |item| {
            // SAFETY: as in `cholesky`.
            unsafe {
                let tau = item.values::<T>(1);
                linalg::ormqr(item.view(0), &tau, item.matrix(2), left, transpose);
            }
        }))
    }

    fn eigh(
        values: &Tensor,
        a: &Tensor,
        infos: &Tensor,
        upper: bool,
        compute_vectors: bool,
    ) -> Result<()> {
        let (count, n, _) = shape(a);
        let operands = KernelOperands::new([(a, Write), (values, Write), (infos, Write)]);
        dispatch!(a.dtype(), "linalg_eigh_cpu", T => for_each(&operands, count, 9 * n * n * n, |item| {
            // SAFETY: as in `cholesky`. The eigenvalues have the real type.
            unsafe {
                let values = &mut *item.vector_ptr::<Real<T>>(1);
                item.set(2, linalg::eigh(item.matrix::<T>(0), values, upper, compute_vectors));
            }
        }))
    }

    fn eig(values: &Tensor, vectors: Option<&Tensor>, infos: &Tensor, a: &Tensor) -> Result<()> {
        let (count, n, _) = shape(a);
        let mut list = vec![(a, Read), (values, Write), (infos, Write)];
        list.extend(vectors.map(|vectors| (vectors, Write)));
        let has_vectors = vectors.is_some();
        let operands = KernelOperands::new(list);
        let work = 25 * n * n * n;
        dispatch!(a.dtype(), "linalg_eig_out_cpu", T => for_each(&operands, count, work, |item| {
            // SAFETY: as in `cholesky`. The results have the complex type.
            unsafe {
                let mut a = Owned::copy_of(item.view::<T>(0));
                let values = &mut *item.vector_ptr::<Complex<Real<T>>>(1);
                let vectors = has_vectors.then(|| item.matrix(3));
                item.set(2, <T as EigenField>::eig(a.as_mut(), values, vectors));
            }
        }))
    }

    fn svd(
        a: &Tensor,
        u: Option<&Tensor>,
        s: &Tensor,
        vh: Option<&Tensor>,
        infos: &Tensor,
        _driver: Option<&str>,
    ) -> Result<()> {
        let (count, m, n) = shape(a);
        let mut list = vec![(a, Read), (s, Write), (infos, Write)];
        list.extend(u.into_iter().chain(vh).map(|factor| (factor, Write)));
        let has_vectors = u.is_some() && vh.is_some();
        let operands = KernelOperands::new(list);
        let work = 20 * m * n * m.min(n);
        dispatch!(a.dtype(), "linalg_svd_cpu", T => for_each(&operands, count, work, |item| {
            // SAFETY: as in `cholesky`. The singular values have the real type.
            unsafe {
                let s = &mut *item.vector_ptr::<Real<T>>(1);
                let u = has_vectors.then(|| item.matrix(3));
                let vh = has_vectors.then(|| item.matrix(4));
                item.set(2, linalg::svd(item.view::<T>(0), u, s, vh));
            }
        }))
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
        let (count, m, n) = shape(a);
        let mut list = vec![(a, Write), (b, Write), (infos, Write)];
        list.extend(rank.into_iter().chain(singular_values).map(|out| (out, Write)));
        let (has_rank, has_values) = (rank.is_some(), singular_values.is_some());
        let operands = KernelOperands::new(list);
        let driver = match driver {
            LstsqDriver::Gels => Driver::Qr,
            LstsqDriver::Gelsy => Driver::PivotedQr,
            LstsqDriver::Gelsd | LstsqDriver::Gelss => Driver::SingularValues,
        };
        let work = 4 * m * n * m.min(n);
        dispatch!(a.dtype(), "linalg_lstsq_cpu", T => for_each(&operands, count, work, |item| {
            let rcond = <Real<T> as linalg::Real>::from_f64(rcond);
            let mut own = vec![<Real<T> as Field>::ZERO; if has_values { 0 } else { m.min(n) }];
            // SAFETY: as in `cholesky`. The singular values have the real type.
            unsafe {
                let values = if has_values { &mut *item.vector_ptr::<Real<T>>(4) } else { &mut own[..] };
                let (a, b) = (item.matrix::<T>(0), item.matrix::<T>(1));
                let (info, rank) = linalg::least_squares(a, b, rcond, values, driver);
                item.set(2, info);
                if has_rank {
                    item.set(3, rank as i64);
                }
            }
        }))
    }
}

fn solve<T: Field>(a: View<'_, T>, triangle: Triangle, b: Mat<'_, T>, left: bool) {
    if left {
        linalg::solve_left(a, triangle, b);
    } else {
        linalg::solve_right(a, triangle, b);
    }
}

/// Whether all pivots are numbers of rows, counted from 1.
fn are_rows(pivots: &[i32], rows: usize) -> bool {
    pivots.iter().all(|pivot| *pivot >= 1 && *pivot as usize <= rows)
}
