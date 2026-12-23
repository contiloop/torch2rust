// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/CPUBlas.h (missing: gemm<Half>, gemm<BFloat16>, gemm<complex>, gemm_batched, brgemm, brgemm_release, pack, could_pack)
//   partial aten/src/ATen/native/CPUBlas.cpp (missing: gemm<Half>, gemm<BFloat16>, gemm<complex>, gemm_batched, Brgemm, Pack)
//   partial aten/src/ATen/native/cpu/BlasKernel.cpp (missing: gemm_core_<Half>, gemm_core_<BFloat16>, gemm_core_<complex>, cpublas_gemm_no_downcast_impl, axpy<bool>)
//   merged  aten/src/ATen/native/TransposeType.h

//! The interface of BLAS, with matrices stored by columns, and the loops for integers.
//!
//! The original passes `f32` and `f64` to a BLAS library. Here they go to the kernels of this
//! crate. Integers use plain loops as in the original, except that the threads share the rows.

use super::driver::rows_per_thread;
use super::{BatchMut, BatchRef, MatMut, MatRef, Numeric};
use crate::engine::parallel_for;
use std::num::Wrapping;
use std::ops::{Add, Mul};
use torch2rust_c10::Result;

/// Whether a matrix is used as it is or transposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransposeType {
    NoTranspose,
    Transpose,
    /// Transposed and conjugated, which is the same for real numbers.
    ConjTranspose,
}

/// A matrix by columns, `ld` elements apart, seen through `trans` with this size.
///
/// # Safety
/// All its elements can be read during `'a`.
unsafe fn view<'a, T>(
    trans: TransposeType,
    (rows, columns): (usize, usize),
    data: *const T,
    ld: usize,
) -> MatRef<'a, T> {
    let ld = ld as isize;
    let (row_stride, column_stride) = match trans {
        TransposeType::NoTranspose => (1, ld),
        TransposeType::Transpose | TransposeType::ConjTranspose => (ld, 1),
    };
    // SAFETY: passed on.
    unsafe { MatRef::from_raw(data, rows, columns, row_stride, column_stride) }
}

/// `C = alpha * op(A) * op(B) + beta * C` with an `m` by `n` matrix `C` and an inner size of `k`.
///
/// # Safety
/// The matrices have the sizes that the arguments say. `A` and `B` can be read, `C` can be written,
/// nobody else uses `C`, and `C` overlaps neither `A` nor `B`.
#[allow(clippy::too_many_arguments)] // The interface of BLAS.
pub unsafe fn gemm<T: Numeric>(
    transa: TransposeType,
    transb: TransposeType,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: *const T,
    lda: usize,
    b: *const T,
    ldb: usize,
    beta: T,
    c: *mut T,
    ldc: usize,
) -> Result<()> {
    // SAFETY: passed on.
    unsafe {
        let a = view(transa, (m, k), a, lda);
        let b = view(transb, (k, n), b, ldb);
        super::gemm(alpha, a, b, beta, MatMut::from_raw(c, m, n, 1, ldc as isize))
    }
}

/// [`gemm`] for `batch_size` products, whose matrices are the batch strides apart.
///
/// # Safety
/// As for [`gemm`], for each product. The results do not overlap.
#[allow(clippy::too_many_arguments)] // The interface of the original.
pub unsafe fn gemm_batched_with_stride<T: Numeric>(
    transa: TransposeType,
    transb: TransposeType,
    batch_size: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: *const T,
    lda: usize,
    batch_stride_a: usize,
    b: *const T,
    ldb: usize,
    batch_stride_b: usize,
    beta: T,
    c: *mut T,
    ldc: usize,
    batch_stride_c: usize,
) -> Result<()> {
    // SAFETY: passed on.
    unsafe {
        let a = view(transa, (m, k), a, lda);
        let b = view(transb, (k, n), b, ldb);
        let c = MatMut::from_raw(c, m, n, 1, ldc as isize);
        super::bmm(
            alpha,
            BatchRef::from_raw(a, batch_size, batch_stride_a as isize),
            BatchRef::from_raw(b, batch_size, batch_stride_b as isize),
            beta,
            BatchMut::from_raw(c, batch_size, batch_stride_c as isize),
        )
    }
}

/// `y += a * x` for `n` elements that are `incx` and `incy` apart. Integers wrap.
///
/// # Safety
/// Both vectors have `n` elements, and nobody else uses those of `y`.
pub unsafe fn axpy<T: Numeric>(n: usize, a: T, x: *const T, incx: usize, y: *mut T, incy: usize) {
    if incx == 1 && incy == 1 {
        // A separate loop, which the compiler turns into vector instructions.
        for i in 0..n {
            // SAFETY: the caller vouches for `n` elements.
            unsafe { *y.add(i) = (*y.add(i)).plus(a.times(*x.add(i))) };
        }
        return;
    }
    for i in 0..n {
        // SAFETY: as above.
        unsafe {
            let y = y.add(i * incy);
            *y = (*y).plus(a.times(*x.add(i * incx)));
        }
    }
}

/// `y = x` for `n` elements that are `incx` and `incy` apart.
///
/// # Safety
/// As for [`axpy`], and the vectors do not overlap.
pub unsafe fn copy<T: Copy>(n: usize, x: *const T, incx: usize, y: *mut T, incy: usize) {
    if incx == 1 && incy == 1 {
        // SAFETY: the caller vouches for `n` elements that do not overlap.
        return unsafe { std::ptr::copy_nonoverlapping(x, y, n) };
    }
    for i in 0..n {
        // SAFETY: as above.
        unsafe { *y.add(i * incy) = *x.add(i * incx) };
    }
}

/// The matrix product for integers, which wrap on overflow as in the original.
pub(super) fn gemm_core_<T>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    mut c: MatMut<'_, T>,
) where
    T: Copy + PartialEq + Send + Sync,
    Wrapping<T>: Add<Output = Wrapping<T>> + Mul<Output = Wrapping<T>> + Default + Copy,
{
    if c.column_stride() != 1 && c.row_stride() == 1 {
        return gemm_core_(alpha, b.t(), a.t(), beta, c.t());
    }
    let (m, n, k) = (c.rows(), c.columns(), a.columns());
    let zero = Wrapping::<T>::default().0;
    let k = if alpha == zero { 0 } else { k };
    let is_contiguous = c.column_stride() == 1 && b.column_stride() == 1;
    let strides = (c.row_stride(), c.column_stride());
    let first = super::vector::VectorMut { data: c.as_mut_ptr(), stride: strides.0 };
    parallel_for(0..m, rows_per_thread(n.saturating_mul(k.max(1))), |rows| {
        for i in rows {
            // SAFETY: the row belongs to this thread, and all indices lie in the matrices.
            unsafe {
                let row = first.at(i);
                let c = |j: usize| row.offset(j as isize * strides.1);
                for j in 0..n {
                    *c(j) = if beta == zero { zero } else { (Wrapping(beta) * Wrapping(*c(j))).0 };
                }
                for l in 0..k {
                    let a_row = a.as_ptr().offset(i as isize * a.row_stride());
                    let value =
                        Wrapping(alpha) * Wrapping(*a_row.offset(l as isize * a.column_stride()));
                    let b_row = b.as_ptr().offset(l as isize * b.row_stride());
                    if is_contiguous {
                        for j in 0..n {
                            let sum = Wrapping(*row.add(j)) + value * Wrapping(*b_row.add(j));
                            *row.add(j) = sum.0;
                        }
                    } else {
                        for j in 0..n {
                            let b = Wrapping(*b_row.offset(j as isize * b.column_stride()));
                            *c(j) = (Wrapping(*c(j)) + value * b).0;
                        }
                    }
                }
            }
        }
    });
}
