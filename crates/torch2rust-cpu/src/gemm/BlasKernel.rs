// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/BlasKernel.cpp (missing: gemv<Half>, gemv<BFloat16>, gemv<complex>, dot_impl<Half>, dot_impl<BFloat16>, dot_impl<complex>, vdot_impl)

//! Matrix times vector and the inner product, with the interface of BLAS.

use super::{MatMut, MatRef, Numeric};
use torch2rust_c10::Result;

/// `y = alpha * op(A) * x + beta * y`, where the `m` by `n` matrix `A` is stored by columns that are
/// `lda` elements apart, and `trans` is `'T'` to use it transposed.
///
/// # Safety
/// The matrix and the vectors have the sizes that the arguments say, and nobody else uses `y`.
#[allow(clippy::too_many_arguments)] // The interface of BLAS.
pub unsafe fn gemv<T: Numeric>(
    trans: char,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    lda: usize,
    x: *const T,
    incx: usize,
    beta: T,
    y: *mut T,
    incy: usize,
) -> Result<()> {
    // SAFETY: passed on.
    unsafe {
        let a = MatRef::from_raw(a, m, n, 1, lda as isize);
        let a = if matches!(trans, 'T' | 't') { a.t() } else { a };
        let x = MatRef::from_raw(x, a.columns(), 1, incx as isize, 1);
        let y = MatMut::from_raw(y, a.rows(), 1, incy as isize, 1);
        super::gemm(alpha, a, x, beta, y)
    }
}

/// The sum of the products of `n` elements that are `incx` and `incy` apart.
///
/// # Safety
/// Both vectors have `n` elements.
pub unsafe fn dot_impl<T: Numeric>(
    n: usize,
    x: *const T,
    incx: usize,
    y: *const T,
    incy: usize,
) -> Result<T> {
    let mut sum = T::ZERO;
    // SAFETY: passed on. `sum` is one element.
    unsafe {
        let x = MatRef::from_raw(x, 1, n, 1, incx as isize);
        let y = MatRef::from_raw(y, n, 1, incy as isize, 1);
        super::gemm(T::ONE, x, y, T::ZERO, MatMut::from_raw(&mut sum, 1, 1, 1, 1))?;
    }
    Ok(sum)
}
