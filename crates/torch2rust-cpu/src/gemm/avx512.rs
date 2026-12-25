// SPDX-License-Identifier: BSD-3-Clause

//! Kernels with the 512-bit vectors of AVX-512.
//!
//! A tile has 8 rows and 3 vectors of columns. Its 24 sums, a row of `B` and a value of `A` fill 28 of
//! the 32 registers. The other kernels of the crate use 256-bit vectors on these processors as well,
//! because they wait for the memory more often than for the arithmetic.

use super::kernel::{self, Block, Kernel, Pack};
use super::simd::{self, Simd};
use super::tuning::{AVX512_F32, AVX512_F64};
use super::vector::{self, GROUP, VectorKernel};
use std::arch::x86_64::*;

const ROWS: usize = 8;
const VECTORS: usize = 3;

/// The functions of a vector are used only in the functions below, which are compiled for AVX-512 and
/// run where the processor has it. That is what the `SAFETY` comments refer to.
macro_rules! vectors {
    ($($V:ty, $T:ty, $lanes:literal, $Mask:ty, [$load:ident, $store:ident, $load_first:ident,
        $store_first:ident], [$set1:ident, $add:ident, $mul:ident, $fmadd:ident, $sum:ident];)*) => { $(
        // SAFETY: each access has the size that the trait says. A masked access does not touch the
        // memory of the other lanes.
        unsafe impl Simd for $V {
            type Element = $T;
            const LANES: usize = $lanes;

            #[inline(always)]
            unsafe fn load(from: *const $T) -> Self {
                // SAFETY: the caller vouches for the values.
                unsafe { $load(from) }
            }

            #[inline(always)]
            unsafe fn load_first(from: *const $T, count: usize) -> Self {
                // SAFETY: as above.
                unsafe { $load_first(<$Mask>::MAX >> ($lanes - count), from) }
            }

            #[inline(always)]
            unsafe fn store(self, to: *mut $T) {
                // SAFETY: as above.
                unsafe { $store(to, self) }
            }

            #[inline(always)]
            unsafe fn store_first(self, to: *mut $T, count: usize) {
                // SAFETY: as above.
                unsafe { $store_first(to, <$Mask>::MAX >> ($lanes - count), self) }
            }

            #[inline(always)]
            fn splat(value: $T) -> Self {
                // SAFETY: the processor has AVX-512.
                unsafe { $set1(value) }
            }

            #[inline(always)]
            fn add(self, other: Self) -> Self {
                // SAFETY: as above.
                unsafe { $add(self, other) }
            }

            #[inline(always)]
            fn mul(self, other: Self) -> Self {
                // SAFETY: as above.
                unsafe { $mul(self, other) }
            }

            #[inline(always)]
            fn add_product(self, a: Self, factor: $T) -> Self {
                // SAFETY: as above.
                unsafe { $fmadd(a, $set1(factor), self) }
            }

            #[inline(always)]
            fn add_vector_product(self, a: Self, b: Self) -> Self {
                // SAFETY: as above.
                unsafe { $fmadd(a, b, self) }
            }

            #[inline(always)]
            fn sum(self) -> $T {
                // SAFETY: as above.
                unsafe { $sum(self) }
            }
        }
    )* };
}

vectors! {
    __m512, f32, 16, __mmask16,
        [_mm512_loadu_ps, _mm512_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mask_storeu_ps],
        [_mm512_set1_ps, _mm512_add_ps, _mm512_mul_ps, _mm512_fmadd_ps, _mm512_reduce_add_ps];
    __m512d, f64, 8, __mmask8,
        [_mm512_loadu_pd, _mm512_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mask_storeu_pd],
        [_mm512_set1_pd, _mm512_add_pd, _mm512_mul_pd, _mm512_fmadd_pd, _mm512_reduce_add_pd];
}

/// # Safety
/// The processor has AVX-512, and the requirements of [`Block`] hold.
#[target_feature(enable = "avx512f")]
unsafe extern "C" fn block<S: Simd>(block: &Block<S::Element>) {
    // SAFETY: passed on.
    unsafe { simd::block::<S, ROWS, VECTORS>(block) }
}

/// # Safety
/// The processor has AVX-512, and the requirements of [`Pack`] hold.
#[target_feature(enable = "avx512f")]
unsafe fn pack_a<S: Simd>(pack: &Pack<S::Element>) {
    // SAFETY: passed on.
    unsafe { kernel::pack(pack, ROWS) }
}

/// # Safety
/// The processor has AVX-512, and the requirements of [`Pack`] hold.
#[target_feature(enable = "avx512f")]
unsafe fn pack_b<S: Simd>(pack: &Pack<S::Element>) {
    // SAFETY: passed on.
    unsafe { kernel::pack(pack, VECTORS * S::LANES) }
}

/// # Safety
/// The processor has AVX-512, and the requirements of [`VectorKernel::dot_rows`] hold.
#[target_feature(enable = "avx512f")]
unsafe fn dot_rows<S: Simd>(
    rows: usize,
    n: usize,
    a: *const S::Element,
    a_row: isize,
    x: *const S::Element,
) -> [S::Element; GROUP] {
    // SAFETY: passed on.
    unsafe { vector::dot_rows::<S>(rows, n, a, a_row, x) }
}

/// # Safety
/// The processor has AVX-512, and the requirements of [`VectorKernel::add_columns`] hold.
#[target_feature(enable = "avx512f")]
unsafe fn add_columns<S: Simd>(
    m: usize,
    a: *const S::Element,
    a_column: isize,
    factors: &[S::Element],
    y: *mut S::Element,
) {
    // SAFETY: passed on.
    unsafe { vector::add_columns::<S>(m, a, a_column, factors, y) }
}

const fn kernel<S: Simd>(tuning: super::tuning::Tuning) -> Kernel<S::Element> {
    Kernel {
        rows: ROWS,
        columns: VECTORS * S::LANES,
        vector: S::LANES,
        reads_any_rows: true,
        block: block::<S>,
        pack_a: pack_a::<S>,
        pack_b: pack_b::<S>,
        tuning,
    }
}

const fn vector_kernel<S: Simd>() -> VectorKernel<S::Element> {
    VectorKernel { dot_rows: dot_rows::<S>, add_columns: add_columns::<S> }
}

pub static KERNEL_F32: Kernel<f32> = kernel::<__m512>(AVX512_F32);
pub static KERNEL_F64: Kernel<f64> = kernel::<__m512d>(AVX512_F64);
pub static VECTOR_KERNEL_F32: VectorKernel<f32> = vector_kernel::<__m512>();
pub static VECTOR_KERNEL_F64: VectorKernel<f64> = vector_kernel::<__m512d>();
