// SPDX-License-Identifier: BSD-3-Clause

//! Kernels with the 256-bit vectors of AVX2 and fused products.
//!
//! A tile has 6 rows and 2 vectors of columns. Its 12 sums, a row of `B` and a value of `A` fill 15 of
//! the 16 registers, and 12 sums are enough for two products per cycle that take five or six each.

use super::Float;
use super::kernel::{self, Block, Kernel, Pack};
use super::simd::{self, Simd};
use super::tuning::{AVX2_F32, AVX2_F64};
use super::vector::{self, GROUP, VectorKernel};
use crate::native::cpu::vec::{Avx2, Real, Vectorized};

const ROWS: usize = 6;
const VECTORS: usize = 2;

/// The vectors that the other kernels use. Only the functions below, which are compiled for AVX2 and
/// FMA, may make one.
#[derive(Clone, Copy)]
struct Wide<V>(V);

type Vector<T> = Wide<<T as Real>::Vec<Avx2>>;

// SAFETY: each access of `Vectorized` has the size that the trait says.
unsafe impl<T: Float + Real, V: Vectorized<Element = T>> Simd for Wide<V> {
    type Element = T;
    const LANES: usize = V::SIZE;

    #[inline(always)]
    unsafe fn load(from: *const T) -> Self {
        // SAFETY: passed on.
        Wide(unsafe { V::loadu(from) })
    }

    #[inline(always)]
    unsafe fn load_first(from: *const T, count: usize) -> Self {
        // SAFETY: passed on.
        Wide(unsafe { V::loadu_first(from, count) })
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut T) {
        // SAFETY: passed on.
        unsafe { self.0.storeu(to) }
    }

    #[inline(always)]
    unsafe fn store_first(self, to: *mut T, count: usize) {
        // SAFETY: passed on.
        unsafe { self.0.storeu_first(to, count) }
    }

    #[inline(always)]
    fn splat(value: T) -> Self {
        Wide(V::splat(value))
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Wide(self.0 + other.0)
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Wide(self.0 * other.0)
    }

    #[inline(always)]
    fn add_product(self, a: Self, factor: T) -> Self {
        Wide(a.0.mul_add(V::splat(factor), self.0))
    }

    #[inline(always)]
    fn add_vector_product(self, a: Self, b: Self) -> Self {
        Wide(a.0.mul_add(b.0, self.0))
    }

    #[inline(always)]
    fn sum(self) -> T {
        self.0.reduce(|a, b| a + b)
    }
}

/// # Safety
/// The processor has AVX2 and FMA, and the requirements of [`Block`] hold.
#[target_feature(enable = "avx2,fma")]
unsafe extern "C" fn block<T: Float + Real>(block: &Block<T>) {
    // SAFETY: passed on.
    unsafe { simd::block::<Vector<T>, ROWS, VECTORS>(block) }
}

/// # Safety
/// The processor has AVX2, and the requirements of [`Pack`] hold.
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_a<T: Float>(pack: &Pack<T>) {
    // SAFETY: passed on.
    unsafe { kernel::pack(pack, ROWS) }
}

/// # Safety
/// The processor has AVX2, and the requirements of [`Pack`] hold.
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_b<T: Float + Real>(pack: &Pack<T>) {
    // SAFETY: passed on.
    unsafe { kernel::pack(pack, VECTORS * Vector::<T>::LANES) }
}

/// # Safety
/// The processor has AVX2 and FMA, and the requirements of [`VectorKernel::dot_rows`] hold.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_rows<T: Float + Real>(
    rows: usize,
    n: usize,
    a: *const T,
    a_row: isize,
    x: *const T,
) -> [T; GROUP] {
    // SAFETY: passed on.
    unsafe { vector::dot_rows::<Vector<T>>(rows, n, a, a_row, x) }
}

/// # Safety
/// The processor has AVX2 and FMA, and the requirements of [`VectorKernel::add_columns`] hold.
#[target_feature(enable = "avx2,fma")]
unsafe fn add_columns<T: Float + Real>(
    m: usize,
    a: *const T,
    a_column: isize,
    factors: &[T],
    y: *mut T,
) {
    // SAFETY: passed on.
    unsafe { vector::add_columns::<Vector<T>>(m, a, a_column, factors, y) }
}

const fn kernel<T: Float + Real>(tuning: super::tuning::Tuning) -> Kernel<T> {
    Kernel {
        rows: ROWS,
        columns: VECTORS * Vector::<T>::LANES,
        vector: Vector::<T>::LANES,
        reads_any_rows: true,
        block: block::<T>,
        pack_a: pack_a::<T>,
        pack_b: pack_b::<T>,
        tuning,
    }
}

const fn vector_kernel<T: Float + Real>() -> VectorKernel<T> {
    VectorKernel { dot_rows: dot_rows::<T>, add_columns: add_columns::<T> }
}

pub static KERNEL_F32: Kernel<f32> = kernel(AVX2_F32);
pub static KERNEL_F64: Kernel<f64> = kernel(AVX2_F64);
pub static VECTOR_KERNEL_F32: VectorKernel<f32> = vector_kernel();
pub static VECTOR_KERNEL_F64: VectorKernel<f64> = vector_kernel();
