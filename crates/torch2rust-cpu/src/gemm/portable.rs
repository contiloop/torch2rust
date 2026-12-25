// SPDX-License-Identifier: BSD-3-Clause

//! Kernels without special instructions. They run on every processor, and the compiler turns the
//! loops over the lanes into the vector instructions that every processor of the target has.

use super::Float;
use super::kernel::{self, Block, Kernel, Pack};
use super::simd::{self, Simd};
use super::tuning::PORTABLE;
use super::vector::{self, GROUP, VectorKernel};

const LANES: usize = 4;
const ROWS: usize = 4;
const VECTORS: usize = 2;

#[derive(Clone, Copy)]
struct Lanes<T>([T; LANES]);

// SAFETY: the loops access as many values as the trait says.
unsafe impl<T: Float> Simd for Lanes<T> {
    type Element = T;
    const LANES: usize = LANES;

    #[inline(always)]
    unsafe fn load(from: *const T) -> Self {
        // SAFETY: the caller vouches for `LANES` values, and an array is aligned like its elements.
        Lanes(unsafe { *from.cast() })
    }

    #[inline(always)]
    unsafe fn load_first(from: *const T, count: usize) -> Self {
        let mut lanes = [T::ZERO; LANES];
        for (i, lane) in lanes.iter_mut().enumerate().take(count) {
            // SAFETY: the caller vouches for `count` values.
            *lane = unsafe { *from.add(i) };
        }
        Lanes(lanes)
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut T) {
        // SAFETY: as in `load`.
        unsafe { *to.cast() = self.0 };
    }

    #[inline(always)]
    unsafe fn store_first(self, to: *mut T, count: usize) {
        for (i, lane) in self.0.into_iter().enumerate().take(count) {
            // SAFETY: as in `load_first`.
            unsafe { *to.add(i) = lane };
        }
    }

    #[inline(always)]
    fn splat(value: T) -> Self {
        Lanes([value; LANES])
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Lanes(std::array::from_fn(|i| self.0[i] + other.0[i]))
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Lanes(std::array::from_fn(|i| self.0[i] * other.0[i]))
    }

    #[inline(always)]
    fn add_product(self, a: Self, factor: T) -> Self {
        // Not fused: without a special instruction that is a slow function call.
        Lanes(std::array::from_fn(|i| self.0[i] + a.0[i] * factor))
    }

    #[inline(always)]
    fn add_vector_product(self, a: Self, b: Self) -> Self {
        Lanes(std::array::from_fn(|i| self.0[i] + a.0[i] * b.0[i]))
    }

    #[inline(always)]
    fn sum(self) -> T {
        self.0.into_iter().fold(T::ZERO, |sum, lane| sum + lane)
    }
}

/// # Safety
/// The requirements of [`Block`] hold.
unsafe extern "C" fn block<T: Float>(block: &Block<T>) {
    // SAFETY: passed on.
    unsafe { simd::block::<Lanes<T>, ROWS, VECTORS>(block) }
}

/// # Safety
/// The requirements of [`Pack`] hold.
unsafe fn pack_a<T: Float>(pack: &Pack<T>) {
    // SAFETY: passed on.
    unsafe { kernel::pack(pack, ROWS) }
}

/// # Safety
/// The requirements of [`Pack`] hold.
unsafe fn pack_b<T: Float>(pack: &Pack<T>) {
    // SAFETY: passed on.
    unsafe { kernel::pack(pack, VECTORS * LANES) }
}

pub const fn kernel<T: Float>() -> Kernel<T> {
    Kernel {
        rows: ROWS,
        columns: VECTORS * LANES,
        vector: LANES,
        reads_any_rows: true,
        block: block::<T>,
        pack_a: pack_a::<T>,
        pack_b: pack_b::<T>,
        tuning: PORTABLE,
    }
}

/// # Safety
/// The requirements of [`VectorKernel::dot_rows`] hold.
unsafe fn dot_rows<T: Float>(
    rows: usize,
    n: usize,
    a: *const T,
    a_row: isize,
    x: *const T,
) -> [T; GROUP] {
    // SAFETY: passed on.
    unsafe { vector::dot_rows::<Lanes<T>>(rows, n, a, a_row, x) }
}

/// # Safety
/// The requirements of [`VectorKernel::add_columns`] hold.
unsafe fn add_columns<T: Float>(m: usize, a: *const T, a_column: isize, factors: &[T], y: *mut T) {
    // SAFETY: passed on.
    unsafe { vector::add_columns::<Lanes<T>>(m, a, a_column, factors, y) }
}

pub const fn vector_kernel<T: Float>() -> VectorKernel<T> {
    VectorKernel { dot_rows: dot_rows::<T>, add_columns: add_columns::<T> }
}
