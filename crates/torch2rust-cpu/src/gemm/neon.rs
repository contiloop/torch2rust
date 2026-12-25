// SPDX-License-Identifier: BSD-3-Clause

//! Kernels with the 128-bit vectors of 64-bit Arm.
//!
//! A tile has 8 rows and 3 vectors of columns. Its 24 sums, a row of `B` and a value of `A` fill
//! 28 of the 32 registers, and there are more sums than the 16 products that an M4 can have in
//! flight, so none waits for another.
//!
//! `load_factor` is written in assembly, because the compiler would otherwise load and spread the
//! value with one `ld1r`. That instruction occupies an arithmetic unit, which cost a quarter of the
//! speed. Multiplying with a lane of a register does not.

use super::kernel::{self, Block, Kernel, Pack};
use super::simd::{self, Simd};
use super::tuning::{NEON_F32, NEON_F64};
use super::vector::{self, GROUP, VectorKernel};
use std::arch::aarch64::*;

const ROWS: usize = 8;
const VECTORS: usize = 3;

// SAFETY: each access has the size that the trait says. NEON belongs to every processor of this
// target.
unsafe impl Simd for float32x4_t {
    type Element = f32;
    const LANES: usize = 4;

    #[inline(always)]
    unsafe fn load(from: *const f32) -> Self {
        // SAFETY: the caller vouches for four values.
        unsafe { vld1q_f32(from) }
    }

    #[inline(always)]
    unsafe fn load_first(from: *const f32, count: usize) -> Self {
        // SAFETY: each arm reads the values below `count`, for which the caller vouches.
        unsafe {
            match count {
                1 => vsetq_lane_f32::<0>(*from, vdupq_n_f32(0.0)),
                2 => vcombine_f32(vld1_f32(from), vdup_n_f32(0.0)),
                3 => {
                    vld1q_lane_f32::<2>(from.add(2), vcombine_f32(vld1_f32(from), vdup_n_f32(0.0)))
                }
                _ => vld1q_f32(from),
            }
        }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f32) {
        // SAFETY: the caller vouches for four values.
        unsafe { vst1q_f32(to, self) }
    }

    #[inline(always)]
    unsafe fn store_first(self, to: *mut f32, count: usize) {
        // SAFETY: each arm writes the values below `count`, for which the caller vouches.
        unsafe {
            match count {
                1 => vst1q_lane_f32::<0>(to, self),
                2 => vst1_f32(to, vget_low_f32(self)),
                3 => {
                    vst1_f32(to, vget_low_f32(self));
                    vst1q_lane_f32::<2>(to.add(2), self);
                }
                _ => vst1q_f32(to, self),
            }
        }
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        // SAFETY: NEON is available.
        unsafe { vdupq_n_f32(value) }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        // SAFETY: NEON is available.
        unsafe { vaddq_f32(self, other) }
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        // SAFETY: NEON is available.
        unsafe { vmulq_f32(self, other) }
    }

    #[inline(always)]
    unsafe fn load_factor(from: *const f32) -> f32 {
        let factor: f32;
        // SAFETY: the caller vouches for the value, and the instruction only reads it.
        unsafe {
            std::arch::asm!(
                "ldr {factor:s}, [{from}]",
                factor = lateout(vreg) factor,
                from = in(reg) from,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
        factor
    }

    #[inline(always)]
    fn add_product(self, a: Self, factor: f32) -> Self {
        // SAFETY: NEON is available.
        unsafe { vfmaq_n_f32(self, a, factor) }
    }

    #[inline(always)]
    fn add_vector_product(self, a: Self, b: Self) -> Self {
        // SAFETY: NEON is available.
        unsafe { vfmaq_f32(self, a, b) }
    }

    #[inline(always)]
    fn sum(self) -> f32 {
        // SAFETY: NEON is available.
        unsafe { vaddvq_f32(self) }
    }
}

// SAFETY: as above.
unsafe impl Simd for float64x2_t {
    type Element = f64;
    const LANES: usize = 2;

    #[inline(always)]
    unsafe fn load(from: *const f64) -> Self {
        // SAFETY: the caller vouches for two values.
        unsafe { vld1q_f64(from) }
    }

    #[inline(always)]
    unsafe fn load_first(from: *const f64, count: usize) -> Self {
        // SAFETY: each arm reads the values below `count`, for which the caller vouches.
        unsafe {
            match count {
                1 => vsetq_lane_f64::<0>(*from, vdupq_n_f64(0.0)),
                _ => vld1q_f64(from),
            }
        }
    }

    #[inline(always)]
    unsafe fn store(self, to: *mut f64) {
        // SAFETY: the caller vouches for two values.
        unsafe { vst1q_f64(to, self) }
    }

    #[inline(always)]
    unsafe fn store_first(self, to: *mut f64, count: usize) {
        // SAFETY: each arm writes the values below `count`, for which the caller vouches.
        unsafe {
            match count {
                1 => vst1q_lane_f64::<0>(to, self),
                _ => vst1q_f64(to, self),
            }
        }
    }

    #[inline(always)]
    fn splat(value: f64) -> Self {
        // SAFETY: NEON is available.
        unsafe { vdupq_n_f64(value) }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        // SAFETY: NEON is available.
        unsafe { vaddq_f64(self, other) }
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        // SAFETY: NEON is available.
        unsafe { vmulq_f64(self, other) }
    }

    #[inline(always)]
    unsafe fn load_factor(from: *const f64) -> f64 {
        let factor: f64;
        // SAFETY: the caller vouches for the value, and the instruction only reads it.
        unsafe {
            std::arch::asm!(
                "ldr {factor:d}, [{from}]",
                factor = lateout(vreg) factor,
                from = in(reg) from,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
        factor
    }

    #[inline(always)]
    fn add_product(self, a: Self, factor: f64) -> Self {
        // SAFETY: NEON is available.
        unsafe { vfmaq_n_f64(self, a, factor) }
    }

    #[inline(always)]
    fn add_vector_product(self, a: Self, b: Self) -> Self {
        // SAFETY: NEON is available.
        unsafe { vfmaq_f64(self, a, b) }
    }

    #[inline(always)]
    fn sum(self) -> f64 {
        // SAFETY: NEON is available.
        unsafe { vaddvq_f64(self) }
    }
}

macro_rules! neon_kernel {
    ($name:ident, $vector_name:ident, $module:ident, $ty:ty, $vector:ty, $tuning:expr) => {
        mod $module {
            use super::*;

            /// # Safety
            /// The requirements of [`Block`] hold.
            pub unsafe extern "C" fn block(block: &Block<$ty>) {
                // SAFETY: passed on.
                unsafe { simd::block::<$vector, ROWS, VECTORS>(block) }
            }

            /// # Safety
            /// The requirements of [`VectorKernel::dot_rows`] hold.
            pub unsafe fn dot_rows(
                rows: usize,
                n: usize,
                a: *const $ty,
                a_row: isize,
                x: *const $ty,
            ) -> [$ty; GROUP] {
                // SAFETY: passed on.
                unsafe { vector::dot_rows::<$vector>(rows, n, a, a_row, x) }
            }

            /// # Safety
            /// The requirements of [`VectorKernel::add_columns`] hold.
            pub unsafe fn add_columns(
                m: usize,
                a: *const $ty,
                a_column: isize,
                factors: &[$ty],
                y: *mut $ty,
            ) {
                // SAFETY: passed on.
                unsafe { vector::add_columns::<$vector>(m, a, a_column, factors, y) }
            }

            /// # Safety
            /// The requirements of [`Pack`] hold.
            pub unsafe fn pack_a(pack: &Pack<$ty>) {
                // SAFETY: passed on.
                unsafe { kernel::pack(pack, ROWS) }
            }

            /// # Safety
            /// The requirements of [`Pack`] hold.
            pub unsafe fn pack_b(pack: &Pack<$ty>) {
                // SAFETY: passed on.
                unsafe { kernel::pack(pack, VECTORS * <$vector>::LANES) }
            }
        }

        pub static $name: Kernel<$ty> = Kernel {
            rows: ROWS,
            columns: VECTORS * <$vector>::LANES,
            vector: <$vector>::LANES,
            reads_any_rows: true,
            block: $module::block,
            pack_a: $module::pack_a,
            pack_b: $module::pack_b,
            tuning: $tuning,
        };

        pub static $vector_name: VectorKernel<$ty> =
            VectorKernel { dot_rows: $module::dot_rows, add_columns: $module::add_columns };
    };
}

neon_kernel!(KERNEL_F32, VECTOR_KERNEL_F32, kernels_f32, f32, float32x4_t, NEON_F32);
neon_kernel!(KERNEL_F64, VECTOR_KERNEL_F64, kernels_f64, f64, float64x2_t, NEON_F64);
