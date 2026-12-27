// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/cpu/vec/vec128/vec128.h (missing: masks, casts between types)
//   merged  aten/src/ATen/cpu/vec/vec128/vec128_float_neon.h
//   merged  aten/src/ATen/cpu/vec/vec128/vec128_double_neon.h

//! The 128-bit vectors that every 64-bit Arm processor has.
//!
//! The original calls SLEEF for elementary functions. Those of [`super::elementary`] replace
//! it. Integers have no vectors here, because the compiler does well with simple loops over them.

use super::vec_base::{Bits, Isa, Vectorized};
use std::arch::aarch64::*;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

#[derive(Clone, Copy)]
pub struct Neon;

impl Isa for Neon {
    type F32 = F32x4;
    type F64 = F64x2;
    type LongF32 = F32x4;
    type LongF64 = F64x2;
}

#[derive(Debug, Clone, Copy)]
pub struct F32x4(float32x4_t);
#[derive(Debug, Clone, Copy)]
pub struct F64x2(float64x2_t);
#[derive(Debug, Clone, Copy)]
pub struct U32x4(uint32x4_t);
#[derive(Debug, Clone, Copy)]
pub struct U64x2(uint64x2_t);

/// Defines functions that each consist of one instruction on registers.
macro_rules! instructions {
    ($($trait:ident for $V:ident { $($name:ident($self:ident $(, $arg:ident)*) => $value:expr;)* })*) => { $(
        impl $trait for $V {
            type Output = $V;
            $(
                #[inline(always)]
                fn $name($self $(, $arg: $V)*) -> $V {
                    // SAFETY: every processor of this target has NEON.
                    $V(unsafe { $value })
                }
            )*
        }
    )* };
}

instructions! {
    Add for F32x4 { add(self, other) => vaddq_f32(self.0, other.0); }
    Sub for F32x4 { sub(self, other) => vsubq_f32(self.0, other.0); }
    Mul for F32x4 { mul(self, other) => vmulq_f32(self.0, other.0); }
    Div for F32x4 { div(self, other) => vdivq_f32(self.0, other.0); }
    Neg for F32x4 { neg(self) => vnegq_f32(self.0); }
    Add for F64x2 { add(self, other) => vaddq_f64(self.0, other.0); }
    Sub for F64x2 { sub(self, other) => vsubq_f64(self.0, other.0); }
    Mul for F64x2 { mul(self, other) => vmulq_f64(self.0, other.0); }
    Div for F64x2 { div(self, other) => vdivq_f64(self.0, other.0); }
    Neg for F64x2 { neg(self) => vnegq_f64(self.0); }
    Add for U32x4 { add(self, other) => vaddq_u32(self.0, other.0); }
    Sub for U32x4 { sub(self, other) => vsubq_u32(self.0, other.0); }
    BitAnd for U32x4 { bitand(self, other) => vandq_u32(self.0, other.0); }
    BitOr for U32x4 { bitor(self, other) => vorrq_u32(self.0, other.0); }
    BitXor for U32x4 { bitxor(self, other) => veorq_u32(self.0, other.0); }
    Not for U32x4 { not(self) => vmvnq_u32(self.0); }
    Add for U64x2 { add(self, other) => vaddq_u64(self.0, other.0); }
    Sub for U64x2 { sub(self, other) => vsubq_u64(self.0, other.0); }
    BitAnd for U64x2 { bitand(self, other) => vandq_u64(self.0, other.0); }
    BitOr for U64x2 { bitor(self, other) => vorrq_u64(self.0, other.0); }
    BitXor for U64x2 { bitxor(self, other) => veorq_u64(self.0, other.0); }
    Not for U64x2 {
        not(self) => vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(self.0)));
    }
}

macro_rules! bits {
    ($($V:ident, $Lane:ty, $dup:ident, $shl:ident, $shr:ident;)*) => { $(
        impl Bits for $V {
            type Lane = $Lane;

            #[inline(always)]
            fn splat(value: $Lane) -> $V {
                // SAFETY: every processor of this target has NEON.
                $V(unsafe { $dup(value) })
            }
            #[inline(always)]
            fn shl<const N: i32>(self) -> $V {
                // SAFETY: as above.
                $V(unsafe { $shl::<N>(self.0) })
            }
            #[inline(always)]
            fn shr<const N: i32>(self) -> $V {
                // SAFETY: as above.
                $V(unsafe { $shr::<N>(self.0) })
            }
        }
    )* };
}

bits! {
    U32x4, u32, vdupq_n_u32, vshlq_n_u32, vshrq_n_u32;
    U64x2, u64, vdupq_n_u64, vshlq_n_u64, vshrq_n_u64;
}

/// Defines functions of `Vectorized` that take and return registers.
macro_rules! registers {
    ($($name:ident($self:ident $(, $arg:ident)*) -> $Out:ident => $value:expr;)*) => { $(
        #[inline(always)]
        fn $name($self $(, $arg: Self)*) -> $Out {
            // SAFETY: every processor of this target has NEON.
            $Out(unsafe { $value })
        }
    )* };
}

// SAFETY: each access has the size that the trait says.
unsafe impl Vectorized for F32x4 {
    type Element = f32;
    type Bits = U32x4;
    type Double = F64x2;

    const SIZE: usize = 4;

    #[inline(always)]
    unsafe fn loadu(from: *const f32) -> Self {
        // SAFETY: the caller vouches for four numbers.
        F32x4(unsafe { vld1q_f32(from) })
    }
    #[inline(always)]
    unsafe fn loadu_first(from: *const f32, count: usize) -> Self {
        // SAFETY: each arm reads the numbers below `count`, for which the caller vouches.
        F32x4(unsafe {
            let zero = vdup_n_f32(0.0);
            match count {
                1 => vcombine_f32(vld1_lane_f32::<0>(from, zero), zero),
                2 => vcombine_f32(vld1_f32(from), zero),
                3 => vcombine_f32(vld1_f32(from), vld1_lane_f32::<0>(from.add(2), zero)),
                _ => vld1q_f32(from),
            }
        })
    }
    #[inline(always)]
    unsafe fn storeu(self, to: *mut f32) {
        // SAFETY: the caller vouches for four numbers.
        unsafe { vst1q_f32(to, self.0) }
    }
    #[inline(always)]
    unsafe fn storeu_first(self, to: *mut f32, count: usize) {
        // SAFETY: each arm writes the numbers below `count`, for which the caller vouches.
        unsafe {
            match count {
                1 => vst1q_lane_f32::<0>(to, self.0),
                2 => vst1_f32(to, vget_low_f32(self.0)),
                3 => {
                    vst1_f32(to, vget_low_f32(self.0));
                    vst1q_lane_f32::<2>(to.add(2), self.0);
                }
                _ => vst1q_f32(to, self.0),
            }
        }
    }
    #[inline(always)]
    fn splat(value: f32) -> Self {
        // SAFETY: every processor of this target has NEON.
        F32x4(unsafe { vdupq_n_f32(value) })
    }

    registers! {
        mul_add(self, a, b) -> F32x4 => vfmaq_f32(b.0, self.0, a.0);
        neg_mul_add(self, a, b) -> F32x4 => vfmsq_f32(b.0, self.0, a.0);
        sqrt(self) -> F32x4 => vsqrtq_f32(self.0);
        maximum(self, other) -> F32x4 => vmaxq_f32(self.0, other.0);
        minimum(self, other) -> F32x4 => vminq_f32(self.0, other.0);
        round(self) -> F32x4 => vrndnq_f32(self.0);
        floor(self) -> F32x4 => vrndmq_f32(self.0);
        ceil(self) -> F32x4 => vrndpq_f32(self.0);
        trunc(self) -> F32x4 => vrndq_f32(self.0);
        eq(self, other) -> U32x4 => vceqq_f32(self.0, other.0);
        lt(self, other) -> U32x4 => vcltq_f32(self.0, other.0);
        le(self, other) -> U32x4 => vcleq_f32(self.0, other.0);
        to_bits(self) -> U32x4 => vreinterpretq_u32_f32(self.0);
        abs(self) -> F32x4 => vabsq_f32(self.0);
    }

    #[inline(always)]
    fn from_bits(bits: U32x4) -> Self {
        // SAFETY: every processor of this target has NEON.
        F32x4(unsafe { vreinterpretq_f32_u32(bits.0) })
    }
    #[inline(always)]
    fn select(mask: U32x4, if_true: Self, if_false: Self) -> Self {
        // SAFETY: as above.
        F32x4(unsafe { vbslq_f32(mask.0, if_true.0, if_false.0) })
    }
    #[inline(always)]
    fn any(mask: U32x4) -> bool {
        // SAFETY: as above.
        unsafe { vmaxvq_u32(mask.0) != 0 }
    }
    #[inline(always)]
    fn deinterleave2(a: Self, b: Self) -> [Self; 2] {
        // SAFETY: as above.
        unsafe { [F32x4(vuzp1q_f32(a.0, b.0)), F32x4(vuzp2q_f32(a.0, b.0))] }
    }
    #[inline(always)]
    fn interleave2(a: Self, b: Self) -> [Self; 2] {
        // SAFETY: as above.
        unsafe { [F32x4(vzip1q_f32(a.0, b.0)), F32x4(vzip2q_f32(a.0, b.0))] }
    }
    #[inline(always)]
    fn flip(self) -> Self {
        // SAFETY: as above.
        unsafe {
            let pairs = vrev64q_f32(self.0);
            F32x4(vextq_f32::<2>(pairs, pairs))
        }
    }
    #[inline(always)]
    fn widen(self) -> [F64x2; 2] {
        // SAFETY: as above.
        unsafe { [F64x2(vcvt_f64_f32(vget_low_f32(self.0))), F64x2(vcvt_high_f64_f32(self.0))] }
    }
    #[inline(always)]
    fn narrow([low, high]: [F64x2; 2]) -> Self {
        // SAFETY: as above.
        F32x4(unsafe { vcvt_high_f32_f64(vcvt_f32_f64(low.0), high.0) })
    }
}

// SAFETY: each access has the size that the trait says.
unsafe impl Vectorized for F64x2 {
    type Element = f64;
    type Bits = U64x2;
    type Double = F64x2;

    const SIZE: usize = 2;

    #[inline(always)]
    unsafe fn loadu(from: *const f64) -> Self {
        // SAFETY: the caller vouches for two numbers.
        F64x2(unsafe { vld1q_f64(from) })
    }
    #[inline(always)]
    unsafe fn loadu_first(from: *const f64, count: usize) -> Self {
        // SAFETY: with a count of 1, only one number is read.
        F64x2(unsafe {
            if count == 1 { vcombine_f64(vld1_f64(from), vdup_n_f64(0.0)) } else { vld1q_f64(from) }
        })
    }
    #[inline(always)]
    unsafe fn storeu(self, to: *mut f64) {
        // SAFETY: the caller vouches for two numbers.
        unsafe { vst1q_f64(to, self.0) }
    }
    #[inline(always)]
    unsafe fn storeu_first(self, to: *mut f64, count: usize) {
        // SAFETY: with a count of 1, only one number is written.
        unsafe {
            if count == 1 {
                vst1_f64(to, vget_low_f64(self.0));
            } else {
                vst1q_f64(to, self.0);
            }
        }
    }
    #[inline(always)]
    fn splat(value: f64) -> Self {
        // SAFETY: every processor of this target has NEON.
        F64x2(unsafe { vdupq_n_f64(value) })
    }

    registers! {
        mul_add(self, a, b) -> F64x2 => vfmaq_f64(b.0, self.0, a.0);
        neg_mul_add(self, a, b) -> F64x2 => vfmsq_f64(b.0, self.0, a.0);
        sqrt(self) -> F64x2 => vsqrtq_f64(self.0);
        maximum(self, other) -> F64x2 => vmaxq_f64(self.0, other.0);
        minimum(self, other) -> F64x2 => vminq_f64(self.0, other.0);
        round(self) -> F64x2 => vrndnq_f64(self.0);
        floor(self) -> F64x2 => vrndmq_f64(self.0);
        ceil(self) -> F64x2 => vrndpq_f64(self.0);
        trunc(self) -> F64x2 => vrndq_f64(self.0);
        eq(self, other) -> U64x2 => vceqq_f64(self.0, other.0);
        lt(self, other) -> U64x2 => vcltq_f64(self.0, other.0);
        le(self, other) -> U64x2 => vcleq_f64(self.0, other.0);
        to_bits(self) -> U64x2 => vreinterpretq_u64_f64(self.0);
        abs(self) -> F64x2 => vabsq_f64(self.0);
    }

    #[inline(always)]
    fn from_bits(bits: U64x2) -> Self {
        // SAFETY: every processor of this target has NEON.
        F64x2(unsafe { vreinterpretq_f64_u64(bits.0) })
    }
    #[inline(always)]
    fn select(mask: U64x2, if_true: Self, if_false: Self) -> Self {
        // SAFETY: as above.
        F64x2(unsafe { vbslq_f64(mask.0, if_true.0, if_false.0) })
    }
    #[inline(always)]
    fn any(mask: U64x2) -> bool {
        // SAFETY: as above.
        unsafe { vmaxvq_u32(vreinterpretq_u32_u64(mask.0)) != 0 }
    }
    #[inline(always)]
    fn deinterleave2(a: Self, b: Self) -> [Self; 2] {
        // SAFETY: as above.
        unsafe { [F64x2(vuzp1q_f64(a.0, b.0)), F64x2(vuzp2q_f64(a.0, b.0))] }
    }
    #[inline(always)]
    fn interleave2(a: Self, b: Self) -> [Self; 2] {
        Self::deinterleave2(a, b)
    }
    #[inline(always)]
    fn flip(self) -> Self {
        // SAFETY: as above.
        F64x2(unsafe { vextq_f64::<1>(self.0, self.0) })
    }
    #[inline(always)]
    fn widen(self) -> [F64x2; 2] {
        [self; 2]
    }
    #[inline(always)]
    fn narrow([all, _]: [F64x2; 2]) -> Self {
        all
    }
}
