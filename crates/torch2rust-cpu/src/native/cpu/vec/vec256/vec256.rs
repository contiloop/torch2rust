// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/cpu/vec/vec256/vec256.h (missing: casts between types, gather)
//   merged  aten/src/ATen/cpu/vec/vec256/vec256_float.h
//   merged  aten/src/ATen/cpu/vec/vec256/vec256_double.h

//! The 256-bit vectors of x86, with AVX2 and fused multiply-add.
//!
//! The original calls SLEEF for elementary functions. Those of [`super::elementary`] replace it.

use super::twice::Twice;
use super::vec_base::{Bits, Isa, Vectorized};
use std::arch::x86_64::*;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

/// Used only behind [`super::with_isa`], which has asked the processor for AVX2 and FMA. That is what
/// the `SAFETY` comments of this file refer to.
#[derive(Clone, Copy)]
pub struct Avx2;

impl Isa for Avx2 {
    type F32 = F32x8;
    type F64 = F64x4;
    type LongF32 = Twice<F32x8>;
    type LongF64 = Twice<F64x4>;
}

#[derive(Debug, Clone, Copy)]
pub struct F32x8(__m256);
#[derive(Debug, Clone, Copy)]
pub struct F64x4(__m256d);
#[derive(Debug, Clone, Copy)]
pub struct U32x8(__m256i);
#[derive(Debug, Clone, Copy)]
pub struct U64x4(__m256i);

/// Implements an operator with one instruction on two registers.
macro_rules! operators {
    ($($V:ident: $($trait:ident $name:ident $instruction:ident,)*;)*) => { $($(
        impl $trait for $V {
            type Output = $V;

            #[inline(always)]
            fn $name(self, other: $V) -> $V {
                // SAFETY: the processor has AVX2.
                $V(unsafe { $instruction(self.0, other.0) })
            }
        }
    )*)* };
}

operators! {
    F32x8: Add add _mm256_add_ps, Sub sub _mm256_sub_ps, Mul mul _mm256_mul_ps,
        Div div _mm256_div_ps,;
    F64x4: Add add _mm256_add_pd, Sub sub _mm256_sub_pd, Mul mul _mm256_mul_pd,
        Div div _mm256_div_pd,;
    U32x8: Add add _mm256_add_epi32, Sub sub _mm256_sub_epi32, BitAnd bitand _mm256_and_si256,
        BitOr bitor _mm256_or_si256, BitXor bitxor _mm256_xor_si256,;
    U64x4: Add add _mm256_add_epi64, Sub sub _mm256_sub_epi64, BitAnd bitand _mm256_and_si256,
        BitOr bitor _mm256_or_si256, BitXor bitxor _mm256_xor_si256,;
}

macro_rules! bits {
    ($($V:ident, $Lane:ty, $Signed:ty, $set1:ident, $shl:ident, $shr:ident;)*) => { $(
        impl Not for $V {
            type Output = $V;

            #[inline(always)]
            fn not(self) -> $V {
                self ^ Self::splat(<$Lane>::MAX)
            }
        }

        impl Bits for $V {
            type Lane = $Lane;

            #[inline(always)]
            fn splat(value: $Lane) -> $V {
                // SAFETY: the processor has AVX2.
                $V(unsafe { $set1(value as $Signed) })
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
    U32x8, u32, i32, _mm256_set1_epi32, _mm256_slli_epi32, _mm256_srli_epi32;
    U64x4, u64, i64, _mm256_set1_epi64x, _mm256_slli_epi64, _mm256_srli_epi64;
}

/// Ones and then zeros. Reading from `SIZE - count` on gives a mask for `count` lanes.
static MASKS_32: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
static MASKS_64: [i64; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];

/// Stores the first lanes in up to three parts. A masked store does the same, but takes dozens of
/// cycles on processors of AMD, and Rosetta writes the other lanes back, which another thread may
/// have changed.
///
/// # Safety
/// The processor has AVX2, and `count` numbers, at most 8, can be written.
#[inline(always)]
unsafe fn store_first_ps(mut to: *mut f32, count: usize, x: __m256) {
    // SAFETY: the parts together have `count` numbers.
    unsafe {
        if count >= 8 {
            return _mm256_storeu_ps(to, x);
        }
        let mut rest = _mm256_castps256_ps128(x);
        if count & 4 != 0 {
            _mm_storeu_ps(to, rest);
            rest = _mm256_extractf128_ps::<1>(x);
            to = to.add(4);
        }
        if count & 2 != 0 {
            _mm_storel_epi64(to.cast(), _mm_castps_si128(rest));
            rest = _mm_movehl_ps(rest, rest);
            to = to.add(2);
        }
        if count & 1 != 0 {
            _mm_store_ss(to, rest);
        }
    }
}

/// Like [`store_first_ps`].
///
/// # Safety
/// The processor has AVX2, and `count` numbers, at most 4, can be written.
#[inline(always)]
unsafe fn store_first_pd(mut to: *mut f64, count: usize, x: __m256d) {
    // SAFETY: the parts together have `count` numbers.
    unsafe {
        if count >= 4 {
            return _mm256_storeu_pd(to, x);
        }
        let mut rest = _mm256_castpd256_pd128(x);
        if count & 2 != 0 {
            _mm_storeu_pd(to, rest);
            rest = _mm256_extractf128_pd::<1>(x);
            to = to.add(2);
        }
        if count & 1 != 0 {
            _mm_store_sd(to, rest);
        }
    }
}

/// The numbers at even places of both vectors, and those at odd places. The first instruction handles the
/// halves by themselves, and the second one puts the parts of `a` before those of `b`.
///
/// # Safety
/// The processor has AVX2.
#[inline(always)]
unsafe fn deinterleave2_ps(a: __m256, b: __m256) -> [__m256; 2] {
    // SAFETY: passed on.
    unsafe {
        let even = _mm256_castps_pd(_mm256_shuffle_ps::<0b10_00_10_00>(a, b));
        let odd = _mm256_castps_pd(_mm256_shuffle_ps::<0b11_01_11_01>(a, b));
        [
            _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(even)),
            _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(odd)),
        ]
    }
}

/// Like [`deinterleave2_ps`].
///
/// # Safety
/// The processor has AVX2.
#[inline(always)]
unsafe fn deinterleave2_pd(a: __m256d, b: __m256d) -> [__m256d; 2] {
    // SAFETY: passed on.
    unsafe {
        [
            _mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_unpacklo_pd(a, b)),
            _mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_unpackhi_pd(a, b)),
        ]
    }
}

/// The lanes of two vectors in turn.
///
/// # Safety
/// The processor has AVX2.
#[inline(always)]
unsafe fn interleave2_ps(a: __m256, b: __m256) -> [__m256; 2] {
    // SAFETY: passed on.
    unsafe {
        let (low, high) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
        [_mm256_permute2f128_ps::<0x20>(low, high), _mm256_permute2f128_ps::<0x31>(low, high)]
    }
}

/// Like [`interleave2_ps`].
///
/// # Safety
/// The processor has AVX2.
#[inline(always)]
unsafe fn interleave2_pd(a: __m256d, b: __m256d) -> [__m256d; 2] {
    // SAFETY: passed on.
    unsafe {
        let (low, high) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
        [_mm256_permute2f128_pd::<0x20>(low, high), _mm256_permute2f128_pd::<0x31>(low, high)]
    }
}

/// The lanes in the opposite order.
///
/// # Safety
/// The processor has AVX2.
#[inline(always)]
unsafe fn flip_ps(x: __m256) -> __m256 {
    // SAFETY: passed on.
    unsafe {
        let halves = _mm256_permute_ps::<0b00_01_10_11>(x);
        _mm256_permute2f128_ps::<0x01>(halves, halves)
    }
}

/// Like [`flip_ps`].
///
/// # Safety
/// The processor has AVX2.
#[inline(always)]
unsafe fn flip_pd(x: __m256d) -> __m256d {
    // SAFETY: passed on.
    unsafe { _mm256_permute4x64_pd::<0b00_01_10_11>(x) }
}

macro_rules! vectors {
    ($($V:ident, $T:ident, $U:ident, $size:literal, $masks:ident, $set1:ident,
       [$load:ident, $store:ident, $maskload:ident, $store_first:ident],
       [$fmadd:ident, $fnmadd:ident, $sqrt:ident, $max:ident, $min:ident, $round:ident],
       [$cmp:ident, $blendv:ident, $movemask:ident, $or:ident], [$to_bits:ident, $from_bits:ident],
       [$deinterleave:ident, $interleave:ident, $flip:ident], widen $widen:expr, narrow $narrow:expr;)*) => { $(
        impl Neg for $V {
            type Output = $V;

            #[inline(always)]
            fn neg(self) -> $V {
                Self::from_bits(self.to_bits() ^ Self::sign_bit())
            }
        }

        impl $V {
            #[inline(always)]
            fn mask(count: usize) -> __m256i {
                debug_assert!(count <= $size);
                // SAFETY: the array has `$size` numbers from every such place on.
                unsafe { _mm256_loadu_si256($masks.as_ptr().add($size - count).cast()) }
            }

            #[inline(always)]
            fn compare<const PREDICATE: i32>(self, other: $V) -> $U {
                // SAFETY: the processor has AVX2.
                $U(unsafe { $to_bits($cmp::<PREDICATE>(self.0, other.0)) })
            }
        }

        // SAFETY: each access has the size that the trait says. A masked load does not touch the
        // memory of the other lanes.
        unsafe impl Vectorized for $V {
            type Element = $T;
            type Bits = $U;
            type Double = F64x4;

            const SIZE: usize = $size;

            #[inline(always)]
            unsafe fn loadu(from: *const $T) -> Self {
                // SAFETY: the caller vouches for `SIZE` numbers.
                $V(unsafe { $load(from) })
            }
            #[inline(always)]
            unsafe fn loadu_first(from: *const $T, count: usize) -> Self {
                // SAFETY: the caller vouches for `count` numbers.
                $V(unsafe { $maskload(from, Self::mask(count)) })
            }
            #[inline(always)]
            unsafe fn storeu(self, to: *mut $T) {
                // SAFETY: as in `loadu`.
                unsafe { $store(to, self.0) }
            }
            #[inline(always)]
            unsafe fn storeu_first(self, to: *mut $T, count: usize) {
                // SAFETY: as in `loadu_first`.
                unsafe { $store_first(to, count, self.0) }
            }
            #[inline(always)]
            fn splat(value: $T) -> Self {
                // SAFETY: the processor has AVX2.
                $V(unsafe { $set1(value) })
            }

            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                // SAFETY: the processor has FMA.
                $V(unsafe { $fmadd(self.0, a.0, b.0) })
            }
            #[inline(always)]
            fn neg_mul_add(self, a: Self, b: Self) -> Self {
                // SAFETY: the processor has FMA.
                $V(unsafe { $fnmadd(self.0, a.0, b.0) })
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                // SAFETY: the processor has AVX2.
                $V(unsafe { $sqrt(self.0) })
            }
            #[inline(always)]
            fn maximum(self, other: Self) -> Self {
                // SAFETY: as above. A lane with all bits set is NaN.
                $V(unsafe {
                    let is_nan = $cmp::<_CMP_UNORD_Q>(self.0, other.0);
                    $or($max(self.0, other.0), is_nan)
                })
            }
            #[inline(always)]
            fn minimum(self, other: Self) -> Self {
                // SAFETY: as in `maximum`.
                $V(unsafe {
                    let is_nan = $cmp::<_CMP_UNORD_Q>(self.0, other.0);
                    $or($min(self.0, other.0), is_nan)
                })
            }
            #[inline(always)]
            fn round(self) -> Self {
                // SAFETY: the processor has AVX2.
                $V(unsafe { $round::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0) })
            }
            #[inline(always)]
            fn floor(self) -> Self {
                // SAFETY: as above.
                $V(unsafe { $round::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(self.0) })
            }
            #[inline(always)]
            fn ceil(self) -> Self {
                // SAFETY: as above.
                $V(unsafe { $round::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(self.0) })
            }
            #[inline(always)]
            fn trunc(self) -> Self {
                // SAFETY: as above.
                $V(unsafe { $round::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(self.0) })
            }

            #[inline(always)]
            fn eq(self, other: Self) -> $U {
                self.compare::<_CMP_EQ_OQ>(other)
            }
            #[inline(always)]
            fn lt(self, other: Self) -> $U {
                self.compare::<_CMP_LT_OQ>(other)
            }
            #[inline(always)]
            fn le(self, other: Self) -> $U {
                self.compare::<_CMP_LE_OQ>(other)
            }
            #[inline(always)]
            fn select(mask: $U, if_true: Self, if_false: Self) -> Self {
                // SAFETY: the processor has AVX2.
                $V(unsafe { $blendv(if_false.0, if_true.0, $from_bits(mask.0)) })
            }
            #[inline(always)]
            fn any(mask: $U) -> bool {
                // SAFETY: as above.
                unsafe { $movemask($from_bits(mask.0)) != 0 }
            }

            #[inline(always)]
            fn to_bits(self) -> $U {
                // SAFETY: as above.
                $U(unsafe { $to_bits(self.0) })
            }
            #[inline(always)]
            fn from_bits(bits: $U) -> Self {
                // SAFETY: as above.
                $V(unsafe { $from_bits(bits.0) })
            }

            #[inline(always)]
            fn deinterleave2(a: Self, b: Self) -> [Self; 2] {
                // SAFETY: as above.
                let [even, odd] = unsafe { $deinterleave(a.0, b.0) };
                [$V(even), $V(odd)]
            }
            #[inline(always)]
            fn interleave2(a: Self, b: Self) -> [Self; 2] {
                // SAFETY: as above.
                let [low, high] = unsafe { $interleave(a.0, b.0) };
                [$V(low), $V(high)]
            }
            #[inline(always)]
            fn flip(self) -> Self {
                // SAFETY: as above.
                $V(unsafe { $flip(self.0) })
            }

            #[inline(always)]
            fn widen(self) -> [F64x4; 2] {
                $widen(self)
            }
            #[inline(always)]
            fn narrow(halves: [F64x4; 2]) -> Self {
                $narrow(halves)
            }
        }
    )* };
}

vectors! {
    F32x8, f32, U32x8, 8, MASKS_32, _mm256_set1_ps,
        [_mm256_loadu_ps, _mm256_storeu_ps, _mm256_maskload_ps, store_first_ps],
        [_mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_sqrt_ps, _mm256_max_ps, _mm256_min_ps,
         _mm256_round_ps],
        [_mm256_cmp_ps, _mm256_blendv_ps, _mm256_movemask_ps, _mm256_or_ps],
        [_mm256_castps_si256, _mm256_castsi256_ps],
        [deinterleave2_ps, interleave2_ps, flip_ps],
        widen |x: F32x8| {
            // SAFETY: the processor has AVX2.
            unsafe {
                let (low, high) = (_mm256_castps256_ps128(x.0), _mm256_extractf128_ps::<1>(x.0));
                [F64x4(_mm256_cvtps_pd(low)), F64x4(_mm256_cvtps_pd(high))]
            }
        },
        narrow |[low, high]: [F64x4; 2]| {
            // SAFETY: as above.
            F32x8(unsafe { _mm256_set_m128(_mm256_cvtpd_ps(high.0), _mm256_cvtpd_ps(low.0)) })
        };
    F64x4, f64, U64x4, 4, MASKS_64, _mm256_set1_pd,
        [_mm256_loadu_pd, _mm256_storeu_pd, _mm256_maskload_pd, store_first_pd],
        [_mm256_fmadd_pd, _mm256_fnmadd_pd, _mm256_sqrt_pd, _mm256_max_pd, _mm256_min_pd,
         _mm256_round_pd],
        [_mm256_cmp_pd, _mm256_blendv_pd, _mm256_movemask_pd, _mm256_or_pd],
        [_mm256_castpd_si256, _mm256_castsi256_pd],
        [deinterleave2_pd, interleave2_pd, flip_pd],
        widen |x: F64x4| [x; 2],
        narrow |[all, _]: [F64x4; 2]| all;
}
