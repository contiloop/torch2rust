// SPDX-License-Identifier: BSD-3-Clause

//! Vectors without special instructions, as arrays. They have 128 bits, for which the compiler finds
//! instructions on every processor that has vectors at all.

use super::vec_base::{Bits, Isa, Vectorized};
use std::array::from_fn;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

#[derive(Clone, Copy)]
pub struct Portable;

impl Isa for Portable {
    type F32 = Array<f32, 4>;
    type F64 = Array<f64, 2>;
    type LongF32 = Self::F32;
    type LongF64 = Self::F64;
}

#[derive(Debug, Clone, Copy)]
pub struct Array<T, const N: usize>([T; N]);

macro_rules! operator {
    ($trait:ident, $name:ident, $T:ty, $N:literal, |$a:ident, $b:ident| $value:expr) => {
        impl $trait for Array<$T, $N> {
            type Output = Self;

            #[inline(always)]
            fn $name(self, other: Self) -> Self {
                Array(from_fn(|i| {
                    let ($a, $b) = (self.0[i], other.0[i]);
                    $value
                }))
            }
        }
    };
}

macro_rules! arrays {
    ($($T:ident, $U:ident, $N:literal;)*) => { $(
        operator!(Add, add, $U, $N, |a, b| a.wrapping_add(b));
        operator!(Sub, sub, $U, $N, |a, b| a.wrapping_sub(b));
        operator!(BitAnd, bitand, $U, $N, |a, b| a & b);
        operator!(BitOr, bitor, $U, $N, |a, b| a | b);
        operator!(BitXor, bitxor, $U, $N, |a, b| a ^ b);

        impl Not for Array<$U, $N> {
            type Output = Self;

            #[inline(always)]
            fn not(self) -> Self {
                Array(self.0.map(|x| !x))
            }
        }

        impl Bits for Array<$U, $N> {
            type Lane = $U;

            #[inline(always)]
            fn splat(value: $U) -> Self {
                Array([value; $N])
            }
            #[inline(always)]
            fn shl<const S: i32>(self) -> Self {
                Array(self.0.map(|x| x << S))
            }
            #[inline(always)]
            fn shr<const S: i32>(self) -> Self {
                Array(self.0.map(|x| x >> S))
            }
        }

        operator!(Add, add, $T, $N, |a, b| a + b);
        operator!(Sub, sub, $T, $N, |a, b| a - b);
        operator!(Mul, mul, $T, $N, |a, b| a * b);
        operator!(Div, div, $T, $N, |a, b| a / b);

        impl Neg for Array<$T, $N> {
            type Output = Self;

            #[inline(always)]
            fn neg(self) -> Self {
                Array(self.0.map(|x| -x))
            }
        }

        impl Array<$T, $N> {
            #[inline(always)]
            fn compare(self, other: Self, holds: impl Fn($T, $T) -> bool) -> Array<$U, $N> {
                Array(from_fn(|i| if holds(self.0[i], other.0[i]) { $U::MAX } else { 0 }))
            }
        }

        // SAFETY: the loops access as many numbers as the trait says.
        unsafe impl Vectorized for Array<$T, $N> {
            type Element = $T;
            type Bits = Array<$U, $N>;
            type Double = Array<f64, 2>;

            const SIZE: usize = $N;

            #[inline(always)]
            unsafe fn loadu(from: *const $T) -> Self {
                // SAFETY: the caller vouches for `SIZE` numbers. An array is aligned like its
                // elements.
                Array(unsafe { *from.cast() })
            }
            #[inline(always)]
            unsafe fn loadu_first(from: *const $T, count: usize) -> Self {
                // SAFETY: only the first `count` numbers are read, for which the caller vouches.
                Array(from_fn(|i| if i < count { unsafe { *from.add(i) } } else { 0.0 }))
            }
            #[inline(always)]
            unsafe fn storeu(self, to: *mut $T) {
                // SAFETY: as in `loadu`.
                unsafe { *to.cast() = self.0 };
            }
            #[inline(always)]
            unsafe fn storeu_first(self, to: *mut $T, count: usize) {
                for (i, lane) in self.0.into_iter().enumerate().take(count) {
                    // SAFETY: as in `loadu_first`.
                    unsafe { *to.add(i) = lane };
                }
            }
            #[inline(always)]
            fn splat(value: $T) -> Self {
                Array([value; $N])
            }

            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                // Without the instruction, rounding once is a slow function call.
                Array(from_fn(|i| {
                    if cfg!(target_arch = "aarch64") {
                        self.0[i].mul_add(a.0[i], b.0[i])
                    } else {
                        self.0[i] * a.0[i] + b.0[i]
                    }
                }))
            }
            #[inline(always)]
            fn neg_mul_add(self, a: Self, b: Self) -> Self {
                (-self).mul_add(a, b)
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                Array(self.0.map($T::sqrt))
            }
            #[inline(always)]
            fn maximum(self, other: Self) -> Self {
                Array(from_fn(|i| {
                    let (a, b) = (self.0[i], other.0[i]);
                    // Of two zeros, the positive one is larger.
                    if a > b || a.is_nan() || (a == b && b.is_sign_negative()) { a } else { b }
                }))
            }
            #[inline(always)]
            fn minimum(self, other: Self) -> Self {
                Array(from_fn(|i| {
                    let (a, b) = (self.0[i], other.0[i]);
                    if a < b || a.is_nan() || (a == b && b.is_sign_positive()) { a } else { b }
                }))
            }
            #[inline(always)]
            fn round(self) -> Self {
                Array(self.0.map($T::round_ties_even))
            }
            #[inline(always)]
            fn floor(self) -> Self {
                Array(self.0.map($T::floor))
            }
            #[inline(always)]
            fn ceil(self) -> Self {
                Array(self.0.map($T::ceil))
            }
            #[inline(always)]
            fn trunc(self) -> Self {
                Array(self.0.map($T::trunc))
            }

            #[inline(always)]
            fn eq(self, other: Self) -> Self::Bits {
                self.compare(other, |a, b| a == b)
            }
            #[inline(always)]
            fn lt(self, other: Self) -> Self::Bits {
                self.compare(other, |a, b| a < b)
            }
            #[inline(always)]
            fn le(self, other: Self) -> Self::Bits {
                self.compare(other, |a, b| a <= b)
            }
            #[inline(always)]
            fn select(mask: Self::Bits, if_true: Self, if_false: Self) -> Self {
                Self::from_bits((mask & if_true.to_bits()) | (!mask & if_false.to_bits()))
            }
            #[inline(always)]
            fn any(mask: Self::Bits) -> bool {
                mask.0.into_iter().fold(0, |all, lane| all | lane) != 0
            }

            #[inline(always)]
            fn to_bits(self) -> Self::Bits {
                Array(self.0.map($T::to_bits))
            }
            #[inline(always)]
            fn from_bits(bits: Self::Bits) -> Self {
                Array(bits.0.map($T::from_bits))
            }

            #[inline(always)]
            fn deinterleave2(a: Self, b: Self) -> [Self; 2] {
                let lane = |i: usize| if i < $N { a.0[i] } else { b.0[i - $N] };
                from_fn(|odd| Array(from_fn(|i| lane(2 * i + odd))))
            }
            #[inline(always)]
            fn interleave2(a: Self, b: Self) -> [Self; 2] {
                let lane = |i: usize| if i % 2 == 0 { a.0[i / 2] } else { b.0[i / 2] };
                from_fn(|half| Array(from_fn(|i| lane(half * $N + i))))
            }
            #[inline(always)]
            fn flip(self) -> Self {
                Array(from_fn(|i| self.0[$N - 1 - i]))
            }

            #[inline(always)]
            fn widen(self) -> [Self::Double; 2] {
                from_fn(|half| Array(from_fn(|i| self.0[(half * 2 + i) % $N].into())))
            }
            #[inline(always)]
            fn narrow(halves: [Self::Double; 2]) -> Self {
                Array(from_fn(|i| halves[i / 2].0[i % 2] as $T))
            }
        }
    )* };
}

arrays! {
    f32, u32, 4;
    f64, u64, 2;
}
