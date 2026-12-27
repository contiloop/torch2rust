// SPDX-License-Identifier: BSD-3-Clause

//! Two vectors that are computed at the same time.
//!
//! In a function of many instructions, most of them wait for the one before. Processors of x86 have so
//! few places for waiting instructions that these are taken by two or three vectors, whose instructions
//! cannot keep the units busy. If the instructions for two vectors alternate, half as many wait.

use super::vec_base::{Bits, Vectorized};
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

#[derive(Debug, Clone, Copy)]
pub struct Twice<V>(V, V);

#[derive(Debug, Clone, Copy)]
pub struct TwiceBits<B>(B, B);

macro_rules! operators {
    ($Pair:ident, $Vector:ident: $($trait:ident $name:ident)*) => { $(
        impl<V: $Vector> $trait for $Pair<V> {
            type Output = Self;

            #[inline(always)]
            fn $name(self, other: Self) -> Self {
                $Pair($trait::$name(self.0, other.0), $trait::$name(self.1, other.1))
            }
        }
    )* };
}

operators!(Twice, Vectorized: Add add Sub sub Mul mul Div div);
operators!(TwiceBits, Bits: Add add Sub sub BitAnd bitand BitOr bitor BitXor bitxor);

impl<V: Vectorized> Neg for Twice<V> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Twice(-self.0, -self.1)
    }
}

impl<B: Bits> Not for TwiceBits<B> {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        TwiceBits(!self.0, !self.1)
    }
}

impl<B: Bits> Bits for TwiceBits<B> {
    type Lane = B::Lane;

    #[inline(always)]
    fn splat(value: B::Lane) -> Self {
        TwiceBits(B::splat(value), B::splat(value))
    }
    #[inline(always)]
    fn shl<const N: i32>(self) -> Self {
        TwiceBits(self.0.shl::<N>(), self.1.shl::<N>())
    }
    #[inline(always)]
    fn shr<const N: i32>(self) -> Self {
        TwiceBits(self.0.shr::<N>(), self.1.shr::<N>())
    }
}

/// Functions that treat the two vectors alike.
macro_rules! alike {
    ($($name:ident($($other:ident),*);)*) => { $(
        #[inline(always)]
        fn $name(self $(, $other: Self)*) -> Self {
            Twice(self.0.$name($($other.0),*), self.1.$name($($other.1),*))
        }
    )* };
}

macro_rules! comparisons {
    ($($name:ident)*) => { $(
        #[inline(always)]
        fn $name(self, other: Self) -> Self::Bits {
            TwiceBits(self.0.$name(other.0), self.1.$name(other.1))
        }
    )* };
}

/// Whether a vector of this kind holds `f64`, whose halves are both the whole vector.
const fn is_double<V: Vectorized>() -> bool {
    V::Double::SIZE == V::SIZE
}

// SAFETY: the two vectors access neighbouring places, each as many as it promises.
unsafe impl<V: Vectorized> Vectorized for Twice<V> {
    type Element = V::Element;
    type Bits = TwiceBits<V::Bits>;
    type Double = Twice<V::Double>;

    const SIZE: usize = 2 * V::SIZE;

    #[inline(always)]
    unsafe fn loadu(from: *const V::Element) -> Self {
        // SAFETY: the caller vouches for `SIZE` numbers.
        unsafe { Twice(V::loadu(from), V::loadu(from.add(V::SIZE))) }
    }
    #[inline(always)]
    unsafe fn loadu_first(from: *const V::Element, count: usize) -> Self {
        // SAFETY: the caller vouches for `count` numbers.
        unsafe {
            if count <= V::SIZE {
                Twice(V::loadu_first(from, count), V::zero())
            } else {
                Twice(V::loadu(from), V::loadu_first(from.add(V::SIZE), count - V::SIZE))
            }
        }
    }
    #[inline(always)]
    unsafe fn storeu(self, to: *mut V::Element) {
        // SAFETY: as in `loadu`.
        unsafe {
            self.0.storeu(to);
            self.1.storeu(to.add(V::SIZE));
        }
    }
    #[inline(always)]
    unsafe fn storeu_first(self, to: *mut V::Element, count: usize) {
        // SAFETY: as in `loadu_first`.
        unsafe {
            if count <= V::SIZE {
                self.0.storeu_first(to, count);
            } else {
                self.0.storeu(to);
                self.1.storeu_first(to.add(V::SIZE), count - V::SIZE);
            }
        }
    }
    #[inline(always)]
    fn splat(value: V::Element) -> Self {
        Twice(V::splat(value), V::splat(value))
    }

    alike! {
        mul_add(a, b);
        neg_mul_add(a, b);
        sqrt();
        maximum(other);
        minimum(other);
        round();
        floor();
        ceil();
        trunc();
    }
    comparisons!(eq lt le);

    #[inline(always)]
    fn select(mask: Self::Bits, if_true: Self, if_false: Self) -> Self {
        Twice(V::select(mask.0, if_true.0, if_false.0), V::select(mask.1, if_true.1, if_false.1))
    }
    #[inline(always)]
    fn any(mask: Self::Bits) -> bool {
        V::any(mask.0 | mask.1)
    }

    #[inline(always)]
    fn to_bits(self) -> Self::Bits {
        TwiceBits(self.0.to_bits(), self.1.to_bits())
    }
    #[inline(always)]
    fn from_bits(bits: Self::Bits) -> Self {
        Twice(V::from_bits(bits.0), V::from_bits(bits.1))
    }

    #[inline(always)]
    fn deinterleave2(a: Self, b: Self) -> [Self; 2] {
        let ([a_even, a_odd], [b_even, b_odd]) =
            (V::deinterleave2(a.0, a.1), V::deinterleave2(b.0, b.1));
        [Twice(a_even, b_even), Twice(a_odd, b_odd)]
    }
    #[inline(always)]
    fn interleave2(a: Self, b: Self) -> [Self; 2] {
        let ([a0, a1], [b0, b1]) = (V::interleave2(a.0, b.0), V::interleave2(a.1, b.1));
        [Twice(a0, a1), Twice(b0, b1)]
    }
    #[inline(always)]
    fn flip(self) -> Self {
        Twice(self.1.flip(), self.0.flip())
    }

    #[inline(always)]
    fn sum(self) -> V::Element {
        (self.0 + self.1).sum()
    }
    #[inline(always)]
    fn largest(self) -> V::Element {
        self.0.maximum(self.1).largest()
    }

    #[inline(always)]
    fn widen(self) -> [Self::Double; 2] {
        let ([a, b], [c, d]) = (self.0.widen(), self.1.widen());
        if is_double::<V>() { [Twice(a, c); 2] } else { [Twice(a, b), Twice(c, d)] }
    }
    #[inline(always)]
    fn narrow([low, high]: [Self::Double; 2]) -> Self {
        if is_double::<V>() {
            Twice(V::narrow([low.0; 2]), V::narrow([low.1; 2]))
        } else {
            Twice(V::narrow([low.0, low.1]), V::narrow([high.0, high.1]))
        }
    }
}
