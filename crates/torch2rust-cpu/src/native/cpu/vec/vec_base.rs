// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/cpu/vec/vec_base.h (missing: integers and complex numbers and half precision, functions of unselected operators, convert_to_int_of_same_size, gather)

//! What a vector of floating point numbers can do, whatever the processor.

use super::functional::inlined;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};
use torch2rust_c10::Element;

/// The lanes of a vector as unsigned integers. A comparison returns them with all bits of a lane set
/// where it holds, and none elsewhere. Arithmetic wraps.
pub trait Bits:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
{
    /// `u32` or `u64`.
    type Lane: Copy;

    fn splat(value: Self::Lane) -> Self;
    fn shl<const N: i32>(self) -> Self;
    /// Fills with zeros.
    fn shr<const N: i32>(self) -> Self;
}

/// A vector of [`Vectorized::SIZE`] numbers.
///
/// A kernel is written once for any `V: Vectorized` and compiled for each kind of vector. The
/// functions must be inlined into code that is compiled for the instructions they use, which
/// [`super::with_isa`] takes care of.
///
/// # Safety
/// `loadu` and `storeu` access exactly `SIZE` numbers. The versions with a count access exactly that
/// many, which is between 1 and `SIZE`. None of them needs an alignment beyond that of the element.
pub unsafe trait Vectorized:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    type Element: Real;
    type Bits: Bits<Lane = <Self::Element as Real>::Lane>;
    /// `f64` vectors that together hold as many numbers as this one.
    type Double: Vectorized<Element = f64>;

    const SIZE: usize;

    /// # Safety
    /// `SIZE` numbers can be read.
    unsafe fn loadu(from: *const Self::Element) -> Self;
    /// Fills the other lanes with 0.
    ///
    /// # Safety
    /// `count` is between 1 and `SIZE`, and that many numbers can be read.
    unsafe fn loadu_first(from: *const Self::Element, count: usize) -> Self;
    /// # Safety
    /// `SIZE` numbers can be written.
    unsafe fn storeu(self, to: *mut Self::Element);
    /// # Safety
    /// `count` is between 1 and `SIZE`, and that many numbers can be written.
    unsafe fn storeu_first(self, to: *mut Self::Element, count: usize);
    fn splat(value: Self::Element) -> Self;

    /// `self * a + b`. It rounds once if the processor has an instruction for that, so an algorithm
    /// may become more accurate by it but must not depend on it.
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// `b - self * a`, like [`Vectorized::mul_add`].
    fn neg_mul_add(self, a: Self, b: Self) -> Self;

    fn sqrt(self) -> Self;
    /// NaN if one of the two is.
    fn maximum(self, other: Self) -> Self;
    /// NaN if one of the two is.
    fn minimum(self, other: Self) -> Self;
    /// To the nearest integer, and to the even one of two that are equally near.
    fn round(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn trunc(self) -> Self;

    fn eq(self, other: Self) -> Self::Bits;
    fn lt(self, other: Self) -> Self::Bits;
    fn le(self, other: Self) -> Self::Bits;
    /// `if_true` in the lanes where the mask is set, and `if_false` in the others.
    fn select(mask: Self::Bits, if_true: Self, if_false: Self) -> Self;
    /// Whether the mask is set in any lane.
    fn any(mask: Self::Bits) -> bool;
    /// Whether the mask is set in every lane.
    #[inline(always)]
    fn all(mask: Self::Bits) -> bool {
        !Self::any(!mask)
    }

    fn to_bits(self) -> Self::Bits;
    fn from_bits(bits: Self::Bits) -> Self;

    /// The lanes of `a` and `b` with even numbers, and those with odd numbers.
    fn deinterleave2(a: Self, b: Self) -> [Self; 2];
    /// The opposite of [`Vectorized::deinterleave2`]: the lanes of `a` and `b` in turn.
    fn interleave2(a: Self, b: Self) -> [Self; 2];
    /// The lanes in the opposite order.
    fn flip(self) -> Self;

    /// The lower and the upper half in `f64`. A vector of `f64` is returned twice.
    fn widen(self) -> [Self::Double; 2];
    /// The opposite of [`Vectorized::widen`].
    fn narrow(halves: [Self::Double; 2]) -> Self;

    #[inline(always)]
    fn zero() -> Self {
        Self::splat(Self::Element::ZERO)
    }

    #[inline(always)]
    fn one() -> Self {
        Self::splat(Self::Element::ONE)
    }

    /// The number nearest to `value`, in every lane.
    #[inline(always)]
    fn constant(value: f64) -> Self {
        Self::splat(Self::Element::from_f64(value))
    }

    #[inline(always)]
    fn sign_bit() -> Self::Bits {
        Self::splat(-Self::Element::ZERO).to_bits()
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self::from_bits(self.to_bits() & !Self::sign_bit())
    }

    /// The magnitude of `self` with the sign of `sign`.
    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        let bit = Self::sign_bit();
        Self::from_bits((self.to_bits() & !bit) | (sign.to_bits() & bit))
    }

    #[inline(always)]
    fn isnan(self) -> Self::Bits {
        !self.eq(self)
    }

    #[inline(always)]
    fn reciprocal(self) -> Self {
        Self::one() / self
    }

    /// Replaces every lane by the value of a function for single numbers.
    #[inline(always)]
    fn map(self, f: impl Fn(Self::Element) -> Self::Element) -> Self {
        let mut lanes = [Self::Element::ZERO; MAX_SIZE];
        // SAFETY: a vector has at most `MAX_SIZE` lanes.
        unsafe {
            self.storeu(lanes.as_mut_ptr());
            for lane in &mut lanes[..Self::SIZE] {
                *lane = f(*lane);
            }
            Self::loadu(lanes.as_ptr())
        }
    }

    /// Like [`Vectorized::map`], for a function of two numbers.
    #[inline(always)]
    fn map2(self, other: Self, f: impl Fn(Self::Element, Self::Element) -> Self::Element) -> Self {
        let mut lanes = [Self::Element::ZERO; MAX_SIZE];
        let mut others = lanes;
        // SAFETY: as in `map`.
        unsafe {
            self.storeu(lanes.as_mut_ptr());
            other.storeu(others.as_mut_ptr());
            for (lane, other) in lanes[..Self::SIZE].iter_mut().zip(&others) {
                *lane = f(*lane, *other);
            }
            Self::loadu(lanes.as_ptr())
        }
    }

    /// The first lane.
    #[inline(always)]
    fn first(self) -> Self::Element {
        let mut lanes = [Self::Element::ZERO; MAX_SIZE];
        // SAFETY: as in `map`.
        unsafe { self.storeu(lanes.as_mut_ptr()) };
        lanes[0]
    }

    /// Combines each lane with its neighbour, then the results with theirs and so on. Going from lane to
    /// lane instead would take several times as many steps, each of which waits for the one before.
    #[inline(always)]
    fn combine(self, f: impl Fn(Self, Self) -> Self) -> Self::Element {
        let (mut results, mut count) = (self, Self::SIZE);
        while count > 1 {
            let [even, odd] = Self::deinterleave2(results, results);
            results = f(even, odd);
            count /= 2;
        }
        results.first()
    }

    /// The sum of the lanes.
    #[inline(always)]
    fn sum(self) -> Self::Element {
        self.combine(inlined!(|a, b| a + b))
    }

    /// The largest lane, or NaN if there is one.
    #[inline(always)]
    fn largest(self) -> Self::Element {
        self.combine(inlined!(|a: Self, b| a.maximum(b)))
    }

    /// The elementary functions, whose errors `super::elementary` lists.
    #[inline(always)]
    fn exp(self) -> Self {
        Self::Element::exp(self)
    }
    #[inline(always)]
    fn log(self) -> Self {
        Self::Element::log(self)
    }
    #[inline(always)]
    fn log1p(self) -> Self {
        Self::Element::log1p(self)
    }
    #[inline(always)]
    fn tanh(self) -> Self {
        Self::Element::tanh(self)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        Self::Element::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> Self {
        Self::Element::cos(self)
    }
    #[inline(always)]
    fn erf(self) -> Self {
        Self::Element::erf(self)
    }
    #[inline(always)]
    fn pow(self, exponent: Self) -> Self {
        Self::Element::pow(self, exponent)
    }
}

/// The most lanes that any vector has.
pub const MAX_SIZE: usize = 16;

/// `f32` or `f64`: the types that vectors hold.
pub trait Real:
    Element
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The unsigned integer of the same size.
    type Lane: Copy;
    /// The vectors of a processor for this type.
    type Vec<I: Isa>: Vectorized<Element = Self>;
    /// Those for functions of many instructions, see [`Isa::LongF32`].
    type LongVec<I: Isa>: Vectorized<Element = Self>;

    const ZERO: Self;
    const ONE: Self;
    const NAN: Self;
    const INFINITY: Self;

    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    /// The number with these bits, which a vector can carry through a selection.
    fn from_index(index: u32) -> Self;
    /// The opposite of [`Real::from_index`].
    fn to_index(self) -> u32;
    fn is_nan(self) -> bool;
    fn sqrt(self) -> Self;
    fn powf(self, exponent: Self) -> Self;

    #[doc(hidden)]
    fn exp<V: Vectorized<Element = Self>>(x: V) -> V;
    #[doc(hidden)]
    fn log<V: Vectorized<Element = Self>>(x: V) -> V;
    #[doc(hidden)]
    fn log1p<V: Vectorized<Element = Self>>(x: V) -> V;
    #[doc(hidden)]
    fn tanh<V: Vectorized<Element = Self>>(x: V) -> V;
    #[doc(hidden)]
    fn sin<V: Vectorized<Element = Self>>(x: V) -> V;
    #[doc(hidden)]
    fn cos<V: Vectorized<Element = Self>>(x: V) -> V;
    #[doc(hidden)]
    fn erf<V: Vectorized<Element = Self>>(x: V) -> V;
    #[doc(hidden)]
    fn pow<V: Vectorized<Element = Self>>(x: V, exponent: V) -> V;
}

/// A set of vector instructions.
pub trait Isa: Copy + Send + Sync + 'static {
    type F32: Vectorized<Element = f32>;
    type F64: Vectorized<Element = f64>;
    /// What the elementary functions and others with many instructions are computed with. They can have
    /// more lanes than those above, if the processor has too little to do otherwise.
    type LongF32: Vectorized<Element = f32>;
    type LongF64: Vectorized<Element = f64>;
}
