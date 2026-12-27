// SPDX-License-Identifier: BSD-3-Clause

//! The numbers that the algorithms compute with, and loops over vectors of them.

use super::matrix::{Mat, View};
use crate::gemm::{MatMut, MatRef, gemm};
use crate::native::cpu::vec::{self, Isa, Vectorized};
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};
use torch2rust_c10::Complex;

/// `f32`, `f64`, and complex numbers made of them.
pub trait Field:
    Copy
    + Default
    + PartialEq
    + Debug
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + 'static
{
    type Real: Real;

    const ZERO: Self;
    const ONE: Self;
    const IS_COMPLEX: bool;

    fn from_real(re: Self::Real) -> Self;
    /// A real type leaves the second part out.
    fn from_parts(re: Self::Real, im: Self::Real) -> Self;
    fn re(self) -> Self::Real;
    fn im(self) -> Self::Real;
    fn conj(self) -> Self;
    /// The absolute value, without overflow in between.
    fn modulus(self) -> Self::Real;
    /// `|re| + |im|`, by which LAPACK chooses pivots.
    fn abs1(self) -> Self::Real {
        self.re().abs() + self.im().abs()
    }
    fn times(self, factor: Self::Real) -> Self;

    /// The real numbers of which these consist.
    fn parts(x: &mut [Self]) -> &mut [Self::Real];

    /// `C += alpha * A * B`
    fn multiply(alpha: Self::Real, a: View<'_, Self>, b: View<'_, Self>, c: Mat<'_, Self>);

    /// `y += a[0] * x[0] + ... + a[3] * x[3]`
    ///
    /// # Safety
    /// The code is compiled for the instructions, and the five vectors have `len` elements.
    #[doc(hidden)]
    unsafe fn axpy4<I: Isa>(a: [Self; 4], x: [*const Self; 4], y: *mut Self, len: usize);

    /// `conj(x) . y`
    ///
    /// # Safety
    /// As for [`Field::axpy4`].
    #[doc(hidden)]
    unsafe fn dot1<I: Isa>(x: *const Self, y: *const Self, len: usize) -> Self;

    /// `conj(x[i]) . y` for the four vectors `x[i]`.
    ///
    /// # Safety
    /// As for [`Field::axpy4`].
    #[doc(hidden)]
    unsafe fn dot4<I: Isa>(x: [*const Self; 4], y: *const Self, len: usize) -> [Self; 4];
}

/// `f32` or `f64`.
pub trait Real: Field<Real = Self> + PartialOrd {
    /// The distance from 1 to the next number.
    const EPSILON: Self;
    /// The smallest number whose reciprocal is finite.
    const SAFE_MIN: Self;
    const INFINITY: Self;
    const NAN: Self;

    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn copysign(self, sign: Self) -> Self;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    /// The larger number, or the one that is not NaN.
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
}

macro_rules! real {
    ($T:ident) => {
        impl Field for $T {
            type Real = $T;

            const ZERO: $T = 0.0;
            const ONE: $T = 1.0;
            const IS_COMPLEX: bool = false;

            #[inline(always)]
            fn from_real(re: $T) -> $T {
                re
            }
            #[inline(always)]
            fn from_parts(re: $T, _im: $T) -> $T {
                re
            }
            #[inline(always)]
            fn re(self) -> $T {
                self
            }
            #[inline(always)]
            fn im(self) -> $T {
                0.0
            }
            #[inline(always)]
            fn conj(self) -> $T {
                self
            }
            #[inline(always)]
            fn modulus(self) -> $T {
                $T::abs(self)
            }
            #[inline(always)]
            fn times(self, factor: $T) -> $T {
                self * factor
            }

            fn parts(x: &mut [$T]) -> &mut [$T] {
                x
            }

            fn multiply(alpha: $T, a: View<'_, $T>, b: View<'_, $T>, mut c: Mat<'_, $T>) {
                if c.rows() == 0 || c.columns() == 0 || a.columns() == 0 {
                    return;
                }
                let (rows, columns, stride) = (c.rows(), c.columns(), c.stride() as isize);
                // SAFETY: `c` is a unique view of these elements.
                let c = unsafe { MatMut::from_raw(c.as_mut_ptr(), rows, columns, 1, stride) };
                gemm(alpha, a.as_gemm(), b.as_gemm(), 1.0, c).expect("the shapes fit");
            }

            #[inline(always)]
            unsafe fn axpy4<I: Isa>(a: [$T; 4], x: [*const $T; 4], y: *mut $T, len: usize) {
                type V<I> = <$T as vec::Real>::Vec<I>;
                let factors = [
                    V::<I>::splat(a[0]),
                    V::<I>::splat(a[1]),
                    V::<I>::splat(a[2]),
                    V::<I>::splat(a[3]),
                ];
                let mut i = 0;
                // SAFETY: all places are below `len`.
                unsafe {
                    while i + V::<I>::SIZE <= len {
                        let mut sum = V::<I>::loadu(y.add(i));
                        sum = V::<I>::loadu(x[0].add(i)).mul_add(factors[0], sum);
                        sum = V::<I>::loadu(x[1].add(i)).mul_add(factors[1], sum);
                        sum = V::<I>::loadu(x[2].add(i)).mul_add(factors[2], sum);
                        sum = V::<I>::loadu(x[3].add(i)).mul_add(factors[3], sum);
                        sum.storeu(y.add(i));
                        i += V::<I>::SIZE;
                    }
                    while i < len {
                        let first = a[0] * *x[0].add(i) + a[1] * *x[1].add(i);
                        let second = a[2] * *x[2].add(i) + a[3] * *x[3].add(i);
                        *y.add(i) += first + second;
                        i += 1;
                    }
                }
            }

            #[inline(always)]
            unsafe fn dot1<I: Isa>(x: *const $T, y: *const $T, len: usize) -> $T {
                type V<I> = <$T as vec::Real>::Vec<I>;
                let size = V::<I>::SIZE;
                let mut sums = [V::<I>::zero(); 4];
                let mut i = 0;
                // SAFETY: all places are below `len`.
                unsafe {
                    while i + 4 * size <= len {
                        let mut k = 0;
                        while k < 4 {
                            let (x, y) = (x.add(i + k * size), y.add(i + k * size));
                            sums[k] = V::<I>::loadu(x).mul_add(V::<I>::loadu(y), sums[k]);
                            k += 1;
                        }
                        i += 4 * size;
                    }
                    let mut sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])).sum();
                    while i < len {
                        sum += *x.add(i) * *y.add(i);
                        i += 1;
                    }
                    sum
                }
            }

            #[inline(always)]
            unsafe fn dot4<I: Isa>(x: [*const $T; 4], y: *const $T, len: usize) -> [$T; 4] {
                type V<I> = <$T as vec::Real>::Vec<I>;
                let mut sums = [[V::<I>::zero(); 2]; 4];
                let size = V::<I>::SIZE;
                let mut i = 0;
                // SAFETY: all places are below `len`.
                unsafe {
                    while i + 2 * size <= len {
                        let (y0, y1) = (V::<I>::loadu(y.add(i)), V::<I>::loadu(y.add(i + size)));
                        let mut k = 0;
                        while k < 4 {
                            sums[k][0] = V::<I>::loadu(x[k].add(i)).mul_add(y0, sums[k][0]);
                            sums[k][1] = V::<I>::loadu(x[k].add(i + size)).mul_add(y1, sums[k][1]);
                            k += 1;
                        }
                        i += 2 * size;
                    }
                    let mut result = [
                        (sums[0][0] + sums[0][1]).sum(),
                        (sums[1][0] + sums[1][1]).sum(),
                        (sums[2][0] + sums[2][1]).sum(),
                        (sums[3][0] + sums[3][1]).sum(),
                    ];
                    while i < len {
                        let y = *y.add(i);
                        result[0] += *x[0].add(i) * y;
                        result[1] += *x[1].add(i) * y;
                        result[2] += *x[2].add(i) * y;
                        result[3] += *x[3].add(i) * y;
                        i += 1;
                    }
                    result
                }
            }
        }

        impl Real for $T {
            const EPSILON: $T = $T::EPSILON;
            const SAFE_MIN: $T = $T::MIN_POSITIVE;
            const INFINITY: $T = $T::INFINITY;
            const NAN: $T = $T::NAN;

            #[inline(always)]
            fn from_f64(value: f64) -> $T {
                value as $T
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self.into()
            }
            #[inline(always)]
            fn abs(self) -> $T {
                $T::abs(self)
            }
            #[inline(always)]
            fn sqrt(self) -> $T {
                $T::sqrt(self)
            }
            #[inline(always)]
            fn hypot(self, other: $T) -> $T {
                $T::hypot(self, other)
            }
            #[inline(always)]
            fn copysign(self, sign: $T) -> $T {
                $T::copysign(self, sign)
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                $T::is_finite(self)
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                $T::is_nan(self)
            }
            #[inline(always)]
            fn max(self, other: $T) -> $T {
                $T::max(self, other)
            }
            #[inline(always)]
            fn min(self, other: $T) -> $T {
                $T::min(self, other)
            }
        }

        impl Field for Complex<$T> {
            type Real = $T;

            const ZERO: Self = Complex::new(0.0, 0.0);
            const ONE: Self = Complex::new(1.0, 0.0);
            const IS_COMPLEX: bool = true;

            #[inline(always)]
            fn from_real(re: $T) -> Self {
                Complex::new(re, 0.0)
            }
            #[inline(always)]
            fn from_parts(re: $T, im: $T) -> Self {
                Complex::new(re, im)
            }
            #[inline(always)]
            fn re(self) -> $T {
                self.re
            }
            #[inline(always)]
            fn im(self) -> $T {
                self.im
            }
            #[inline(always)]
            fn conj(self) -> Self {
                Complex::new(self.re, -self.im)
            }
            #[inline(always)]
            fn modulus(self) -> $T {
                self.re.hypot(self.im)
            }
            #[inline(always)]
            fn times(self, factor: $T) -> Self {
                Complex::new(self.re * factor, self.im * factor)
            }

            fn parts(x: &mut [Self]) -> &mut [$T] {
                // SAFETY: a complex number is two real ones, one after the other.
                unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), 2 * x.len()) }
            }

            /// Four products of the real and imaginary parts, which gemm reads where they are.
            fn multiply(alpha: $T, a: View<'_, Self>, b: View<'_, Self>, mut c: Mat<'_, Self>) {
                if c.rows() == 0 || c.columns() == 0 || a.columns() == 0 {
                    return;
                }
                let (rows, columns, stride) = (c.rows(), c.columns(), 2 * c.stride() as isize);
                let c = c.as_mut_ptr().cast::<$T>();
                let ([ar, ai], [br, bi]) = (a.split_parts::<$T>(), b.split_parts::<$T>());
                let (sign_a, sign_b) =
                    (if a.is_conj() { -1.0 } else { 1.0 }, if b.is_conj() { -1.0 } else { 1.0 });
                let add = |factor: $T, a: MatRef<'_, $T>, b: MatRef<'_, $T>, part: usize| {
                    // SAFETY: `c` is a unique view, of which this is one of two parts that lie apart.
                    let c = unsafe { MatMut::from_raw(c.add(part), rows, columns, 2, stride) };
                    gemm(factor, a, b, 1.0, c).expect("the shapes fit");
                };
                add(alpha, ar, br, 0);
                add(-alpha * sign_a * sign_b, ai, bi, 0);
                add(alpha * sign_b, ar, bi, 1);
                add(alpha * sign_a, ai, br, 1);
            }

            #[inline(always)]
            unsafe fn axpy4<I: Isa>(a: [Self; 4], x: [*const Self; 4], y: *mut Self, len: usize) {
                // The compiler makes vectors of this for the instructions of the caller.
                for i in 0..len {
                    // SAFETY: all places are below `len`.
                    unsafe {
                        let (p, q, r, s) = (*x[0].add(i), *x[1].add(i), *x[2].add(i), *x[3].add(i));
                        let y = &mut *y.add(i);
                        y.re += a[0].re * p.re - a[0].im * p.im
                            + (a[1].re * q.re - a[1].im * q.im)
                            + (a[2].re * r.re - a[2].im * r.im)
                            + (a[3].re * s.re - a[3].im * s.im);
                        y.im += a[0].re * p.im
                            + a[0].im * p.re
                            + (a[1].re * q.im + a[1].im * q.re)
                            + (a[2].re * r.im + a[2].im * r.re)
                            + (a[3].re * s.im + a[3].im * s.re);
                    }
                }
            }

            #[inline(always)]
            unsafe fn dot1<I: Isa>(x: *const Self, y: *const Self, len: usize) -> Self {
                const LANES: usize = 8;
                let (mut re, mut im) = ([0.0; LANES], [0.0; LANES]);
                let whole = len - len % LANES;
                let mut i = 0;
                // SAFETY: all places are below `len`.
                unsafe {
                    while i < whole {
                        let mut lane = 0;
                        while lane < LANES {
                            let (x, y) = (*x.add(i + lane), *y.add(i + lane));
                            re[lane] += x.re * y.re + x.im * y.im;
                            im[lane] += x.re * y.im - x.im * y.re;
                            lane += 1;
                        }
                        i += LANES;
                    }
                    while i < len {
                        let (x, y) = (*x.add(i), *y.add(i));
                        re[i % LANES] += x.re * y.re + x.im * y.im;
                        im[i % LANES] += x.re * y.im - x.im * y.re;
                        i += 1;
                    }
                }
                Complex::new(sum_lanes(re), sum_lanes(im))
            }

            #[inline(always)]
            unsafe fn dot4<I: Isa>(x: [*const Self; 4], y: *const Self, len: usize) -> [Self; 4] {
                // SAFETY: passed on.
                unsafe {
                    [
                        Self::dot1::<I>(x[0], y, len),
                        Self::dot1::<I>(x[1], y, len),
                        Self::dot1::<I>(x[2], y, len),
                        Self::dot1::<I>(x[3], y, len),
                    ]
                }
            }
        }
    };
}

#[inline(always)]
fn sum_lanes<R: Add<Output = R> + Copy>(x: [R; 8]) -> R {
    ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]))
}

real!(f32);
real!(f64);
