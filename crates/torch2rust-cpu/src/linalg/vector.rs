// SPDX-License-Identifier: BSD-3-Clause

//! Sums of vectors, and products of matrices with vectors.
//!
//! The large ones are divided among threads so that each number has one owner that computes it alone.
//! So the results do not depend on how many threads there are.

use super::field::{Field, Real};
use super::matrix::{Mat, View};
use crate::engine::parallel_for;
use crate::native::cpu::vec::{Isa, Kernel, with_isa};
use torch2rust_c10::SharedPtr;

/// How many multiplications are worth another thread.
const WORK_PER_THREAD: usize = 1 << 16;

/// A multiple of the lanes of all vectors.
const ROWS: usize = 64;

/// How many rows or columns of this length a thread should get at least.
fn grain(length: usize) -> usize {
    (WORK_PER_THREAD / length.max(1)).max(8)
}

struct Axpy<'a, T> {
    a: T,
    x: &'a [T],
    y: &'a mut [T],
}

impl<T: Field> Kernel for Axpy<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        for (y, x) in self.y.iter_mut().zip(self.x) {
            *y = *y + self.a * *x;
        }
    }
}

/// `y += a * x`
pub fn axpy<T: Field>(a: T, x: &[T], y: &mut [T]) {
    assert!(x.len() == y.len());
    with_isa(Axpy { a, x, y });
}

struct Dot<'a, T>(&'a [T], &'a [T]);

impl<T: Field> Kernel for Dot<'_, T> {
    type Output = T;

    #[inline(always)]
    fn run<I: Isa>(self) -> T {
        // SAFETY: `dot` has checked that the lengths are equal.
        unsafe { T::dot1::<I>(self.0.as_ptr(), self.1.as_ptr(), self.0.len()) }
    }
}

/// `conj(x) . y`
pub fn dot<T: Field>(x: &[T], y: &[T]) -> T {
    assert!(x.len() == y.len());
    if x.len() < 16 {
        return x.iter().zip(y).fold(T::ZERO, |sum, (x, y)| sum + x.conj() * *y);
    }
    with_isa(Dot(x, y))
}

pub fn scale<T: Field>(x: &mut [T], factor: T) {
    for x in x {
        *x = *x * factor;
    }
}

/// The Euclidean norm, without overflow or loss of small numbers in between.
pub fn norm<T: Field>(x: &[T]) -> T::Real {
    let square = dot(x, x).re();
    // Where squares are exact enough, nothing more is needed.
    let small = T::Real::SAFE_MIN / T::Real::EPSILON;
    if square.is_finite() && square >= small {
        return square.sqrt();
    }
    let mut largest = T::Real::ZERO;
    for x in x {
        for part in [x.re().abs(), x.im().abs()] {
            if part.is_nan() {
                return T::Real::NAN;
            }
            largest = largest.max(part);
        }
    }
    if largest == T::Real::ZERO || !largest.is_finite() {
        return largest;
    }
    let mut sum = T::Real::ZERO;
    for x in x {
        let (re, im) = (x.re() / largest, x.im() / largest);
        sum = sum + re * re + im * im;
    }
    largest * sum.sqrt()
}

/// `y += A x` for the columns of `A`, one part of the rows.
struct Gemv<'a, T> {
    a: *const T,
    stride: usize,
    x: &'a [T],
    y: &'a mut [T],
}

impl<T: Field> Kernel for Gemv<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let len = self.y.len();
        let mut j = 0;
        while j < self.x.len() {
            let count = (self.x.len() - j).min(4);
            let (mut factors, mut columns) =
                ([T::ZERO; 4], [self.a.wrapping_add(j * self.stride); 4]);
            for k in 0..count {
                factors[k] = self.x[j + k];
                columns[k] = self.a.wrapping_add((j + k) * self.stride);
            }
            if count == 4 {
                // SAFETY: `gemv` has checked that these columns have as many rows as `y`.
                unsafe { T::axpy4::<I>(factors, columns, self.y.as_mut_ptr(), len) };
            } else {
                for k in 0..count {
                    // SAFETY: as above.
                    let column = unsafe { std::slice::from_raw_parts(columns[k], len) };
                    for (y, a) in self.y.iter_mut().zip(column) {
                        *y = *y + factors[k] * *a;
                    }
                }
            }
            j += count;
        }
    }
}

/// `y += A x` for a matrix whose rows are neighbours.
pub fn gemv<T: Field>(a: View<'_, T>, x: &[T], y: &mut [T]) {
    let (data, stride) = a.by_columns().expect("the matrix is stored by columns");
    assert!(a.rows() == y.len() && a.columns() == x.len());
    if x.is_empty() || y.is_empty() {
        return;
    }
    let (data, out) =
        (SharedPtr::new(data.cast_mut().cast()), SharedPtr::new(y.as_mut_ptr().cast()));
    // Blocks with fixed borders, because the end of a block is rounded in another way.
    let blocks = y.len().div_ceil(ROWS);
    parallel_for(0..blocks, grain(x.len()).div_ceil(ROWS), |blocks| {
        let rows = blocks.start * ROWS..y.len().min(blocks.end * ROWS);
        // SAFETY: each thread has rows of its own, which lie in the matrix and in `y`.
        let (a, y) = unsafe {
            let y = out.get().cast::<T>().add(rows.start);
            (
                data.get().cast::<T>().add(rows.start).cast_const(),
                std::slice::from_raw_parts_mut(y, rows.len()),
            )
        };
        with_isa(Gemv { a, stride, x, y });
    });
}

/// `y += A^H x` for the rows of `A`, one part of the columns.
struct GemvAdjoint<'a, T> {
    a: *const T,
    stride: usize,
    x: &'a [T],
    y: &'a mut [T],
}

impl<T: Field> Kernel for GemvAdjoint<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let mut j = 0;
        while j < self.y.len() {
            let count = (self.y.len() - j).min(4);
            let mut columns = [self.a.wrapping_add(j * self.stride); 4];
            for (k, column) in columns[..count].iter_mut().enumerate() {
                *column = self.a.wrapping_add((j + k) * self.stride);
            }
            // SAFETY: `gemv_adjoint` has checked that these columns have as many rows as `x`.
            let sums = unsafe { T::dot4::<I>(columns, self.x.as_ptr(), self.x.len()) };
            for (k, &sum) in sums[..count].iter().enumerate() {
                self.y[j + k] = self.y[j + k] + sum;
            }
            j += count;
        }
    }
}

/// `y += A^H x` for a matrix whose rows are neighbours.
pub fn gemv_adjoint<T: Field>(a: View<'_, T>, x: &[T], y: &mut [T]) {
    let (data, stride) = a.by_columns().expect("the matrix is stored by columns");
    assert!(a.rows() == x.len() && a.columns() == y.len());
    if x.is_empty() || y.is_empty() {
        return;
    }
    let (data, out) =
        (SharedPtr::new(data.cast_mut().cast()), SharedPtr::new(y.as_mut_ptr().cast()));
    parallel_for(0..y.len(), grain(x.len()), |columns| {
        // SAFETY: each thread has columns of its own, which lie in the matrix and in `y`.
        let (a, y) = unsafe {
            let y = out.get().cast::<T>().add(columns.start);
            (
                data.get().cast::<T>().add(columns.start * stride).cast_const(),
                std::slice::from_raw_parts_mut(y, columns.len()),
            )
        };
        with_isa(GemvAdjoint { a, stride, x, y });
    });
}

/// `A += x y^H`
pub fn rank_one<T: Field>(mut a: Mat<'_, T>, x: &[T], y: &[T]) {
    assert!(a.rows() == x.len() && a.columns() == y.len());
    let (rows, stride) = (a.rows(), a.stride());
    let data = SharedPtr::new(a.as_mut_ptr().cast());
    parallel_for(0..y.len(), grain(rows), |columns| {
        for j in columns {
            // SAFETY: each thread has columns of its own.
            let column = unsafe {
                std::slice::from_raw_parts_mut(data.get().cast::<T>().add(j * stride), rows)
            };
            axpy(y[j].conj(), x, column);
        }
    });
}
