// SPDX-License-Identifier: BSD-3-Clause

//! Systems of equations with a triangular matrix (Golub and Van Loan, section 3.1).

use super::field::Field;
use super::matrix::{Mat, View};
use super::vector::gemv;
use crate::engine::parallel_for;
use crate::native::cpu::vec::{Isa, Kernel, with_isa};
use torch2rust_c10::SharedPtr;

/// Up to this size, a system is solved by substitution.
const BASE: usize = 24;

/// Which triangle holds the matrix, and whether its diagonal is all ones.
#[derive(Clone, Copy)]
pub struct Triangle {
    pub upper: bool,
    pub unit: bool,
}

/// `A X = B`, where `X` replaces `B`.
pub fn solve_left<T: Field>(a: View<'_, T>, triangle: Triangle, b: Mat<'_, T>) {
    let n = a.rows();
    assert!(n == a.columns() && n == b.rows());
    if n == 0 || b.columns() == 0 {
        return;
    }
    if n <= BASE {
        return substitute(a, triangle, b);
    }
    let half = n / 2;
    let (first, last) = (a.block((0, 0), half, half), a.block((half, half), n - half, n - half));
    let (mut b1, mut b2) = b.split_rows(half);
    let minus = -<T::Real as Field>::ONE;
    if triangle.upper {
        solve_left(last, triangle, b2.rb());
        T::multiply(minus, a.block((0, half), half, n - half), b2.view(), b1.rb());
        solve_left(first, triangle, b1);
    } else {
        solve_left(first, triangle, b1.rb());
        T::multiply(minus, a.block((half, 0), n - half, half), b1.view(), b2.rb());
        solve_left(last, triangle, b2);
    }
}

/// A small triangle with its columns next to each other, and several columns of `B`.
struct Substitution<'a, T> {
    a: &'a [[T; BASE]; BASE],
    triangle: Triangle,
    b: Mat<'a, T>,
}

impl<T: Field> Kernel for Substitution<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(mut self) {
        let n = self.b.rows();
        for j in 0..self.b.columns() {
            let x = self.b.column_mut(j);
            for step in 0..n {
                let k = if self.triangle.upper { n - 1 - step } else { step };
                let column = &self.a[k];
                if !self.triangle.unit {
                    x[k] = x[k] / column[k];
                }
                let factor = x[k];
                let rest = if self.triangle.upper { 0..k } else { k + 1..n };
                for (x, a) in x[rest.clone()].iter_mut().zip(&column[rest]) {
                    *x = *x - factor * *a;
                }
            }
        }
    }
}

fn substitute<T: Field>(a: View<'_, T>, triangle: Triangle, mut b: Mat<'_, T>) {
    let n = a.rows();
    let mut dense = [[T::ZERO; BASE]; BASE];
    for (k, column) in dense.iter_mut().enumerate().take(n) {
        let rows = if triangle.upper { 0..k + 1 } else { k..n };
        for i in rows {
            column[i] = a.at(i, k);
        }
    }
    let (columns, stride) = (b.columns(), b.stride());
    let data = SharedPtr::new(b.as_mut_ptr().cast());
    parallel_for(0..columns, (1 << 17) / (n * n), |part| {
        // SAFETY: each thread has columns of its own.
        let b = unsafe {
            let first = data.get().cast::<T>().add(part.start * stride);
            Mat::from_raw(first, n, part.len(), stride)
        };
        with_isa(Substitution { a: &dense, triangle, b });
    });
}

/// `X A = B`, where `X` replaces `B`.
pub fn solve_right<T: Field>(a: View<'_, T>, triangle: Triangle, b: Mat<'_, T>) {
    let n = a.rows();
    assert!(n == a.columns() && n == b.columns());
    if n == 0 || b.rows() == 0 {
        return;
    }
    if n <= BASE {
        return substitute_right(a, triangle, b);
    }
    let half = n / 2;
    let (first, last) = (a.block((0, 0), half, half), a.block((half, half), n - half, n - half));
    let (mut b1, mut b2) = b.split_columns(half);
    let minus = -<T::Real as Field>::ONE;
    if triangle.upper {
        solve_right(first, triangle, b1.rb());
        T::multiply(minus, b1.view(), a.block((0, half), half, n - half), b2.rb());
        solve_right(last, triangle, b2);
    } else {
        solve_right(last, triangle, b2.rb());
        T::multiply(minus, b2.view(), a.block((half, 0), n - half, half), b1.rb());
        solve_right(first, triangle, b1);
    }
}

fn substitute_right<T: Field>(a: View<'_, T>, triangle: Triangle, mut b: Mat<'_, T>) {
    let n = a.rows();
    let mut factors = [T::ZERO; BASE];
    for step in 0..n {
        let j = if triangle.upper { step } else { n - 1 - step };
        // The columns that are solved already.
        let (first, count) = if triangle.upper { (0, j) } else { (j + 1, n - 1 - j) };
        for (k, factor) in factors[..count].iter_mut().enumerate() {
            *factor = -a.at(first + k, j);
        }
        let (before, mut rest) = b.rb().split_columns(j);
        let (mut own, after) = rest.rb().split_columns(1);
        let solved = if triangle.upper { before } else { after };
        let x = own.column_mut(0);
        gemv(solved.view(), &factors[..count], x);
        if !triangle.unit {
            let pivot = a.at(j, j);
            for x in x {
                *x = *x / pivot;
            }
        }
    }
}
