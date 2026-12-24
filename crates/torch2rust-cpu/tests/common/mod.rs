// SPDX-License-Identifier: BSD-3-Clause

//! Matrices in every memory layout, and the exact product to compare with.

#![allow(dead_code)]

pub mod levels;

use std::fmt::Debug;
use std::sync::{Mutex, MutexGuard, PoisonError};
use torch2rust_cpu::engine::{CpuCapability, get_num_threads, set_num_threads};
use torch2rust_cpu::gemm::{Float, MatMut, MatRef, gemm_on_own_kernel, gemm_with};

/// The number of threads belongs to the process, so tests that change it take turns.
pub struct Threads {
    old: usize,
    _turn: MutexGuard<'static, ()>,
}

impl Threads {
    pub fn set(count: usize) -> Threads {
        static TURN: Mutex<()> = Mutex::new(());
        let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        let old = get_num_threads();
        set_num_threads(count).unwrap();
        Threads { old, _turn: turn }
    }
}

impl Drop for Threads {
    fn drop(&mut self) {
        set_num_threads(self.old).unwrap();
    }
}

pub fn capabilities() -> Vec<CpuCapability> {
    CpuCapability::ALL.into_iter().filter(|capability| capability.is_available()).collect()
}

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Random {
        Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Uniform in `-1..1`.
    pub fn real(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 52) as f64 - 1.0
    }
}

pub trait TestFloat: Float + Debug {
    /// The largest relative error of rounding to the nearest number.
    const UNIT_ROUNDOFF: f64;
    const NAN: Self;
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn bits(self) -> u64;
}

impl TestFloat for f32 {
    const UNIT_ROUNDOFF: f64 = f32::EPSILON as f64 / 2.0;
    const NAN: f32 = f32::NAN;
    fn from_f64(value: f64) -> f32 {
        value as f32
    }
    fn to_f64(self) -> f64 {
        self.into()
    }
    fn bits(self) -> u64 {
        self.to_bits().into()
    }
}

impl TestFloat for f64 {
    const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;
    const NAN: f64 = f64::NAN;
    fn from_f64(value: f64) -> f64 {
        value
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

/// How a matrix lies in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Rows one after the other.
    Rows,
    /// Columns one after the other, as in a transposed tensor.
    Columns,
    /// Rows with unused elements between them.
    PaddedRows,
    PaddedColumns,
    /// Unused elements between all elements.
    Sparse,
    /// Both strides are negative.
    Reversed,
}

impl Layout {
    pub const ALL: [Layout; 6] = [
        Layout::Rows,
        Layout::Columns,
        Layout::PaddedRows,
        Layout::PaddedColumns,
        Layout::Sparse,
        Layout::Reversed,
    ];

    fn strides(self, rows: usize, columns: usize) -> (isize, isize) {
        let (rows, columns) = (rows.max(1) as isize, columns.max(1) as isize);
        match self {
            Layout::Rows => (columns, 1),
            Layout::Columns => (1, rows),
            Layout::PaddedRows => (columns + 3, 1),
            Layout::PaddedColumns => (1, rows + 5),
            Layout::Sparse => (3 * columns + 1, 3),
            Layout::Reversed => (-columns - 1, -1),
        }
    }
}

/// Unused elements before and after the matrix.
const MARGIN: usize = 37;

/// A matrix with guard elements around it and in its gaps.
#[derive(Clone)]
pub struct Matrix<T> {
    pub rows: usize,
    pub columns: usize,
    data: Vec<T>,
    first: usize,
    strides: (isize, isize),
}

impl<T: TestFloat> Matrix<T> {
    pub fn new(
        layout: Layout,
        rows: usize,
        columns: usize,
        guard: T,
        mut value: impl FnMut(usize, usize) -> f64,
    ) -> Matrix<T> {
        let strides = layout.strides(rows, columns);
        let extent = |n: usize, stride: isize| n.saturating_sub(1) as isize * stride;
        let corners = [extent(rows, strides.0), extent(columns, strides.1)];
        let before: isize = corners.iter().map(|c| -c.min(&0)).sum();
        let after: isize = corners.iter().map(|c| *c.max(&0)).sum();
        let mut matrix = Matrix {
            rows,
            columns,
            data: vec![guard; (before + after) as usize + 1 + 2 * MARGIN],
            first: before as usize + MARGIN,
            strides,
        };
        for i in 0..rows {
            for j in 0..columns {
                let index = matrix.index(i, j);
                matrix.data[index] = T::from_f64(value(i, j));
            }
        }
        matrix
    }

    fn index(&self, i: usize, j: usize) -> usize {
        (self.first as isize + i as isize * self.strides.0 + j as isize * self.strides.1) as usize
    }

    pub fn get(&self, i: usize, j: usize) -> T {
        self.data[self.index(i, j)]
    }

    pub fn view(&self) -> MatRef<'_, T> {
        // SAFETY: `new` made room for every element, and the matrix stays borrowed.
        unsafe {
            MatRef::from_raw(
                self.data.as_ptr().add(self.first),
                self.rows,
                self.columns,
                self.strides.0,
                self.strides.1,
            )
        }
    }

    pub fn view_mut(&mut self) -> MatMut<'_, T> {
        // SAFETY: as in `view`, and the strides keep the elements apart.
        unsafe {
            MatMut::from_raw(
                self.data.as_mut_ptr().add(self.first),
                self.rows,
                self.columns,
                self.strides.0,
                self.strides.1,
            )
        }
    }

    /// Panics unless everything but the elements of the matrix is as in `before`.
    pub fn check_guards(&self, before: &Matrix<T>, context: &str) {
        let mut is_element = vec![false; self.data.len()];
        for i in 0..self.rows {
            for j in 0..self.columns {
                is_element[self.index(i, j)] = true;
            }
        }
        for (i, (new, old)) in self.data.iter().zip(&before.data).enumerate() {
            assert!(
                is_element[i] || new.bits() == old.bits(),
                "{context}: wrote {new:?} to element {i} outside the matrix"
            );
        }
    }
}

/// A sum of products with twice the precision of `f64` (the algorithm `Dot2` of Ogita, Rump and
/// Oishi), so that it can judge `f64` kernels too.
#[derive(Default, Clone, Copy)]
pub struct ExactSum {
    sum: f64,
    error: f64,
    /// The sum of the absolute values, by which rounding errors are measured.
    pub magnitude: f64,
}

impl ExactSum {
    pub fn add_product(&mut self, a: f64, b: f64) {
        let product = a * b;
        let product_error = a.mul_add(b, -product);
        let sum = self.sum + product;
        let part = sum - self.sum;
        let sum_error = (self.sum - (sum - part)) + (product - part);
        self.sum = sum;
        if product.is_finite() && sum.is_finite() {
            self.error += product_error + sum_error;
        }
        self.magnitude += product.abs();
    }

    pub fn value(&self) -> f64 {
        self.sum + self.error
    }
}

/// `alpha * A * B + beta * C` for one element. As in BLAS, a zero `alpha` or `beta` leaves its term
/// out even if the term holds NaN.
pub fn expected<T: TestFloat>(
    (i, j): (usize, usize),
    (alpha, a, b): (f64, &Matrix<T>, &Matrix<T>),
    (beta, c): (f64, &Matrix<T>),
) -> ExactSum {
    let mut sum = ExactSum::default();
    if alpha != 0.0 {
        for l in 0..a.columns {
            sum.add_product(a.get(i, l).to_f64(), b.get(l, j).to_f64());
        }
        // Scaling by `alpha` rounds once more, which the bound allows for.
        let scaled = ExactSum {
            sum: sum.sum * alpha,
            error: sum.error * alpha + sum.sum.mul_add(alpha, -(sum.sum * alpha)),
            magnitude: sum.magnitude * alpha.abs(),
        };
        sum = scaled;
        if !sum.sum.is_finite() {
            sum.error = 0.0;
        }
    }
    if beta != 0.0 {
        sum.add_product(beta, c.get(i, j).to_f64());
    }
    sum
}

/// Multiplies with one kernel level and checks every element.
///
/// A sum of `k` products has a relative error of at most `γ(k) = k u / (1 - k u)` in terms of the
/// absolute values, in any order of addition and with or without fused operations (Higham, Accuracy
/// and Stability of Numerical Algorithms, section 3.1). Scaling by `alpha` and `beta` and adding `C`
/// add at most four roundings, and each block of `k` one more, which is less than one per product.
/// Underflow adds less than the smallest normal number per operation.
pub fn check_product<T: TestFloat>(
    capability: CpuCapability,
    [a, b, c]: [&Matrix<T>; 3],
    (alpha, beta): (f64, f64),
    is_exact: bool,
    context: &str,
) {
    let mut results = vec![c.clone()];
    let (alpha_t, beta_t) = (T::from_f64(alpha), T::from_f64(beta));
    gemm_with(capability, alpha_t, a.view(), b.view(), beta_t, results[0].view_mut()).unwrap();
    // A level may leave a shape to other kernels. Its own must be right as well.
    let is_supported = alpha == 1.0 && (beta == 0.0 || beta == 1.0) && c.strides.1 == 1;
    if is_supported && c.rows * c.columns * a.columns > 0 {
        let mut result = c.clone();
        let view = result.view_mut();
        gemm_on_own_kernel(capability, a.view(), b.view(), beta == 1.0, view).unwrap();
        results.push(result);
    }
    for result in &results {
        result.check_guards(c, context);
    }
    let roundings = (2 * a.columns + 4) as f64 * T::UNIT_ROUNDOFF;
    let gamma = if is_exact { 0.0 } else { roundings / (1.0 - roundings) };
    for i in 0..c.rows {
        for j in 0..c.columns {
            let sum = expected((i, j), (alpha, a, b), (beta, c));
            let expected = sum.value();
            for result in &results {
                let actual = result.get(i, j).to_f64();
                let is_right = if expected.is_finite() {
                    (actual - expected).abs() <= gamma * sum.magnitude
                } else {
                    actual == expected || actual.is_nan() && expected.is_nan()
                };
                assert!(is_right, "{context}: ({i}, {j}) is {actual:e}, expected {expected:e}");
            }
        }
    }
}
