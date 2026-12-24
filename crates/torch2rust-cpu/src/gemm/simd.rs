// SPDX-License-Identifier: BSD-3-Clause

//! The block kernel for processors with ordinary vectors, written once for all vector types.
//!
//! It keeps a tile of `C` in registers, multiplies vectors of `B` with single values of `A`, and
//! adds the products. The values of `A` are loaded one by one, so its rows may be anywhere, and `A`
//! is not packed unless its rows lie far apart in memory.

use super::kernel::{Block, prefetch};
use super::{Float, Numeric};

/// A vector of `LANES` values.
///
/// # Safety
/// `load` and `store` access exactly `LANES` values, and the `first` versions exactly `count`, which
/// is between 1 and `LANES`. `load_factor` reads one value.
pub unsafe trait Simd: Copy {
    type Element: Float;
    const LANES: usize;
    unsafe fn load(from: *const Self::Element) -> Self;
    unsafe fn load_first(from: *const Self::Element, count: usize) -> Self;
    unsafe fn store(self, to: *mut Self::Element);
    unsafe fn store_first(self, to: *mut Self::Element, count: usize);
    fn splat(value: Self::Element) -> Self;
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    /// Loads one value to multiply vectors with.
    unsafe fn load_factor(from: *const Self::Element) -> Self::Element {
        // SAFETY: the caller vouches for the value.
        unsafe { *from }
    }
    /// `self + a * factor`
    fn add_product(self, a: Self, factor: Self::Element) -> Self;
    /// `self + a * b`
    fn add_vector_product(self, a: Self, b: Self) -> Self;
    /// The sum of the lanes.
    fn sum(self) -> Self::Element;
}

/// A tile of `R` rows and `C` vectors. The last vector holds `last` columns if `CUT`, and is whole
/// otherwise.
///
/// # Safety
/// The requirements of [`Block`] hold for the part of the block that starts at the pointers.
#[inline(always)]
unsafe fn tile<S: Simd, const R: usize, const C: usize, const CUT: bool>(
    block: &Block<S::Element>,
    a: *const S::Element,
    b: *const S::Element,
    c: *mut S::Element,
    last: usize,
) {
    if block.prefetch != 0 {
        for i in 0..R {
            for j in 0..C {
                // SAFETY: each vector of the tile has at least one element.
                unsafe { prefetch(c.offset(i as isize * block.c_row).add(j * S::LANES)) };
            }
        }
    }
    let mut sums = [[S::splat(S::Element::ZERO); C]; R];
    let (mut a, mut b) = (a, b);
    for _ in 0..block.k {
        // SAFETY: the values belong to the tile, for which the caller vouches. The pointers move
        // on after the last `k` as well, but are not used then.
        unsafe {
            let mut row = [S::splat(S::Element::ZERO); C];
            for (j, vector) in row.iter_mut().enumerate() {
                let from = b.add(j * S::LANES);
                *vector = if j + 1 < C || !CUT { S::load(from) } else { S::load_first(from, last) };
            }
            for (i, sums) in sums.iter_mut().enumerate() {
                let factor = S::load_factor(a.offset(i as isize * block.a_lane));
                for (sum, vector) in sums.iter_mut().zip(row) {
                    *sum = sum.add_product(vector, factor);
                }
            }
            a = a.wrapping_offset(block.a_k);
            b = b.wrapping_offset(block.b_k);
        }
    }
    let alpha = S::splat(block.alpha);
    for (i, sums) in sums.into_iter().enumerate() {
        for (j, mut sum) in sums.into_iter().enumerate() {
            if block.scale != 0 {
                sum = sum.mul(alpha);
            }
            // SAFETY: as above. The caller lets this thread alone use these elements of `C`.
            unsafe {
                let to = c.offset(i as isize * block.c_row).add(j * S::LANES);
                if j + 1 < C || !CUT {
                    if block.accumulate != 0 {
                        sum = sum.add(S::load(to));
                    }
                    sum.store(to);
                } else {
                    if block.accumulate != 0 {
                        sum = sum.add(S::load_first(to, last));
                    }
                    sum.store_first(to, last);
                }
            }
        }
    }
}

/// Computes a block with tiles of up to `R` rows and `C` vectors.
///
/// # Safety
/// The requirements of [`Block`] hold.
#[inline(always)]
pub unsafe fn block<S: Simd, const R: usize, const C: usize>(block: &Block<S::Element>) {
    const { assert!(R <= 12 && C <= 3) };
    let width = C * S::LANES;
    // Operands that are read in place can be divided as we like.
    let is_a_divisible = block.a_panel == R as isize * block.a_lane;
    let is_b_divisible = block.b_panel == width as isize;
    let mut first_column = 0;
    while first_column < block.n {
        let left = (block.n - first_column).div_ceil(S::LANES);
        // Two medium tiles use the arithmetic units better than a large and a tiny one.
        let vectors = if is_b_divisible && left == C + 1 { left.div_ceil(2) } else { left.min(C) };
        let columns = (vectors * S::LANES).min(block.n - first_column);
        let last = columns - (vectors - 1) * S::LANES;
        let mut first_row = 0;
        while first_row < block.m {
            let left = block.m - first_row;
            let rows = if is_a_divisible && left > R && left < 2 * R {
                left.div_ceil(2)
            } else {
                left.min(R)
            };
            // SAFETY: the tile lies in the block, so the caller's promise covers it.
            unsafe {
                let a = if is_a_divisible {
                    block.a.offset(first_row as isize * block.a_lane)
                } else {
                    block.a.offset((first_row / R) as isize * block.a_panel)
                };
                let b = if is_b_divisible {
                    block.b.add(first_column)
                } else {
                    block.b.offset((first_column / width) as isize * block.b_panel)
                };
                let c = block.c.offset(first_row as isize * block.c_row).add(first_column);
                macro_rules! dispatch {
                    ($cut:literal: $($r:literal)*) => {
                        match (rows, vectors) {
                            $(
                                ($r, 1) if $r <= R => {
                                    tile::<S, $r, 1, $cut>(block, a, b, c, last)
                                }
                                ($r, 2) if $r <= R && C >= 2 => {
                                    tile::<S, $r, 2, $cut>(block, a, b, c, last)
                                }
                                ($r, 3) if $r <= R && C >= 3 => {
                                    tile::<S, $r, 3, $cut>(block, a, b, c, last)
                                }
                            )*
                            _ => unreachable!("a tile has at most {R} rows and {C} vectors"),
                        }
                    };
                }
                if last == S::LANES {
                    dispatch!(false: 1 2 3 4 5 6 7 8 9 10 11 12);
                } else {
                    dispatch!(true: 1 2 3 4 5 6 7 8 9 10 11 12);
                }
            }
            first_row += rows;
        }
        first_column += columns;
    }
}
