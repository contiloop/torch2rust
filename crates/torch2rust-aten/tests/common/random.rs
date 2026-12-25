// SPDX-License-Identifier: BSD-3-Clause

//! Random choices for tests that try many arrangements. The same seed gives the same tests.

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Element, Scalar};

/// `splitmix64`.
pub struct Choices(u64);

impl Choices {
    pub fn new(seed: u64) -> Choices {
        Choices(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number below `n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

/// A tensor of the given shape whose dimensions lie in memory in a random order, some of them with
/// gaps. The elements of its storage count up from 0.
pub fn scattered<T: Element>(sizes: &[i64], choices: &mut Choices) -> Tensor {
    let mut order: Vec<usize> = (0..sizes.len()).rev().collect();
    if choices.chance(50) {
        choices.shuffle(&mut order);
    }
    let mut strides = vec![0; sizes.len()];
    let mut extent = 1;
    for dim in order {
        if choices.chance(20) {
            extent *= 2;
        }
        strides[dim] = extent;
        extent *= sizes[dim].max(1);
    }
    let offset = if choices.chance(30) { 3 } else { 0 };
    let data: Vec<T> = (0..extent + offset).map(|i| T::from_scalar(Scalar::Long(i))).collect();
    let storage = Tensor::from_slice(&data, [extent + offset]);
    ops::as_strided::call(&storage, sizes, &strides, Some(offset)).unwrap()
}
