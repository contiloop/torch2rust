// SPDX-License-Identifier: BSD-3-Clause

//! A program with very many combinations of commands. It has a process of its own, because the limit
//! counts for the whole process.

mod common;

use common::{MPS, has_gpu};
use std::time::Instant;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::Result;
use torch2rust_gpu::commands::try_counts;

type Function = fn(&Tensor) -> Result<Tensor>;

/// No kernel is compiled for a combination that comes up only a few times, and there is a limit for those
/// that come up often. The program never waits for one, and ends while others are still compiled.
#[test]
fn the_number_of_compiled_kernels_has_a_limit() {
    if !has_gpu() {
        return;
    }
    let functions: [Function; 7] = [
        ops::sin::call,
        ops::cos::call,
        ops::neg::call,
        ops::abs::call,
        ops::tanh::call,
        ops::sigmoid::call,
        ops::exp::call,
    ];
    let x = Tensor::from_vec((0..100).map(|i| i as f32 / 100.0).collect(), [100]).to(MPS);
    let chain = |number: usize| {
        let mut y = functions[number % 7](&x).unwrap();
        y = functions[number / 7 % 7](&y).unwrap();
        y = functions[number / 49](&y).unwrap();
        y.to_vec::<f32>()
    };
    let expected: Vec<Vec<f32>> = (0..343).map(chain).collect();
    // The separate kernels are ready now.
    assert_eq!(try_counts(MPS).unwrap().combinations, 0);
    let start = Instant::now();
    for _ in 0..8 {
        for (number, expected) in expected.iter().enumerate() {
            assert_eq!(chain(number), *expected);
        }
    }
    let counts = try_counts(MPS).unwrap();
    println!("{counts:?} after {:?}", start.elapsed());
    assert_eq!(counts.combinations, 256);
}
