// SPDX-License-Identifier: BSD-3-Clause

//! What a parallel region costs. `benches/reference/parallel.py` has the same benchmarks for the
//! OpenMP library of PyTorch.

#[path = "../../../benches/harness.rs"]
mod harness;

use harness::{Benchmark, serve};
use std::hint::black_box;
use torch2rust_cpu::engine::{get_num_threads, parallel_for};

fn main() {
    serve(&[
        Benchmark::new("empty_parallel_for", || {
            || {
                parallel_for(0..get_num_threads(), 1, |part| {
                    black_box(part);
                });
            }
        }),
        Benchmark::new("call_overhead", || {
            || {
                black_box(get_num_threads());
            }
        }),
    ]);
}
