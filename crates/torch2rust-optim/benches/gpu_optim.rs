// SPDX-License-Identifier: BSD-3-Clause

//! The benchmarks of `optim.rs` on `mps`. `benches/reference/gpu_optim.py` has the same for PyTorch.

#[path = "optim.rs"]
mod optim;

use optim::Place;
use optim::harness::{Benchmark, serve};
use torch2rust_gpu::mps::{self, MPS};

fn main() {
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    torch2rust_gpu::register();
    let wait = || mps::synchronize().expect("the GPU works");
    let mut benchmarks = Place { device: MPS, repeats: 1, wait }.benchmarks();
    let many = Place { device: MPS, repeats: 16, wait }.benchmarks();
    let rename =
        |benchmark: Benchmark| Benchmark { name: format!("{}_x16", benchmark.name), ..benchmark };
    benchmarks.extend(many.into_iter().map(rename));
    serve(&benchmarks);
}
