// SPDX-License-Identifier: BSD-3-Clause

//! Products of matrices on `mps`. `benches/reference/gpu_matmul.py` has the same benchmarks for
//! PyTorch.

#[path = "../../../benches/harness.rs"]
mod harness;

use harness::{Benchmark, serve};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::Result;
use torch2rust_gpu::mps::{self, MPS};

fn random(sizes: &[i64]) -> Tensor {
    ops::rand::call(sizes, None, None, Some(MPS), None).expect("there is a GPU")
}

/// A call makes `count` products and waits for the GPU. `transposed` names the operands that are
/// views of a transposed matrix.
fn mm(name: &str, [m, k, n]: [i64; 3], transposed: &'static str, count: usize) -> Benchmark {
    let name = if count > 1 { format!("{name}_x{count}") } else { name.to_owned() };
    Benchmark::new(name, move || {
        let make = |rows, columns, is_transposed| -> Result<Tensor> {
            if is_transposed {
                ops::t::call(&random(&[columns, rows]))
            } else {
                Ok(random(&[rows, columns]))
            }
        };
        let a = make(m, k, transposed.contains('a')).expect("it is a matrix");
        let b = make(k, n, transposed.contains('b')).expect("it is a matrix");
        move || {
            for _ in 0..count {
                ops::mm::call(&a, &b).expect("the shapes match");
            }
            mps::synchronize().expect("the GPU works");
        }
    })
}

fn bmm(count: i64, size: i64) -> Benchmark {
    Benchmark::new(format!("bmm_{count}x{size}_x16"), move || {
        let (a, b) = (random(&[count, size, size]), random(&[count, size, size]));
        move || {
            for _ in 0..16 {
                ops::bmm::call(&a, &b).expect("the shapes match");
            }
            mps::synchronize().expect("the GPU works");
        }
    })
}

fn main() {
    torch2rust_gpu::register();
    let square = |size: i64| {
        let count = if size < 512 { 16 } else { 1 };
        mm(&format!("f32_{size}"), [size; 3], "", count)
    };
    let mut benchmarks: Vec<Benchmark> =
        [64, 128, 256, 512, 1024, 2048].into_iter().map(square).collect();
    benchmarks.extend([
        mm("f32_1000", [1000; 3], "", 1),
        mm("f32_2048_transposed", [2048; 3], "ab", 1),
        mm("mnist_forward_1", [64, 784, 128], "b", 16),
        mm("mnist_forward_2", [64, 128, 10], "b", 16),
        mm("mnist_backward_2", [10, 64, 128], "a", 16),
        mm("mnist_backward_hidden", [64, 10, 128], "", 16),
        mm("mnist_backward_1", [128, 64, 784], "a", 16),
        bmm(32, 64),
        bmm(256, 16),
        mm("matrix_vector", [2048, 2048, 1], "", 16),
        mm("vector_matrix", [1, 2048, 2048], "", 16),
    ]);
    serve(&benchmarks);
}
