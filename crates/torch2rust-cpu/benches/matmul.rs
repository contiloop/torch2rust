// SPDX-License-Identifier: BSD-3-Clause

//! Products of matrices and vectors. `benches/reference/matmul.py` has the same benchmarks for PyTorch.

#[path = "../../../benches/harness.rs"]
mod harness;

use harness::{Benchmark, serve};
use torch2rust_cpu::gemm::{BatchMut, BatchRef, Float, MatMut, MatRef, bmm, gemm};

/// Uniform in `0..1`, as `torch.rand`.
fn random<T: Float>(len: usize, from_f32: fn(f32) -> T) -> Vec<T> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1 << 24) as f32
    };
    (0..len).map(|_| from_f32(next())).collect()
}

/// `transposed` names the operands that are views of a transposed matrix.
fn mm<T: Float>(
    name: impl Into<String>,
    (m, k, n): (usize, usize, usize),
    transposed: &'static str,
    from_f32: fn(f32) -> T,
) -> Benchmark {
    fn view<T>(data: &[T], rows: usize, columns: usize, is_transposed: bool) -> MatRef<'_, T> {
        if is_transposed {
            MatRef::new(data, columns, rows, rows, 1).expect("it fits").t()
        } else {
            MatRef::new(data, rows, columns, columns, 1).expect("it fits")
        }
    }
    Benchmark::new(name, move || {
        let (a, b) = (random(m * k, from_f32), random(k * n, from_f32));
        let mut c = vec![T::ZERO; m * n];
        move || {
            let a = view(&a, m, k, transposed.contains('a'));
            let b = view(&b, k, n, transposed.contains('b'));
            let c = MatMut::new(&mut c, m, n, n, 1).expect("it fits");
            gemm(T::ONE, a, b, T::ZERO, c).expect("the shapes match");
        }
    })
}

/// `count` products of square matrices.
fn batch(name: &str, count: usize, size: usize) -> Benchmark {
    Benchmark::new(name, move || {
        let len = size * size;
        let (a, b) = (random(count * len, |x| x), random(count * len, |x| x));
        let mut c = vec![0f32; count * len];
        move || {
            let view =
                |data| BatchRef::new(data, (count, len), size, size, size, 1).expect("it fits");
            let c = BatchMut::new(&mut c, (count, len), size, size, size, 1).expect("it fits");
            bmm(1.0, view(&a), view(&b), 0.0, c).expect("the shapes match");
        }
    })
}

fn main() {
    let f32 = |name: &str, shape, transposed| mm(name, shape, transposed, |x| x);
    let square = |size| mm(format!("f32_{size}"), (size, size, size), "", |x: f32| x);
    let square_f64 = |size| mm(format!("f64_{size}"), (size, size, size), "", f64::from);
    let mut benchmarks: Vec<Benchmark> =
        [1, 16, 32, 64, 128, 256, 512, 1024, 2048].into_iter().map(square).collect();
    benchmarks.extend([
        square_f64(64),
        square_f64(512),
        // The products of a training step of the MNIST example: 64 images, 128 hidden units.
        f32("mnist_forward_1", (64, 784, 128), "b"),
        f32("mnist_forward_2", (64, 128, 10), "b"),
        f32("mnist_backward_2", (10, 64, 128), "a"),
        f32("mnist_backward_hidden", (64, 10, 128), ""),
        f32("mnist_backward_1", (128, 64, 784), "a"),
        batch("bmm_32x64", 32, 64),
        // A matrix with one column is a vector.
        f32("mv_64", (64, 64, 1), ""),
        f32("mv_512", (512, 512, 1), ""),
        f32("mv_512_transposed", (512, 512, 1), "a"),
        f32("mv_2048", (2048, 2048, 1), ""),
        f32("mv_2048_transposed", (2048, 2048, 1), "a"),
        f32("dot_4096", (1, 4096, 1), ""),
        f32("dot_1048576", (1, 1048576, 1), ""),
    ]);
    serve(&benchmarks);
}
