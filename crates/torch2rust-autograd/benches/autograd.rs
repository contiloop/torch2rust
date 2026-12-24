// SPDX-License-Identifier: BSD-3-Clause

//! Recording and computing gradients. `benches/reference/autograd.py` has the same benchmarks for
//! PyTorch.

#[path = "../../../benches/harness.rs"]
mod harness;

use harness::{Benchmark, serve};
use std::hint::black_box;
use torch2rust_aten::options::AddInplaceOpts;
use torch2rust_aten::{BackwardOpts, Tensor, functions, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::Scalar;

fn rand(size: &[i64]) -> Tensor {
    functions::rand(size)
}

fn leaf(size: &[i64]) -> Tensor {
    rand(size).requires_grad_()
}

fn bench<R: 'static, F: FnMut() -> R + 'static>(
    name: impl Into<String>,
    prepare: impl Fn() -> F + 'static,
) -> Benchmark {
    Benchmark::new(name, move || {
        let mut call = prepare();
        move || {
            black_box(call());
        }
    })
}

/// A hundred operators on ten elements.
fn chain(x: &Tensor, w: &Tensor, b: &Tensor) -> Tensor {
    let mut y = x.shallow_clone();
    for _ in 0..25 {
        y = (&(&y * w) + b).relu().sigmoid();
    }
    y
}

/// The network of the MNIST example with a batch and its labels.
struct Network {
    parameters: [Tensor; 4],
    x: Tensor,
    labels: Tensor,
}

impl Network {
    fn new() -> Network {
        let labels: Vec<i64> = (0..64).map(|i| i % 10).collect();
        let parameter = |size: &[i64]| ((rand(size) - 0.5) * 0.1).requires_grad_();
        Network {
            parameters: [
                parameter(&[128, 784]),
                parameter(&[128]),
                parameter(&[10, 128]),
                parameter(&[10]),
            ],
            x: rand(&[64, 784]),
            labels: Tensor::from_slice(&labels, [64]),
        }
    }

    fn loss(&self) -> Tensor {
        let [w1, b1, w2, b2] = &self.parameters;
        let hidden = ops::linear::call(&self.x, w1, Some(b1)).unwrap().relu();
        let logits = ops::linear::call(&hidden, w2, Some(b2)).unwrap();
        ops::cross_entropy_loss::call(&logits, &self.labels, None, 1, -100, 0.0).unwrap()
    }
}

fn main() {
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    let mut benchmarks = Vec::new();
    for size in [1, 10_000] {
        benchmarks.push(bench(format!("mul_{size}"), move || {
            let (x, y) = (rand(&[size]), rand(&[size]));
            move || &x * &y
        }));
        benchmarks.push(bench(format!("mul_recorded_{size}"), move || {
            let (x, y) = (leaf(&[size]), leaf(&[size]));
            move || &x * &y
        }));
        benchmarks.push(bench(format!("mul_no_grad_{size}"), move || {
            let (x, y) = (leaf(&[size]), leaf(&[size]));
            move || {
                let _guard = no_grad();
                &x * &y
            }
        }));
    }
    benchmarks.push(bench("backward_of_mul_1", || {
        let (x, y) = (leaf(&[1]), leaf(&[1]));
        move || {
            (&x * &y).backward();
            x.set_grad(None);
            y.set_grad(None);
        }
    }));
    benchmarks.push(bench("chain_of_100_forward", || {
        let (x, w, b) = (leaf(&[10]), leaf(&[10]), leaf(&[10]));
        move || chain(&x, &w, &b)
    }));
    benchmarks.push(bench("chain_of_100", || {
        let leaves = [leaf(&[10]), leaf(&[10]), leaf(&[10])];
        let ones = functions::ones([10]);
        move || {
            let [x, w, b] = &leaves;
            let gradient = Some(&ones);
            chain(x, w, b).backward_opts(BackwardOpts { gradient, ..BackwardOpts::default() });
            leaves.iter().for_each(|leaf| leaf.set_grad(None));
        }
    }));
    benchmarks.push(bench("mnist_forward", || {
        let network = Network::new();
        move || network.loss()
    }));
    benchmarks.push(bench("mnist_forward_backward", || {
        let network = Network::new();
        move || {
            network.loss().backward();
            network.parameters.iter().for_each(|p| p.set_grad(None));
        }
    }));
    benchmarks.push(bench("mnist_accumulating", || {
        let network = Network::new();
        move || network.loss().backward()
    }));
    // With the update of plain gradient descent, this is a whole training step.
    benchmarks.push(bench("mnist_step", || {
        let network = Network::new();
        move || {
            network.loss().backward();
            let _guard = no_grad();
            for p in &network.parameters {
                let grad = p.grad().expect("the pass has just computed it");
                p.add__opts(&grad, AddInplaceOpts { alpha: Scalar::Double(-1e-3) });
                p.set_grad(None);
            }
        }
    }));
    serve(&benchmarks);
}
