// SPDX-License-Identifier: BSD-3-Clause

//! Optimizers and whole training steps. `benches/reference/optim.py` has the same benchmarks for
//! PyTorch.

#[path = "../../../benches/harness.rs"]
pub mod harness;

use harness::{Benchmark, serve};
use torch2rust_aten::{Tensor, functions, manual_seed};
use torch2rust_c10::{Device, DeviceType};
use torch2rust_nn::{CrossEntropyLoss, Forward, Linear, Module, ReLU, Sequential};
use torch2rust_optim::{AdamOpts, AdamWOpts, Algorithm, Optimizer, SGD, SGDOpts, ZeroGradOpts};

/// So small that a million steps change nothing that matters for the speed.
const LR: f64 = 1e-9;
const SGD_OPTS: SGDOpts = SGDOpts {
    lr: LR,
    momentum: 0.0,
    dampening: 0.0,
    weight_decay: 0.0,
    nesterov: false,
    maximize: false,
    foreach: None,
    differentiable: false,
    fused: None,
};

fn rand(size: &[i64], device: Device) -> Tensor {
    functions::rand(size).to(device)
}

fn mnist() -> Vec<Vec<i64>> {
    vec![vec![128, 784], vec![128], vec![10, 128], vec![10]]
}

fn small() -> Vec<Vec<i64>> {
    vec![vec![64]; 100]
}

fn parameters(sizes: &[Vec<i64>], device: Device) -> Vec<Tensor> {
    let make = |size: &Vec<i64>| {
        let param = rand(size, device).requires_grad_();
        param.set_grad(Some(&rand(size, device)));
        param
    };
    sizes.iter().map(make).collect()
}

/// Where the benchmarks run.
#[derive(Clone, Copy)]
pub struct Place {
    pub device: Device,
    /// Steps in a call.
    pub repeats: usize,
    /// Waits for the device at the end of a call.
    pub wait: fn(),
}

impl Place {
    fn bench<F: FnMut() + 'static>(
        self,
        name: impl Into<String>,
        prepare: impl Fn(Device) -> F + 'static,
    ) -> Benchmark {
        let Place { device, repeats, wait } = self;
        Benchmark::new(name, move || {
            let mut call = prepare(device);
            move || {
                (0..repeats).for_each(|_| call());
                wait();
            }
        })
    }

    fn step<A: Algorithm>(self, name: &str, sizes: fn() -> Vec<Vec<i64>>, opts: A) -> Benchmark {
        self.bench(name, move |device| {
            let mut optimizer = Optimizer::new(parameters(&sizes(), device), opts);
            move || optimizer.step()
        })
    }

    fn zero_grad(self, name: &str, set_to_none: bool) -> Benchmark {
        self.bench(name, move |device| {
            let params = parameters(&small(), device);
            let grads: Vec<Tensor> = params.iter().map(|param| param.grad().unwrap()).collect();
            let optimizer = SGD::new(&params[..], SGD_OPTS);
            move || {
                for (param, grad) in params.iter().zip(&grads) {
                    param.set_grad(Some(grad));
                }
                optimizer.zero_grad_opts(ZeroGradOpts { set_to_none });
            }
        })
    }

    fn train<A: Algorithm>(self, name: &str, opts: A) -> Benchmark {
        self.bench(name, move |device| {
            let labels: Vec<i64> = (0..64).map(|i| i % 10).collect();
            let labels = Tensor::from_slice(&labels, [64]).to(device);
            let x = rand(&[64, 784], device);
            let model = Sequential::new((Linear::new(784, 128), ReLU::new(), Linear::new(128, 10)));
            model.to(device);
            let mut optimizer = Optimizer::new(model.parameters(), opts);
            let criterion = CrossEntropyLoss::new();
            move || {
                optimizer.zero_grad();
                criterion.forward((&model.forward(&x), &labels)).backward();
                optimizer.step();
            }
        })
    }

    pub fn benchmarks(self) -> Vec<Benchmark> {
        let momentum = SGDOpts { momentum: 0.9, ..SGD_OPTS };
        let adam = AdamOpts { lr: LR, ..Default::default() };
        let adamw = AdamWOpts { lr: LR, ..Default::default() };
        vec![
            self.step("step_sgd_mnist", mnist, SGD_OPTS),
            self.step("step_sgd_100x64", small, SGD_OPTS),
            self.step("step_sgd_momentum_mnist", mnist, momentum),
            self.step("step_sgd_momentum_100x64", small, momentum),
            self.step("step_adam_mnist", mnist, adam),
            self.step("step_adam_100x64", small, adam),
            self.step("step_adamw_mnist", mnist, adamw),
            self.step("step_adamw_100x64", small, adamw),
            self.zero_grad("zero_grad_100x64", true),
            self.zero_grad("zero_grad_to_zeros_100x64", false),
            self.train("train_sgd_mnist", SGD_OPTS),
            self.train("train_adam_mnist", adam),
        ]
    }
}

#[allow(dead_code, reason = "`gpu_optim.rs` includes this file and has its own")]
fn main() {
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    manual_seed(0).expect("the CPU has a generator");
    let place = Place { device: DeviceType::CPU.into(), repeats: 1, wait: || () };
    serve(&place.benchmarks());
}
