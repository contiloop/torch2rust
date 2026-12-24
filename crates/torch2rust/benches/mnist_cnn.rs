// SPDX-License-Identifier: BSD-3-Clause

//! A training step of the example `examples/rust/mnist_cnn` on the CPU and on `mps`, with its own
//! function, and the operators for images. `benches/reference/mnist_cnn.py` does the same with PyTorch.

#[path = "../../../examples/rust/mnist_cnn/src/main.rs"]
#[allow(dead_code, reason = "the benchmarks call its functions instead of `main`")]
mod example;
#[path = "../../../benches/harness.rs"]
mod harness;

use example::Net;
use harness::{Benchmark, serve};
use torch::nn::Module;
use torch::nn::functional as F;
use torch::optim::{Adam, AdamOpts};
use torch::{Device, RandOpts, RandintOpts, Tensor};
use torch2rust as torch;
use torch2rust_aten::functions;

/// So small that thousands of steps change nothing that matters for the speed.
const LR: f64 = 1e-9;

/// A call makes so many steps, or calls of an operator, before it waits for the GPU.
fn repeats(device: Device) -> usize {
    if device.is_mps() { 4 } else { 1 }
}

fn benchmark<F: FnMut() + 'static>(
    name: &str,
    device: Device,
    prepare: impl Fn(Device) -> F + 'static,
) -> Benchmark {
    let count = repeats(device);
    let name = if count > 1 { format!("{name}_mps_x{count}") } else { name.to_owned() };
    Benchmark::new(name, move || {
        let mut call = prepare(device);
        move || {
            (0..count).for_each(|_| call());
            if device.is_mps() {
                torch::mps::synchronize();
            }
        }
    })
}

fn random<const N: usize>(size: [i64; N], device: Device) -> Tensor {
    torch::rand_opts(size, RandOpts { device: Some(device), ..Default::default() })
}

fn step(device: Device) -> impl FnMut() {
    let model = Net::new();
    model.to(device);
    let mut optimizer = Adam::new(model.parameters(), AdamOpts { lr: LR, ..Default::default() });
    let images = random([64, 784], device);
    let opts = RandintOpts { device: Some(device), ..Default::default() };
    let labels = torch::randint_opts(10, [64], opts);
    move || {
        example::train_step(&model, &mut optimizer, &images, &labels);
    }
}

/// The size of the input, the channels of the output, the kernel, the padding and the groups.
type Convolution = ([i64; 4], i64, i64, i64, i64);

const CONVOLUTIONS: [(&str, Convolution); 4] = [
    ("conv3x3_32_64_26x26", ([64, 32, 26, 26], 64, 3, 0, 1)),
    ("conv1x1_64_64_26x26", ([64, 64, 26, 26], 64, 1, 0, 1)),
    ("depthwise3x3_64_26x26", ([64, 64, 26, 26], 64, 3, 1, 64)),
    ("conv3x3_64_128_56x56", ([64, 64, 56, 56], 128, 3, 1, 1)),
];

fn convolution(
    (size, channels, kernel, padding, groups): Convolution,
    device: Device,
) -> [Tensor; 4] {
    let x = random(size, device);
    let weight = random([channels, size[1] / groups, kernel, kernel], device);
    let bias = random([channels], device);
    let opts =
        F::Conv2dOpts { bias: Some(&bias), padding: padding.into(), groups, ..Default::default() };
    let grad = torch::rand_like(&F::conv2d_opts(&x, &weight, opts));
    [x, weight, bias, grad]
}

fn convolutions(device: Device) -> Vec<Benchmark> {
    let mut benchmarks = Vec::new();
    for (name, settings) in CONVOLUTIONS {
        let (_, channels, _, padding, groups) = settings;
        benchmarks.push(benchmark(name, device, move |device| {
            let [x, weight, bias, _] = convolution(settings, device);
            move || {
                let opts = F::Conv2dOpts {
                    bias: Some(&bias),
                    padding: padding.into(),
                    groups,
                    ..Default::default()
                };
                F::conv2d_opts(&x, &weight, opts);
            }
        }));
        benchmarks.push(benchmark(&format!("{name}_backward"), device, move |device| {
            let [x, weight, _, grad] = convolution(settings, device);
            move || {
                functions::convolution_backward(
                    &grad,
                    &x,
                    &weight,
                    [channels],
                    [1, 1],
                    [padding, padding],
                    [1, 1],
                    false,
                    [0, 0],
                    groups,
                    [true; 3],
                );
            }
        }));
    }
    benchmarks
}

const IMAGES: [i64; 4] = [64, 64, 24, 24];

fn others(device: Device) -> Vec<Benchmark> {
    let batch_norm = |x: &Tensor, stats: &[Tensor; 4]| {
        let [weight, bias, mean, var] = stats;
        let (weight, bias) = (Some(weight), Some(bias));
        functions::native_batch_norm(x, weight, bias, Some(mean), Some(var), true, 0.1, 1e-5)
    };
    let stats = |device| [(); 4].map(|()| random([64], device));
    vec![
        benchmark("max_pool2d", device, |device| {
            let x = random(IMAGES, device);
            move || drop(F::max_pool2d(&x, 2))
        }),
        benchmark("max_pool2d_backward", device, |device| {
            let x = random(IMAGES, device);
            let (out, indices) = F::max_pool2d_with_indices(&x, 2);
            let grad = torch::rand_like(&out);
            move || {
                let (zero, one) = ([0, 0], [1, 1]);
                functions::max_pool2d_with_indices_backward(
                    &grad, &x, 2, 2, zero, one, false, &indices,
                );
            }
        }),
        benchmark("avg_pool2d", device, |device| {
            let x = random(IMAGES, device);
            move || drop(F::avg_pool2d(&x, 2))
        }),
        benchmark("batch_norm", device, move |device| {
            let (x, stats) = (random(IMAGES, device), stats(device));
            move || drop(batch_norm(&x, &stats))
        }),
        benchmark("batch_norm_backward", device, move |device| {
            let (x, stats) = (random(IMAGES, device), stats(device));
            let (out, mean, invstd) = batch_norm(&x, &stats);
            let grad = torch::rand_like(&out);
            move || {
                functions::native_batch_norm_backward(
                    &grad,
                    &x,
                    Some(&stats[0]),
                    Some(&stats[2]),
                    Some(&stats[3]),
                    Some(&mean),
                    Some(&invstd),
                    true,
                    1e-5,
                    [true; 3],
                );
            }
        }),
    ]
}

fn main() {
    torch::manual_seed(0);
    let mut benchmarks = Vec::new();
    let gpu = torch::mps::is_available().then(|| torch::device("mps"));
    for device in std::iter::once(torch::device("cpu")).chain(gpu) {
        benchmarks.push(benchmark("step", device, step));
        benchmarks.extend(convolutions(device));
        benchmarks.extend(others(device));
    }
    serve(&benchmarks);
}
