// SPDX-License-Identifier: BSD-3-Clause

//! Large convolutions on the GPU next to those that the CPU computes in `float64`.
//!
//! The suite `gpu_ops` compares small ones with PyTorch. Here are those that the kernels divide into parts,
//! and those with many channels. Their sums are so long that a fixed tolerance says little: with 256 channels
//! and numbers up to 2, PyTorch's own gradient of the input on `mps` is 3e-4 away from the exact one. So the
//! limit is what rounding allows.

use torch::nn::functional as F;
use torch::{Result, Tensor};
use torch2rust as torch;
use torch2rust_aten::functions;

/// How far a sum of `count` products may be from the exact one, if `squares` is the sum of their squares. The
/// suite `cpu_ops` explains the formula, which it uses for the CPU. The tolerance for a GPU is ten times as
/// large everywhere.
fn limit(squares: &Tensor, count: i64) -> Tensor {
    squares.sqrt() * (10.0 * 5.0 * 2f64.powi(-24) * (count as f64 / 6.0).sqrt())
}

/// The largest error as a part of the limit.
fn error(actual: &Tensor, exact: &Tensor, limit: &Tensor) -> f64 {
    let errors = (&actual.cpu().to(torch::float64) - exact).abs() / limit;
    errors.max().item().to_double()
}

struct Convolution {
    weight: [i64; 4],
    padding: i64,
}

impl Convolution {
    fn forward(&self, x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let padding = self.padding.into();
        F::try_conv2d_opts(
            x,
            weight,
            F::Conv2dOpts { bias: Some(bias), padding, ..Default::default() },
        )
    }

    /// The gradients of the input, the weight and the bias.
    fn backward(&self, grad: &Tensor, x: &Tensor, weight: &Tensor) -> [Tensor; 3] {
        let (channels, padding) = ([self.weight[0]], [self.padding; 2]);
        let (one, zero, all) = ([1, 1], [0, 0], [true; 3]);
        let grads = functions::convolution_backward(
            grad, x, weight, channels, one, padding, one, false, zero, 1, all,
        );
        [grads.0, grads.1, grads.2].map(|grad| grad.expect("it is wanted"))
    }
}

#[test]
fn large_convolutions_are_as_exact_as_rounding_allows() {
    if !torch::mps::is_available() && !torch::cuda::is_available() {
        println!("skipped, because this machine has no GPU for torch2rust");
        return;
    }
    torch::manual_seed(0);
    // Images, channels before and after, the height, the width and the padding. Up to 32 channels before the
    // convolution, the tiles have 4x4 positions, and 2x2 with more. The first two have several parts. The
    // gradient of the weight has a kernel for less than 6144 pairs of channels and another one for more.
    let sizes = [
        [16, 32, 40, 62, 62, 1],
        [2, 64, 128, 100, 97, 1],
        [3, 32, 33, 30, 31, 0],
        [3, 33, 32, 30, 31, 0],
        [3, 70, 64, 21, 22, 2],
        [3, 70, 72, 21, 22, 2],
        [2, 256, 256, 10, 11, 1],
        [3, 64, 95, 21, 22, 1],
        [3, 64, 96, 21, 22, 1],
        [2, 500, 13, 14, 15, 1],
    ];
    for [images, inputs, outputs, height, width, padding] in sizes {
        let convolution = Convolution { weight: [outputs, inputs, 3, 3], padding };
        let x = torch::randn([images, inputs, height, width]);
        let (weight, bias) = (torch::randn(convolution.weight), torch::randn([outputs]));
        let exact = |x: &Tensor| x.to(torch::float64);
        let square = |x: &Tensor| exact(x).square();
        let gpu = |x: &Tensor| {
            x.to(torch::device(if torch::cuda::is_available() { "cuda" } else { "mps" }))
        };
        let forward = |of: &dyn Fn(&Tensor) -> Tensor| {
            convolution.forward(&of(&x), &of(&weight), &of(&bias)).unwrap()
        };
        let expected = forward(&exact);
        let limits = limit(&forward(&square), 9 * inputs + 1);
        let mut errors = vec![error(&forward(&gpu), &expected, &limits)];

        let grad = torch::randn(expected.sizes().to_vec());
        let backward = |of: &dyn Fn(&Tensor) -> Tensor| {
            convolution.backward(&of(&grad), &of(&x), &of(&weight))
        };
        let positions = grad.numel() / outputs;
        let counts = [9 * outputs, positions, positions];
        let (actual, expected, squares) = (backward(&gpu), backward(&exact), backward(&square));
        for (i, count) in counts.into_iter().enumerate() {
            errors.push(error(&actual[i], &expected[i], &limit(&squares[i], count)));
        }
        println!("{images}x{inputs}x{height}x{width} to {outputs}: {errors:.2?} of the limit");
        assert!(errors.iter().all(|error| *error <= 1.0), "{errors:?}");
    }
}

/// The numbers of the suites, which are multiples of 1/256.
fn numbers(size: [i64; 4]) -> Tensor {
    let numbers =
        (0..size.iter().product()).map(|i: i64| ((i * 37 + 11) % 1025 - 512) as f32 / 256.0);
    Tensor::from_slice(&numbers.collect::<Vec<_>>(), size)
}

/// The gradient of a weight adds up all positions of all images, so its error grows with them unless the
/// kernel takes care. Here are the longest sums, compared in the way of the suites with their tolerance.
#[test]
fn gradients_of_weights_stay_exact_with_many_images() {
    if !torch::mps::is_available() && !torch::cuda::is_available() {
        println!("skipped, because this machine has no GPU for torch2rust");
        return;
    }
    let sizes = [
        [16, 40, 40, 18, 19, 1],
        [16, 40, 48, 18, 19, 1],
        [16, 48, 48, 18, 19, 1],
        [64, 32, 64, 26, 26, 0],
        [16, 64, 96, 18, 19, 1],
    ];
    for [images, inputs, outputs, height, width, padding] in sizes {
        let convolution = Convolution { weight: [outputs, inputs, 3, 3], padding };
        let x = numbers([images, inputs, height, width]);
        let weight = numbers(convolution.weight);
        let grad = numbers([images, outputs, height + 2 * padding - 2, width + 2 * padding - 2]);
        let backward = |of: &dyn Fn(&Tensor) -> Tensor| {
            let [_, grad, _] = convolution.backward(&of(&grad), &of(&x), &of(&weight));
            grad
        };
        let actual = backward(&|x| {
            x.to(torch::device(if torch::cuda::is_available() { "cuda" } else { "mps" }))
        });
        let exact = backward(&|x| x.to(torch::float64));
        let error = error(&actual, &exact, &exact.abs().clamp_min(1.0));
        println!("{images}x{inputs}x{height}x{width} to {outputs}: {error:.1e}");
        assert!(error <= 1e-4, "{error:.1e}");
    }
}

// The switch applies to the whole process. Leave the other tests free to exercise Winograd.
#[cfg(target_os = "macos")]
#[test]
fn weight_gradients_without_matrix_blocks() {
    const CHILD: &str = "TORCH2RUST_TEST_SCALAR_CONVOLUTION";
    if std::env::var_os(CHILD).is_some() {
        torch2rust_gpu::commands::set_matrix_blocks(false);
        gradients_of_weights_stay_exact_with_many_images();
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "weight_gradients_without_matrix_blocks", "--nocapture"])
        .env(CHILD, "1")
        .status()
        .unwrap();
    assert!(status.success());
}
