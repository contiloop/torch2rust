// SPDX-License-Identifier: BSD-3-Clause

//! A whole training loop on the GPU, with and without joined kernels.

use torch::nn::{self, Forward, Module, functional as F};
use torch::optim::{Adam, AdamOpts};
use torch::{Result, Tensor};
use torch2rust as torch;
use torch2rust_gpu::commands::{Joining, set_joining, try_counts};

#[derive(Module)]
struct Net {
    first: nn::Linear,
    second: nn::Linear,
    last: nn::Linear,
}

impl Forward<&Tensor> for Net {
    type Output = Tensor;

    fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.first.try_forward(x)?.try_relu()?;
        let y = F::gelu(&self.second.try_forward(&x)?);
        // A part of the network that the user has written, with a residual connection.
        let y = &(&(&y * 0.5) + &x).tanh() * 2.0;
        self.last.try_forward(&y)
    }
}

/// The bits of the losses and of all parameters after some steps.
fn train(joining: Joining, steps: usize) -> Vec<Vec<u32>> {
    set_joining(joining);
    let device = torch::device("mps");
    torch::manual_seed(4);
    let model = Net {
        first: nn::Linear::new(20, 32),
        second: nn::Linear::new(32, 32),
        last: nn::Linear::new(32, 5),
    };
    let images = torch::randn([48, 20]).to(device);
    let labels = Tensor::from_vec((0..48).map(|i| i % 5).collect::<Vec<i64>>(), [48]).to(device);
    model.to(device);
    let mut optimizer = Adam::new(model.parameters(), AdamOpts { lr: 0.01, ..Default::default() });
    let mut losses = Vec::new();
    for _ in 0..steps {
        optimizer.zero_grad();
        let scores = model.forward(&images);
        // A penalty that the user has written.
        let penalty = (&(&scores * 0.1) * &scores).abs().mean();
        let loss = &F::cross_entropy(&scores, &labels) + &penalty;
        loss.backward();
        optimizer.step();
        losses.push(loss.detach());
    }
    let parameters = model.parameters().into_iter().map(|parameter| parameter.detach());
    let bits = |x: Tensor| x.to_vec::<f32>().into_iter().map(f32::to_bits).collect();
    losses.into_iter().chain(parameters).map(bits).collect()
}

#[test]
fn training_gives_the_same_bits_with_fewer_commands() {
    if !torch::mps::is_available() {
        return println!("skipped, because this machine has no GPU for torch2rust");
    }
    let counts = || try_counts(torch::device("mps")).unwrap();
    let separate = train(Joining::Off, 40);
    let before = counts();
    assert_eq!(train(Joining::AtOnce, 40), separate);
    let after = counts();
    let (commands, encoded) = (after.commands - before.commands, after.encoded - before.encoded);
    println!("{commands} commands became {encoded}");
    assert!(encoded < commands * 9 / 10);
    // Steps that wait for kernels in the background give the same result too.
    assert_eq!(train(Joining::On, 40), separate);
    // The first loss is about that of a guess, and the last is smaller.
    let loss = |step: usize| f32::from_bits(separate[step][0]);
    assert!((1.0..3.0).contains(&loss(0)) && loss(39) < 0.7 * loss(0), "{} {}", loss(0), loss(39));
}
