// SPDX-License-Identifier: BSD-3-Clause

//! Trains a small network to read the handwritten digits of MNIST.
//!
//! ```text
//! cargo xtask data                     # downloads the images, once
//! cargo run --release -p mnist_mlp
//! cargo run --release -p mnist_mlp -- --device mps --epochs 5 --save mnist.pt
//! ```
//!
//! `examples/python/mnist_mlp.py` is the same program in Python.

use torch2rust as torch;

mod mnist;
mod options;

use options::Options;
use torch::nn::{self, Forward, Module, functional as F};
use torch::optim::{SGD, SGDOpts};
use torch::utils::data::{DataLoader, DataLoaderOpts, Dataset, TensorDataset};
use torch::{ArgmaxOpts, Device, LoadOpts, Result, Tensor};

/// Two linear layers with `width` numbers between them. The input has 28 * 28 pixels, and the output a
/// score for each digit.
#[derive(Module)]
pub struct Net {
    hidden: nn::Linear,
    output: nn::Linear,
}

impl Net {
    pub fn new(width: i64) -> Net {
        Net { hidden: nn::Linear::new(28 * 28, width), output: nn::Linear::new(width, 10) }
    }
}

impl Forward<&Tensor> for Net {
    type Output = Tensor;

    fn try_forward(&self, images: &Tensor) -> Result<Tensor> {
        let x = self.hidden.try_forward(images)?.try_relu()?;
        self.output.try_forward(&x)
    }
}

/// Gives the images and their digits in batches.
pub type Loader = DataLoader<TensorDataset<2>>;

/// Changes the parameters a little, so that the loss for these images gets smaller. Returns the loss.
pub fn train_step(model: &Net, optimizer: &mut SGD, images: &Tensor, labels: &Tensor) -> Tensor {
    optimizer.zero_grad();
    let loss = F::cross_entropy(&model.forward(images), labels);
    loss.backward();
    optimizer.step();
    loss.detach()
}

/// Trains with every image once. Returns the mean of the losses.
pub fn train(model: &Net, optimizer: &mut SGD, loader: &Loader, device: Device) -> f64 {
    model.train(true);
    // The sum stays on the device, because a GPU has to finish its work before a number can be read.
    let mut total = torch::zeros([]).to(device);
    for [images, labels] in loader {
        total += train_step(model, optimizer, &images.to(device), &labels.to(device));
    }
    total.item().to_double() / loader.len() as f64
}

/// The part of the images whose digit the model reads correctly.
pub fn test(model: &Net, loader: &Loader, device: Device) -> f64 {
    model.eval();
    let _guard = torch::no_grad();
    let mut correct = torch::zeros([]).to(device);
    for [images, labels] in loader {
        let scores = model.forward(&images.to(device));
        let digits = scores.argmax_opts(ArgmaxOpts { dim: Some(1), ..Default::default() });
        correct += digits.eq(&labels.to(device)).sum();
    }
    correct.item().to_double() / loader.dataset().len() as f64
}

/// What can go wrong with files and devices is returned by the functions with `try_`. The others panic,
/// because an error there would be a mistake in this program.
fn main() -> Result<()> {
    let options = Options::parse();
    let (device, num_workers) = (options.device, options.workers);
    torch::manual_seed(options.seed);

    let opts =
        DataLoaderOpts { batch_size: Some(64), shuffle: true, num_workers, ..Default::default() };
    let train_loader = DataLoader::new(mnist::read(&options.data, "train")?, opts);
    let opts = DataLoaderOpts { batch_size: Some(1000), num_workers, ..Default::default() };
    let test_loader = DataLoader::new(mnist::read(&options.data, "t10k")?, opts);

    let model = Net::new(128);
    if let Some(path) = &options.load {
        let opts = LoadOpts { map_location: Some(device.into()), ..Default::default() };
        model.try_load_state_dict(torch::try_load_opts(path, opts)?.try_to_dict()?)?;
    }
    model.try_to(device)?;
    let mut optimizer = SGD::new(model.parameters(), SGDOpts { lr: 0.1, ..Default::default() });

    for epoch in 1..=options.epochs {
        let loss = train(&model, &mut optimizer, &train_loader, device);
        let accuracy = 100.0 * test(&model, &test_loader, device);
        println!("epoch {epoch}: loss {loss:.4}, accuracy {accuracy:.2} %");
    }
    if let Some(path) = &options.save {
        torch::try_save(model.state_dict(), path)?;
    }
    Ok(())
}
