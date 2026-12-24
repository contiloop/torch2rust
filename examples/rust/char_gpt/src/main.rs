// SPDX-License-Identifier: BSD-3-Clause

//! Trains a small GPT to write in the style of Shakespeare, one character after the other.
//!
//! ```text
//! cargo xtask data                     # downloads the text, once
//! cargo run --release -p char_gpt
//! cargo run --release -p char_gpt -- --device mps --steps 5000 --save gpt.pt
//! ```
//!
//! `examples/python/char_gpt.py` is the same program in Python.

use torch2rust as torch;

mod options;
mod text;

use options::Options;
use text::Text;
use torch::nn::{self, Forward, Module, functional as F};
use torch::optim::{AdamW, AdamWOpts};
use torch::{
    ArangeStartStepOpts, CatOpts, Device, FlattenOpts, LoadOpts, Result, Tensor, TriuOpts,
};

pub const CONTEXT: i64 = 64;
pub const BATCH_SIZE: i64 = 32;

/// Predicts the next character at every place of a text, from the characters up to there.
///
/// The input has numbers of characters with the shape `(batch, length)`, where the length is at most
/// `context`. The output has a score for each of the `num_chars` characters:
/// `(batch, length, num_chars)`.
#[derive(Module)]
pub struct Gpt {
    tokens: nn::Embedding,
    positions: nn::Embedding,
    blocks: nn::TransformerEncoder,
    head: nn::Linear,
    /// Added to the scores of attention, it hides the characters that come later.
    mask: nn::Buffer,
}

/// The size of a [`Gpt`].
pub struct GptOpts {
    pub context: i64,
    pub width: i64,
    pub heads: i64,
    pub layers: usize,
}

impl Default for GptOpts {
    fn default() -> GptOpts {
        GptOpts { context: CONTEXT, width: 128, heads: 4, layers: 2 }
    }
}

impl Gpt {
    pub fn new(num_chars: i64, opts: GptOpts) -> Gpt {
        let GptOpts { context, width, heads, layers } = opts;
        let tokens = nn::Embedding::new(num_chars, width);
        let positions = nn::Embedding::new(context, width);
        let opts = nn::TransformerEncoderLayerOpts {
            dim_feedforward: 4 * width,
            dropout: 0.0,
            activation: nn::TransformerActivation::GELU,
            batch_first: true,
            norm_first: true,
            ..Default::default()
        };
        let layer = nn::TransformerEncoderLayer::new_opts(width, heads, opts);
        // `enable_nested_tensor` only matters for texts of different lengths.
        let opts = nn::TransformerEncoderOpts {
            norm: Some(nn::layer(nn::LayerNorm::new(width))),
            enable_nested_tensor: false,
            ..Default::default()
        };
        let blocks = nn::TransformerEncoder::new_opts(&layer, layers, opts);
        let head = nn::Linear::new(width, num_chars);
        let mask = torch::full([context, context], f64::NEG_INFINITY);
        let mask = mask.triu_opts(TriuOpts { diagonal: 1 });
        let mask = nn::Buffer::new_opts(mask, nn::BufferOpts { persistent: false });
        Gpt { tokens, positions, blocks, head, mask }
    }
}

impl Forward<&Tensor> for Gpt {
    type Output = Tensor;

    fn try_forward(&self, chars: &Tensor) -> Result<Tensor> {
        let length = chars.try_size(1)?;
        let places = torch::try_arange(length)?.try_to(chars.device())?;
        let positions = self.positions.try_forward(&places)?;
        let x = self.tokens.try_forward(chars)?.try_add(&positions)?;
        let mask = self.mask.get().try_i((..length, ..length))?;
        let opts = nn::TransformerEncoderForwardOpts {
            mask: Some(&mask),
            is_causal: Some(true),
            ..Default::default()
        };
        self.head.try_forward(&self.blocks.try_forward_opts(&x, opts)?)
    }
}

/// Pieces of [`CONTEXT`] characters from the given places on, and for each character the next one.
pub fn windows(data: &Tensor, starts: &Tensor) -> (Tensor, Tensor) {
    let places = starts.unsqueeze(1) + torch::arange(CONTEXT + 1);
    let pieces = data.i(&places);
    (pieces.i((.., ..-1)), pieces.i((.., 1..)))
}

pub fn random_batch(data: &Tensor) -> (Tensor, Tensor) {
    windows(data, &torch::randint(data.size(0) - CONTEXT, [BATCH_SIZE]))
}

pub fn loss_of(model: &Gpt, chars: &Tensor, targets: &Tensor) -> Tensor {
    let scores =
        model.forward(chars).flatten_opts(FlattenOpts { end_dim: 1, ..Default::default() });
    F::cross_entropy(&scores, &targets.flatten())
}

/// Changes the parameters a little, so that the loss for these pieces gets smaller. Returns the loss.
pub fn train_step(model: &Gpt, optimizer: &mut AdamW, chars: &Tensor, targets: &Tensor) -> Tensor {
    optimizer.zero_grad();
    let loss = loss_of(model, chars, targets);
    loss.backward();
    optimizer.step();
    loss.detach()
}

/// Trains with random pieces of the text. Returns the mean of the losses.
pub fn train(
    model: &Gpt,
    optimizer: &mut AdamW,
    data: &Tensor,
    steps: usize,
    device: Device,
) -> f64 {
    model.train(true);
    // The sum stays on the device, because a GPU has to finish its work before a number can be read.
    let mut total = torch::zeros([]).to(device);
    for _ in 0..steps {
        let (chars, targets) = random_batch(data);
        total += train_step(model, optimizer, &chars.to(device), &targets.to(device));
    }
    total.item().to_double() / steps as f64
}

/// The mean loss for a text that the model has not seen, in pieces that follow each other.
pub fn test(model: &Gpt, data: &Tensor, device: Device) -> f64 {
    model.eval();
    let _guard = torch::no_grad();
    let opts = ArangeStartStepOpts { step: CONTEXT.into(), ..Default::default() };
    let starts = torch::arange_start_step_opts(0, data.size(0) - CONTEXT, opts);
    let mut total = torch::zeros([]).to(device);
    for part in starts.split(256) {
        let (chars, targets) = windows(data, &part);
        total += loss_of(model, &chars.to(device), &targets.to(device)) * part.size(0);
    }
    total.item().to_double() / starts.size(0) as f64
}

/// Continues a text by `length` characters, each drawn with the probability that the model gives it.
pub fn generate(model: &Gpt, start: &Tensor, length: usize, device: Device) -> Vec<i64> {
    model.eval();
    let _guard = torch::no_grad();
    let mut chars = start.unsqueeze(0);
    for _ in 0..length {
        let first = (chars.size(1) - CONTEXT).max(0);
        let scores = model.forward(&chars.i((.., first..)).to(device)).i((.., -1));
        // On the CPU, the same seed gives the same text whatever the device of the model is.
        let probabilities = scores.softmax(1).cpu();
        chars = torch::cat_opts(&[chars, probabilities.multinomial(1)], CatOpts { dim: 1 });
    }
    chars.i((0, start.size(0)..)).to_vec()
}

/// What can go wrong with files and devices is returned by the functions with `try_`. The others panic,
/// because an error there would be a mistake in this program.
fn main() -> Result<()> {
    let options = Options::parse();
    let device = options.device;
    torch::manual_seed(options.seed);

    let text = Text::read(&options.data)?;
    let model = Gpt::new(text.chars.len() as i64, GptOpts::default());
    if let Some(path) = &options.load {
        let opts = LoadOpts { map_location: Some(device.into()), ..Default::default() };
        model.try_load_state_dict(torch::try_load_opts(path, opts)?.try_to_dict()?)?;
    }
    model.try_to(device)?;
    let mut optimizer =
        AdamW::new(model.parameters(), AdamWOpts { lr: 3e-4, ..Default::default() });

    let mut done = 0;
    while done < options.steps {
        let steps = (options.steps - done).min(250);
        let loss = train(&model, &mut optimizer, &text.train, steps, device);
        done += steps;
        let held_out = test(&model, &text.test, device);
        println!("step {done}: loss {loss:.4}, held-out text {held_out:.4}");
    }
    if let Some(path) = &options.save {
        torch::try_save(model.state_dict(), path)?;
    }
    let start = torch::zeros([1]).to(torch::int64);
    println!("{}", text.decode(&generate(&model, &start, options.length, device)));
    Ok(())
}
