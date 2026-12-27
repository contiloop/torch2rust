// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/__init__.py (missing: remaining optimizer classes and functional APIs)

//! Optimizers.
//!
//! This crate corresponds to `torch/optim` in PyTorch, with its names, defaults, results and errors.
//! [`SGD`], [`Adam`] and [`AdamW`] are the type [`Optimizer`] with their options, and the parameters
//! can be divided into [`ParamGroup`]s with different ones.
//!
//! Updates use ATen operators, including fused operators where supported.
//!
//! # Example
//!
//! A model, a training that is saved in the middle, and another program that goes on with it. The file
//! can also come from `torch.save` or go to `torch.load`.
//!
//! ```
//! use std::io::Cursor;
//! use torch2rust_aten::{Dict, Tensor, functions, manual_seed};
//! use torch2rust_c10::Result;
//! use torch2rust_nn::{CrossEntropyLoss, Dropout, Forward, Linear, Module};
//! use torch2rust_optim::{AdamW, AdamWOpts};
//! use torch2rust_serialize::{load_from, save_to};
//!
//! #[derive(Module)]
//! struct Net {
//!     hidden: Linear,
//!     dropout: Dropout,
//!     output: Linear,
//! }
//!
//! impl Net {
//!     fn new() -> Net {
//!         Net {
//!             hidden: Linear::new(784, 128),
//!             dropout: Dropout::new(0.1),
//!             output: Linear::new(128, 10),
//!         }
//!     }
//! }
//!
//! impl Forward<&Tensor> for Net {
//!     type Output = Tensor;
//!
//!     fn try_forward(&self, images: &Tensor) -> Result<Tensor> {
//!         let x = self.hidden.try_forward(images)?.try_relu()?;
//!         self.output.try_forward(&self.dropout.try_forward(&x)?)
//!     }
//! }
//!
//! fn train(model: &Net, optimizer: &mut AdamW, images: &Tensor, labels: &Tensor) -> f32 {
//!     model.train(true);
//!     optimizer.zero_grad();
//!     let loss = CrossEntropyLoss::new().forward((&model.forward(images), labels));
//!     loss.backward();
//!     optimizer.step();
//!     loss.to_vec::<f32>()[0]
//! }
//!
//! // Make the operators work, on the CPU and with gradients.
//! torch2rust_autograd::register();
//! torch2rust_cpu::register();
//!
//! manual_seed(0);
//! let (images, labels) = (functions::rand([64, 784]), functions::randint(10, [64]));
//! let model = Net::new();
//! let mut optimizer = AdamW::new(model.parameters(), AdamWOpts::default());
//! train(&model, &mut optimizer, &images, &labels);
//! let checkpoint =
//!     Dict::from([("model", model.state_dict()), ("optimizer", optimizer.state_dict())]);
//! // `save(checkpoint, "checkpoint.pt")` and `load("checkpoint.pt")` do this with a file on the disk.
//! let mut file = Vec::new();
//! save_to(checkpoint, &mut file);
//!
//! let model = Net::new();
//! let mut optimizer = AdamW::new(model.parameters(), AdamWOpts::default());
//! let checkpoint = load_from(Cursor::new(file));
//! model.load_state_dict(checkpoint["model"].to_dict());
//! optimizer.load_state_dict(checkpoint["optimizer"].to_dict());
//! for group in optimizer.param_groups_mut() {
//!     group.opts.lr *= 0.1;
//! }
//! train(&model, &mut optimizer, &images, &labels);
//!
//! model.eval();
//! assert_eq!(model.forward(&images).shape()[..], [64, 10]);
//! ```
//!
//! # Adding an optimizer
//!
//! Write a structure with its options, give it [`Algorithm`], and name `Optimizer<TheOptions>`. Add its
//! options to `tests/parity/suites/optim_steps.py`.
#![forbid(unsafe_code)]

pub mod _adafactor;
pub mod _muon;
pub mod adadelta;
pub mod adagrad;
pub mod adam;
pub mod adamax;
pub mod adamw;
mod adaptive;
pub mod asgd;
pub mod lbfgs;
pub mod lr_scheduler;
pub mod nadam;
pub mod optimizer;
pub mod radam;
pub mod rmsprop;
pub mod rprop;
pub mod sgd;
pub mod swa_utils;

pub use _adafactor::{Adafactor, AdafactorOpts};
pub use _muon::{Muon, MuonOpts};
pub use adadelta::{Adadelta, AdadeltaOpts};
pub use adagrad::{Adagrad, AdagradOpts};
pub use adam::{Adam, AdamOpts};
pub use adamax::{Adamax, AdamaxOpts};
pub use adamw::{AdamW, AdamWOpts};
pub use asgd::{ASGD, ASGDOpts};
pub use lbfgs::{LBFGS, LBFGSOpts};
pub use nadam::{NAdam, NAdamOpts};
pub use optimizer::{Algorithm, IntoParamGroups, OptimAccess, Optimizer, ParamGroup};
pub use radam::{RAdam, RAdamOpts};
pub use rmsprop::{RMSprop, RMSpropOpts};
pub use rprop::{Rprop, RpropOpts};
pub use sgd::{SGD, SGDOpts};
pub use torch2rust_autograd::ZeroGradOpts;
