// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/optim/adamw.py
//   merged  torch/csrc/api/include/torch/optim/adamw.h
//   merged  torch/csrc/api/src/optim/adamw.cpp

//! AdamW.

use crate::adam::{AdamOpts, AdamState};
use crate::optimizer::{Algorithm, Entry, Optimizer};
use torch2rust_aten::{Dict, Tensor};
use torch2rust_c10::Result;

/// Adam whose weight decay shrinks the parameters themselves (Loshchilov and Hutter, 2017).
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// # use torch2rust_nn::{Linear, Module};
/// # let model = Linear::new(4, 1);
/// use torch2rust_optim::{AdamW, AdamWOpts};
///
/// let opts = AdamWOpts { lr: 3e-4, weight_decay: 0.1, ..Default::default() };
/// let optimizer = AdamW::new(model.parameters(), opts);
/// ```
pub type AdamW = Optimizer<AdamWOpts>;

/// The options of [`AdamW`]. See [`AdamOpts`] for most of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWOpts {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    /// By which part a parameter shrinks in every step, times `lr`.
    pub weight_decay: f64,
    pub amsgrad: bool,
    pub maximize: bool,
    pub foreach: Option<bool>,
    pub capturable: bool,
    pub differentiable: bool,
    pub fused: Option<bool>,
}

impl Default for AdamWOpts {
    fn default() -> AdamWOpts {
        AdamWOpts { weight_decay: 1e-2, ..AdamOpts::default().into() }
    }
}

impl From<AdamWOpts> for AdamOpts {
    fn from(opts: AdamWOpts) -> AdamOpts {
        let AdamWOpts {
            lr,
            betas,
            eps,
            weight_decay,
            amsgrad,
            maximize,
            foreach,
            capturable,
            differentiable,
            fused,
        } = opts;
        AdamOpts {
            lr,
            betas,
            eps,
            weight_decay,
            amsgrad,
            foreach,
            maximize,
            capturable,
            differentiable,
            fused,
            decoupled_weight_decay: true,
        }
    }
}

impl From<AdamOpts> for AdamWOpts {
    fn from(opts: AdamOpts) -> AdamWOpts {
        AdamWOpts {
            lr: opts.lr,
            betas: opts.betas,
            eps: opts.eps,
            weight_decay: opts.weight_decay,
            amsgrad: opts.amsgrad,
            maximize: opts.maximize,
            foreach: opts.foreach,
            capturable: opts.capturable,
            differentiable: opts.differentiable,
            fused: opts.fused,
        }
    }
}

impl Algorithm for AdamWOpts {
    const NAME: &'static str = "AdamW";
    type State = AdamState;

    fn check(&self) -> Result<()> {
        AdamOpts::from(*self).check()
    }

    fn to_dict(&self) -> Dict {
        AdamOpts::from(*self).to_dict()
    }

    /// Whatever the file says, the weight decay stays decoupled.
    fn from_dict(options: &Dict) -> Result<AdamWOpts> {
        AdamOpts::from_dict(options).map(AdamWOpts::from)
    }

    fn restore_state(&self, values: &Dict, param: &Tensor) -> Result<AdamState> {
        AdamOpts::from(*self).restore_state(values, param)
    }

    fn update(&self, entries: &mut [Entry<AdamState>]) -> Result<()> {
        AdamOpts::from(*self).update(entries)
    }

    fn lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn supports_momentum(&self) -> bool {
        true
    }

    fn uses_beta1(&self) -> bool {
        true
    }

    fn set_momentum(&mut self, momentum: f64) {
        self.betas.0 = momentum;
    }
}

/// Standalone AdamW shares Adam's update with decoupled weight decay.
pub fn try_adamw(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: crate::adam::AdamBuffers<'_>,
    opts: AdamWOpts,
    scale: crate::sgd::GradScale<'_>,
) -> Result<()> {
    crate::adam::try_adam(params, grads, buffers, opts.into(), scale)
}
pub fn adamw(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: crate::adam::AdamBuffers<'_>,
    opts: AdamWOpts,
    scale: crate::sgd::GradScale<'_>,
) {
    try_adamw(params, grads, buffers, opts, scale).unwrap_or_else(|e| panic!("{e}"))
}
