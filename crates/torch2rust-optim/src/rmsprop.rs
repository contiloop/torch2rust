// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/rmsprop.py (missing: standalone functional API, graph capture, sparse gradients)
//   merged  torch/csrc/api/include/torch/optim/rmsprop.h
//   merged  torch/csrc/api/src/optim/rmsprop.cpp

//! Dense RMSprop updates.

use crate::adaptive::{AdaptiveState, average, check_mode, gradient, real, scale_buffer};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Result, torch_check_value};

/// RMSprop with per-parameter accumulators.
pub type RMSprop = Optimizer<RMSpropOpts>;

/// Options for [`RMSprop`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RMSpropOpts {
    pub lr: f64,
    pub momentum: f64,
    pub alpha: f64,
    pub eps: f64,
    pub centered: bool,
    pub weight_decay: f64,
    pub capturable: bool,
    pub foreach: Option<bool>,
    pub maximize: bool,
    pub differentiable: bool,
}

impl Default for RMSpropOpts {
    fn default() -> Self {
        Self {
            lr: 0.01,
            momentum: 0.0,
            alpha: 0.99,
            eps: 1e-8,
            centered: false,
            weight_decay: 0.0,
            capturable: false,
            foreach: None,
            maximize: false,
            differentiable: false,
        }
    }
}

impl Algorithm for RMSpropOpts {
    const NAME: &'static str = "RMSprop";
    type State = AdaptiveState;
    fn check(&self) -> Result<()> {
        torch_check_value!(self.lr >= 0.0, "Invalid learning rate: {:?}", self.lr);
        torch_check_value!(self.eps >= 0.0, "Invalid epsilon value: {:?}", self.eps);
        torch_check_value!(self.momentum >= 0.0, "Invalid momentum value: {:?}", self.momentum);
        torch_check_value!(
            self.weight_decay >= 0.0,
            "Invalid weight_decay value: {:?}",
            self.weight_decay
        );
        torch_check_value!(self.alpha >= 0.0, "Invalid alpha value: {:?}", self.alpha);
        Ok(())
    }

    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("momentum", IValue::from(self.momentum)),
            ("alpha", IValue::from(self.alpha)),
            ("eps", IValue::from(self.eps)),
            ("centered", IValue::from(self.centered)),
            ("weight_decay", IValue::from(self.weight_decay)),
            ("capturable", IValue::from(self.capturable)),
            ("foreach", IValue::from(self.foreach)),
            ("maximize", IValue::from(self.maximize)),
            ("differentiable", IValue::from(self.differentiable)),
        ])
    }

    fn from_dict(options: &Dict) -> Result<Self> {
        Ok(Self {
            lr: option(options, "lr", Self::default().lr, IValue::try_to_double)?,
            momentum: option(options, "momentum", Self::default().momentum, IValue::try_to_double)?,
            alpha: option(options, "alpha", Self::default().alpha, IValue::try_to_double)?,
            eps: option(options, "eps", Self::default().eps, IValue::try_to_double)?,
            centered: option(options, "centered", Self::default().centered, IValue::try_to_bool)?,
            weight_decay: option(
                options,
                "weight_decay",
                Self::default().weight_decay,
                IValue::try_to_double,
            )?,
            capturable: option(
                options,
                "capturable",
                Self::default().capturable,
                IValue::try_to_bool,
            )?,
            foreach: option(options, "foreach", Self::default().foreach, optional_flag)?,
            maximize: option(options, "maximize", Self::default().maximize, IValue::try_to_bool)?,
            differentiable: option(
                options,
                "differentiable",
                Self::default().differentiable,
                IValue::try_to_bool,
            )?,
        })
    }

    fn lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn differentiable(&self) -> bool {
        self.differentiable
    }

    fn bumps_version(&self) -> bool {
        true
    }

    fn restore_state(&self, values: &Dict, param: &Tensor) -> Result<Self::State> {
        AdaptiveState::restore(values, param, self.capturable, false)
    }

    fn supports_momentum(&self) -> bool {
        true
    }

    fn set_momentum(&mut self, momentum: f64) {
        self.momentum = momentum;
    }

    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()> {
        for entry in entries {
            let p = entry.param;

            if entry.state.is_none() {
                let mut state = AdaptiveState::new(p, self.capturable, false)?;
                state.zeros("square_avg", p)?;
                if self.momentum > 0.0 {
                    state.zeros("momentum_buffer", p)?;
                }
                if self.centered {
                    state.zeros("grad_avg", p)?;
                }

                *entry.state = Some(state);
            }
            let state = entry.state.as_ref().expect("initialized above");
            check_mode(Self::NAME, self.foreach, self.differentiable, self.capturable, p)?;
            state.advance()?;
            let g = gradient(p, &entry.grad, self.maximize, self.weight_decay)?;
            let square = real(state.tensor("square_avg")?)?;

            average(&square, &g, self.alpha, self.foreach)?;
            let variance = if self.centered {
                let avg = real(state.tensor("grad_avg")?)?;
                ops::lerp__scalar::call(&avg, &g, (1.0 - self.alpha).into())?;
                ops::addcmul::call(&square, &avg, &avg, (-1).into())?
            } else {
                square
            };
            let std =
                ops::add_scalar::call(&ops::sqrt::call(&variance)?, self.eps.into(), 1.into())?;
            if self.momentum > 0.0 {
                let buf = real(state.tensor("momentum_buffer")?)?;
                scale_buffer(&buf, self.momentum, self.foreach)?;
                ops::addcdiv_::call(&buf, &g, &std, 1.into())?;
                ops::add_::call(&real(p)?, &buf, (-self.lr).into())?;
            } else {
                ops::addcdiv_::call(&real(p)?, &g, &std, (-self.lr).into())?;
            }
        }
        Ok(())
    }
}
