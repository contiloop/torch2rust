// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/adadelta.py (missing: standalone functional API, graph capture, sparse gradients)

//! Dense Adadelta updates.

use crate::adaptive::{AdaptiveState, average, check_mode, gradient, real};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Result, torch_check_value};

/// Adadelta with per-parameter accumulators.
pub type Adadelta = Optimizer<AdadeltaOpts>;

/// Options for [`Adadelta`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdadeltaOpts {
    pub lr: f64,
    pub rho: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub maximize: bool,
    pub capturable: bool,
    pub foreach: Option<bool>,
    pub differentiable: bool,
}

impl Default for AdadeltaOpts {
    fn default() -> Self {
        Self {
            lr: 1.0,
            rho: 0.9,
            eps: 1e-6,
            weight_decay: 0.0,
            maximize: false,
            capturable: false,
            foreach: None,
            differentiable: false,
        }
    }
}

impl Algorithm for AdadeltaOpts {
    const NAME: &'static str = "Adadelta";
    type State = AdaptiveState;
    fn check(&self) -> Result<()> {
        torch_check_value!(self.lr >= 0.0, "Invalid learning rate: {:?}", self.lr);
        torch_check_value!((0.0..=1.0).contains(&self.rho), "Invalid rho value: {:?}", self.rho);
        torch_check_value!(self.eps >= 0.0, "Invalid epsilon value: {:?}", self.eps);
        torch_check_value!(
            self.weight_decay >= 0.0,
            "Invalid weight_decay value: {:?}",
            self.weight_decay
        );
        Ok(())
    }

    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("rho", IValue::from(self.rho)),
            ("eps", IValue::from(self.eps)),
            ("weight_decay", IValue::from(self.weight_decay)),
            ("maximize", IValue::from(self.maximize)),
            ("capturable", IValue::from(self.capturable)),
            ("foreach", IValue::from(self.foreach)),
            ("differentiable", IValue::from(self.differentiable)),
        ])
    }

    fn from_dict(options: &Dict) -> Result<Self> {
        Ok(Self {
            lr: option(options, "lr", Self::default().lr, IValue::try_to_double)?,
            rho: option(options, "rho", Self::default().rho, IValue::try_to_double)?,
            eps: option(options, "eps", Self::default().eps, IValue::try_to_double)?,
            weight_decay: option(
                options,
                "weight_decay",
                Self::default().weight_decay,
                IValue::try_to_double,
            )?,
            maximize: option(options, "maximize", Self::default().maximize, IValue::try_to_bool)?,
            capturable: option(
                options,
                "capturable",
                Self::default().capturable,
                IValue::try_to_bool,
            )?,
            foreach: option(options, "foreach", Self::default().foreach, optional_flag)?,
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

    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()> {
        for entry in entries {
            let p = entry.param;

            if entry.state.is_none() {
                let mut state = AdaptiveState::new(p, self.capturable, false)?;
                state.zeros("square_avg", p)?;
                state.zeros("acc_delta", p)?;

                *entry.state = Some(state);
            }
            let state = entry.state.as_ref().expect("initialized above");
            check_mode(Self::NAME, self.foreach, self.differentiable, self.capturable, p)?;
            state.advance()?;
            let g = gradient(p, &entry.grad, self.maximize, self.weight_decay)?;
            let square = real(state.tensor("square_avg")?)?;

            let acc = real(state.tensor("acc_delta")?)?;
            average(&square, &g, self.rho, self.foreach)?;
            let rms =
                |x: &Tensor| ops::sqrt::call(&ops::add_scalar::call(x, self.eps.into(), 1.into())?);
            let ratio = ops::div::call(&rms(&acc)?, &rms(&square)?)?;
            let delta = ops::mul::call(&ratio, &g)?;
            average(&acc, &delta, self.rho, self.foreach)?;
            ops::add_::call(&real(p)?, &delta, (-self.lr).into())?;
        }
        Ok(())
    }
}
