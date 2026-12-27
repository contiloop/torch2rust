// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/adamax.py (missing: graph capture)

//! Dense Adamax updates.

use crate::adam::AdamTensors;
use crate::adaptive::{AdaptiveState, gradient, real, scale_buffer};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Layout, Result, torch_check_value, torch_error};

/// Adamax with per-parameter state.
pub type Adamax = Optimizer<AdamaxOpts>;

/// Options for [Adamax].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamaxOpts {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub foreach: Option<bool>,
    pub maximize: bool,
    pub differentiable: bool,
    pub capturable: bool,
}

impl Default for AdamaxOpts {
    fn default() -> Self {
        Self {
            lr: 0.002,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            foreach: None,
            maximize: false,
            differentiable: false,
            capturable: false,
        }
    }
}

impl Algorithm for AdamaxOpts {
    const NAME: &'static str = "Adamax";
    const CHECK_EMPTY_GROUP: bool = true;
    type State = AdaptiveState;
    fn check(&self) -> Result<()> {
        torch_check_value!(self.lr >= 0.0, "Invalid learning rate: {:?}", self.lr);
        torch_check_value!(self.eps >= 0.0, "Invalid epsilon value: {:?}", self.eps);
        for (index, beta) in [self.betas.0, self.betas.1].into_iter().enumerate() {
            torch_check_value!(
                (0.0..1.0).contains(&beta),
                "Invalid beta parameter at index {index}: {beta:?}"
            );
        }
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
            ("betas", IValue::from(self.betas)),
            ("eps", IValue::from(self.eps)),
            ("weight_decay", IValue::from(self.weight_decay)),
            ("foreach", IValue::from(self.foreach)),
            ("maximize", IValue::from(self.maximize)),
            ("differentiable", IValue::from(self.differentiable)),
            ("capturable", IValue::from(self.capturable)),
        ])
    }
    fn from_dict(options: &Dict) -> Result<Self> {
        let defaults = Self::default();
        Ok(Self {
            lr: option(options, "lr", defaults.lr, IValue::try_to_double)?,
            betas: option(options, "betas", defaults.betas, |pair| {
                Ok((pair.try_at(0)?.try_to_double()?, pair.try_at(1)?.try_to_double()?))
            })?,
            eps: option(options, "eps", defaults.eps, IValue::try_to_double)?,
            weight_decay: option(
                options,
                "weight_decay",
                defaults.weight_decay,
                IValue::try_to_double,
            )?,
            foreach: option(options, "foreach", defaults.foreach, optional_flag)?,
            maximize: option(options, "maximize", defaults.maximize, IValue::try_to_bool)?,
            differentiable: option(
                options,
                "differentiable",
                defaults.differentiable,
                IValue::try_to_bool,
            )?,
            capturable: option(options, "capturable", defaults.capturable, IValue::try_to_bool)?,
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
    fn uses_beta1(&self) -> bool {
        true
    }
    fn set_momentum(&mut self, momentum: f64) {
        self.betas.0 = momentum;
    }
    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()> {
        self.try_update_with_tensors(entries, AdamTensors::default())
    }
}

impl AdamaxOpts {
    #[doc(hidden)]
    pub fn try_update_with_tensors(
        &self,
        entries: &mut [Entry<AdaptiveState>],
        tensors: AdamTensors<'_>,
    ) -> Result<()> {
        let scalar = |v: &Tensor| ops::view::call(v, &[]);
        let lr = tensors.lr.map(scalar).transpose()?;
        let b1 = tensors.beta1.map(scalar).transpose()?;
        let b2 = tensors.beta2.map(scalar).transpose()?;

        if entries.is_empty() && self.foreach == Some(true) && self.differentiable {
            return Err(torch_error!(Assertion, "_foreach ops don't support autograd"));
        }
        for entry in entries.iter_mut() {
            if entry.grad.layout() == Layout::Sparse {
                return Err(torch_error!(Runtime, "Adamax does not support sparse gradients"));
            }
            if entry.state.is_none() {
                let p = entry.param;
                let mut state = AdaptiveState::new(p, self.capturable, false)?;
                state.zeros("exp_avg", p)?;
                state.zeros("exp_inf", p)?;
                *entry.state = Some(state);
            }
        }
        for entry in entries {
            let p = entry.param;
            let state = entry.state.as_ref().expect("initialized above");
            state.check_mode(
                Self::NAME,
                self.foreach,
                self.differentiable,
                self.capturable,
                p,
                &["step"],
            )?;
            let step = state.advance()?;
            let grad = gradient(p, &entry.grad, self.maximize, self.weight_decay)?;
            let avg = real(state.tensor("exp_avg")?)?;
            let inf = real(state.tensor("exp_inf")?)?;
            let (beta1, beta2) = self.betas;
            if let Some(b) = &b1 {
                ops::lerp_::call(&avg, &grad, &crate::adaptive::one_minus(b)?)?;
            } else {
                ops::lerp__scalar::call(&avg, &grad, (1.0 - beta1).into())?;
            }
            if let Some(b) = &b2 {
                ops::mul_::call(&inf, b)?;
            } else {
                scale_buffer(&inf, beta2, self.foreach)?;
            }
            let magnitude =
                ops::add__scalar::call(&ops::abs::call(&grad)?, self.eps.into(), 1.into())?;
            let maximum = if self.differentiable {
                let values = ops::cat::call(
                    &[ops::unsqueeze::call(&inf, 0)?, ops::unsqueeze::call(&magnitude, 0)?],
                    0,
                )?;
                ops::amax::call(&values, &[0], false)?
            } else {
                ops::maximum::call(&inf, &magnitude)?
            };
            ops::copy_::call(&inf, &maximum, false)?;
            let p = real(p)?;
            if self.capturable {
                let correction = ops::pow_scalar::call(beta1.into(), &step)?;
                ops::sub__scalar::call(&correction, 1.into(), 1.into())?;
                ops::div__scalar::call(&correction, self.lr.into())?;
                ops::addcdiv_::call(&p, &avg, &ops::mul::call(&inf, &correction)?, 1.into())?;
            } else {
                if lr.is_some() || b1.is_some() {
                    return Err(torch_error!(
                        Type,
                        "addcdiv_(): argument 'value' must be Number, not Tensor"
                    ));
                }
                let correction = 1.0 - beta1.powf(step.try_item()?.to::<f64>()?);
                ops::addcdiv_::call(&p, &avg, &inf, (-self.lr / correction).into())?;
            }
        }
        Ok(())
    }
}
