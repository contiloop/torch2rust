// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/nadam.py (missing: graph capture)

//! Dense NAdam updates.

use crate::adam::AdamTensors;
use crate::adaptive::{AdaptiveState, average, gradient, one_minus, real, scale_buffer};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Layout, Result, torch_check_value, torch_error};

/// NAdam with per-parameter state.
pub type NAdam = Optimizer<NAdamOpts>;

/// Options for [NAdam].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NAdamOpts {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub momentum_decay: f64,
    pub decoupled_weight_decay: bool,
    pub foreach: Option<bool>,
    pub maximize: bool,
    pub differentiable: bool,
    pub capturable: bool,
}

impl Default for NAdamOpts {
    fn default() -> Self {
        Self {
            lr: 0.002,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            momentum_decay: 0.004,
            decoupled_weight_decay: false,
            foreach: None,
            maximize: false,
            differentiable: false,
            capturable: false,
        }
    }
}

impl Algorithm for NAdamOpts {
    const NAME: &'static str = "NAdam";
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
        torch_check_value!(
            self.momentum_decay >= 0.0,
            "Invalid momentum_decay value: {:?}",
            self.momentum_decay
        );
        Ok(())
    }
    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("betas", IValue::from(self.betas)),
            ("eps", IValue::from(self.eps)),
            ("weight_decay", IValue::from(self.weight_decay)),
            ("momentum_decay", IValue::from(self.momentum_decay)),
            ("decoupled_weight_decay", IValue::from(self.decoupled_weight_decay)),
            ("maximize", IValue::from(self.maximize)),
            ("foreach", IValue::from(self.foreach)),
            ("capturable", IValue::from(self.capturable)),
            ("differentiable", IValue::from(self.differentiable)),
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
            momentum_decay: option(
                options,
                "momentum_decay",
                defaults.momentum_decay,
                IValue::try_to_double,
            )?,
            decoupled_weight_decay: option(
                options,
                "decoupled_weight_decay",
                defaults.decoupled_weight_decay,
                IValue::try_to_bool,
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
        let product = values.try_at("mu_product")?;
        if matches!(product, IValue::Tensor(_)) {
            return AdaptiveState::restore(values, param, self.capturable, false);
        }
        let mut tensors = values.clone();
        let scalar = AdaptiveState::new(param, self.capturable, false)?;
        let mu = ops::fill__scalar::call(scalar.tensor("step")?, product.try_to_double()?.into())?;
        tensors.insert("mu_product", &mu);
        let mut state = AdaptiveState::restore(&tensors, param, self.capturable, false)?;
        state.0.insert("mu_product", mu);
        Ok(state)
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

impl NAdamOpts {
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

        for entry in entries.iter_mut() {
            if entry.grad.layout() == Layout::Sparse {
                return Err(torch_error!(Runtime, "NAdam does not support sparse gradients"));
            }
            if entry.state.is_none() {
                let p = entry.param;
                let mut state = AdaptiveState::new(p, self.capturable, false)?;
                let product =
                    ops::ones_like::call(state.tensor("step")?, None, None, None, None, None)?;
                state.0.insert("mu_product", product);
                state.zeros("exp_avg", p)?;
                state.zeros("exp_avg_sq", p)?;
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
                &["step", "mu_product"],
            )?;
            let step = state.advance()?;
            let foreach = self.foreach.unwrap_or(p.is_cuda() && !self.differentiable);
            let p = real(p)?;
            let decay = if self.decoupled_weight_decay && self.weight_decay != 0.0 {
                if let Some(rate) = &lr {
                    let decay = one_minus(&ops::mul_scalar::call(rate, self.weight_decay.into())?)?;
                    ops::mul_::call(&p, &decay)?;
                } else {
                    scale_buffer(&p, 1.0 - self.lr * self.weight_decay, Some(foreach))?;
                }
                0.0
            } else {
                self.weight_decay
            };
            let grad = gradient(&p, &real(&entry.grad)?, self.maximize, decay)?;
            let avg = real(state.tensor("exp_avg")?)?;
            let square = real(state.tensor("exp_avg_sq")?)?;
            let (beta1, beta2) = self.betas;
            if let Some(b) = &b1 {
                ops::lerp_::call(&avg, &grad, &crate::adaptive::one_minus(b)?)?;
            } else {
                ops::lerp__scalar::call(&avg, &grad, (1.0 - beta1).into())?;
            }
            if let Some(b) = &b2 {
                ops::mul_::call(&square, b)?;
                return Err(torch_error!(
                    Type,
                    "addcmul_(): argument 'value' must be Number, not Tensor"
                ));
            }
            average(&square, &grad, beta2, Some(foreach))?;
            let product = state.tensor("mu_product")?;
            if self.capturable {
                let momentum = |exponent: &Tensor| -> Result<Tensor> {
                    let power = ops::pow_scalar::call(0.96.into(), exponent)?;
                    ops::mul_scalar::call(
                        &one_minus(&ops::mul_scalar::call(&power, 0.5.into())?)?,
                        beta1.into(),
                    )
                };
                let exponent = ops::mul_scalar::call(&step, self.momentum_decay.into())?;
                let mu = momentum(&exponent)?;
                let next = momentum(&ops::add_scalar::call(
                    &exponent,
                    self.momentum_decay.into(),
                    1.into(),
                )?)?;
                ops::mul_::call(product, &mu)?;
                let correction = one_minus(&ops::pow_scalar::call(beta2.into(), &step)?)?;
                let denom = if foreach {
                    ops::div::call(&ops::sqrt::call(&square)?, &ops::sqrt::call(&correction)?)?
                } else {
                    ops::sqrt::call(&ops::div::call(&square, &correction)?)?
                };
                let denom = ops::add_scalar::call(&denom, self.eps.into(), 1.into())?;
                let g = ops::div::call(
                    &ops::mul_scalar::call(&one_minus(&mu)?, (-self.lr).into())?,
                    &one_minus(product)?,
                )?;
                let a = ops::div::call(
                    &ops::mul_scalar::call(&next, (-self.lr).into())?,
                    &one_minus(&ops::mul::call(product, &next)?)?,
                )?;
                let numerator = ops::mul::call(&grad, &g)?;
                if foreach {
                    ops::addcmul_::call(&numerator, &a, &avg, 1.into())?;
                    ops::addcdiv_::call(&p, &numerator, &denom, 1.into())?;
                } else {
                    ops::addcdiv_::call(&p, &numerator, &denom, 1.into())?;
                    ops::addcdiv_::call(&p, &ops::mul::call(&avg, &a)?, &denom, 1.into())?;
                }
                continue;
            }
            let count = step.try_item()?.to::<f64>()?;
            let momentum = |t: f64| beta1 * (1.0 - 0.5 * 0.96_f64.powf(t * self.momentum_decay));
            let mu = momentum(count);
            let next = momentum(count + 1.0);
            let momentum_tensor = |t: f64| -> Result<Tensor> {
                let factor = 1.0 - 0.5 * 0.96_f64.powf(t * self.momentum_decay);
                if let Some(beta) = &b1 {
                    ops::mul_scalar::call(beta, factor.into())
                } else {
                    ops::full::call(
                        &[],
                        (beta1 * factor).into(),
                        Some(product.dtype()),
                        None,
                        Some(product.device()),
                        None,
                    )
                }
            };
            if b1.is_some() {
                ops::mul_::call(product, &momentum_tensor(count)?)?;
            } else {
                scale_buffer(product, mu, Some(foreach))?;
            }
            let correction = 1.0 - beta2.powf(count);
            // Foreach takes the square root before bias correction, rounding twice.
            let denom = if foreach {
                ops::div_scalar::call(&ops::sqrt::call(&square)?, correction.sqrt().into())?
            } else {
                ops::sqrt::call(&ops::div_scalar::call(&square, correction.into())?)?
            };
            let denom = ops::add_scalar::call(&denom, self.eps.into(), 1.into())?;
            if self.differentiable && (lr.is_some() || b1.is_some()) {
                let mu = momentum_tensor(count)?;
                let next = momentum_tensor(count + 1.0)?;
                let negative_rate = |v: &Tensor| -> Result<Tensor> {
                    if let Some(rate) = &lr {
                        ops::mul::call(v, &ops::neg::call(rate)?)
                    } else {
                        ops::mul_scalar::call(v, (-self.lr).into())
                    }
                };
                let g = ops::div::call(&negative_rate(&one_minus(&mu)?)?, &one_minus(product)?)?;
                let a = ops::div::call(
                    &negative_rate(&next)?,
                    &one_minus(&ops::mul::call(product, &next)?)?,
                )?;
                ops::addcdiv_::call(&p, &ops::mul::call(&grad, &g)?, &denom, 1.into())?;
                ops::addcdiv_::call(&p, &ops::mul::call(&avg, &a)?, &denom, 1.into())?;
            } else if self.differentiable {
                let g = ops::mul_scalar::call(
                    &ops::reciprocal::call(&one_minus(product)?)?,
                    (-self.lr * (1.0 - mu)).into(),
                )?;
                let future = ops::mul_scalar::call(product, next.into())?;
                let a = ops::mul_scalar::call(
                    &ops::reciprocal::call(&one_minus(&future)?)?,
                    (-self.lr * next).into(),
                )?;
                ops::addcdiv_::call(&p, &ops::mul::call(&grad, &g)?, &denom, 1.into())?;
                ops::addcdiv_::call(&p, &ops::mul::call(&avg, &a)?, &denom, 1.into())?;
            } else {
                let value = product.try_item()?.to::<f64>()?;
                let g = -self.lr * (1.0 - mu) / (1.0 - value);
                let a = -self.lr * next / (1.0 - value * next);
                ops::addcdiv_::call(&p, &grad, &denom, g.into())?;
                ops::addcdiv_::call(&p, &avg, &denom, a.into())?;
            }
        }
        Ok(())
    }
}
