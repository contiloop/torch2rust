// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/radam.py (missing: graph capture)

//! Dense RAdam updates.

use crate::adam::AdamTensors;
use crate::adaptive::{AdaptiveState, average, gradient, one_minus, real, scale_buffer};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Layout, Result, torch_check_value, torch_error};

/// RAdam with per-parameter state.
pub type RAdam = Optimizer<RAdamOpts>;

/// Options for [RAdam].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RAdamOpts {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub decoupled_weight_decay: bool,
    pub foreach: Option<bool>,
    pub maximize: bool,
    pub differentiable: bool,
    pub capturable: bool,
}

impl Default for RAdamOpts {
    fn default() -> Self {
        Self {
            lr: 0.001,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            decoupled_weight_decay: false,
            foreach: None,
            maximize: false,
            differentiable: false,
            capturable: false,
        }
    }
}

impl Algorithm for RAdamOpts {
    const NAME: &'static str = "RAdam";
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
            ("maximize", IValue::from(self.maximize)),
            ("foreach", IValue::from(self.foreach)),
            ("capturable", IValue::from(self.capturable)),
            ("decoupled_weight_decay", IValue::from(self.decoupled_weight_decay)),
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

impl RAdamOpts {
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
                return Err(torch_error!(Runtime, "RAdam does not support sparse gradients"));
            }
            if entry.state.is_none() {
                let p = entry.param;
                let mut state = AdaptiveState::new(p, self.capturable, false)?;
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
                &["step"],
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
            let limit = 2.0 / (1.0 - beta2) - 1.0;
            let divisor = (limit - 4.0) * (limit - 2.0);
            let denom =
                || ops::add_scalar::call(&ops::sqrt::call(&square)?, self.eps.into(), 1.into());
            if self.capturable {
                let first = one_minus(&ops::pow_scalar::call(beta1.into(), &step)?)?;
                let power = ops::pow_scalar::call(beta2.into(), &step)?;
                let second = one_minus(&power)?;
                let elapsed = ops::mul::call(&step, &power)?;
                let offset =
                    ops::div::call(&ops::mul_scalar::call(&elapsed, (-2).into())?, &second)?;
                let rho = ops::add_scalar::call(&offset, limit.into(), 1.into())?;
                let factors = ops::mul::call(
                    &ops::sub_scalar::call(&rho, 4.into(), 1.into())?,
                    &ops::sub_scalar::call(&rho, 2.into(), 1.into())?,
                )?;
                let rect = ops::sqrt::call(&ops::div::call(
                    &ops::mul_scalar::call(&factors, limit.into())?,
                    &ops::mul_scalar::call(&rho, divisor.into())?,
                )?)?;
                let mask = ops::gt_scalar::call(&rho, 5.into())?;
                if foreach {
                    let rect = ops::where_scalarother::call(&mask, &rect, 0.into())?;
                    let plain = ops::where_scalar::call(
                        &ops::gt_scalar::call(&rect, 0.into())?,
                        0.0.into(),
                        1.0.into(),
                    )?;
                    let plain =
                        ops::div::call(&ops::mul_scalar::call(&plain, (-self.lr).into())?, &first)?;
                    let scale =
                        ops::mul_scalar::call(&ops::sqrt::call(&second)?, (-self.lr).into())?;
                    let scale = ops::div::call(&ops::mul::call(&scale, &rect)?, &first)?;
                    let ratio = ops::div::call(&denom()?, &scale)?;
                    let buffer = ops::add::call(&ops::reciprocal::call(&ratio)?, &plain, 1.into())?;
                    ops::addcmul_::call(&p, &avg, &buffer, 1.into())?;
                    continue;
                }
                let adaptive = ops::div::call(&ops::sqrt::call(&second)?, &denom()?)?;
                let scale = ops::where_scalarother::call(
                    &mask,
                    &ops::mul::call(&rect, &adaptive)?,
                    1.into(),
                )?;
                let corrected = ops::div::call(&avg, &first)?;
                let update =
                    ops::mul::call(&ops::mul_scalar::call(&corrected, self.lr.into())?, &scale)?;
                ops::add_::call(&p, &update, (-1).into())?;
                continue;
            }
            let count = step.try_item()?.to::<f64>()?;
            let first = 1.0 - beta1.powf(count);
            let power = beta2.powf(count);
            let second = 1.0 - power;
            let rho = limit - 2.0 * count * power / second;
            let rect = if rho > 5.0 {
                ((rho - 4.0) * (rho - 2.0) * limit / (divisor * rho)).sqrt()
            } else {
                0.0
            };
            if foreach {
                // PyTorch divides then takes the reciprocal, including the zero-scale warmup.
                let plain = if rect > 0.0 { 0.0 } else { -self.lr / first };
                let scale = -second.sqrt() * (self.lr * rect / first);
                let ratio = ops::div_scalar::call(&denom()?, scale.into())?;
                let buffer =
                    ops::add_scalar::call(&ops::reciprocal::call(&ratio)?, plain.into(), 1.into())?;
                ops::addcmul_::call(&p, &avg, &buffer, 1.into())?;
            } else {
                let corrected = if let Some(b) = &b1 {
                    ops::div::call(&avg, &one_minus(&ops::pow::call(b, count.into())?)?)?
                } else {
                    ops::div_scalar::call(&avg, first.into())?
                };
                let mut update = if let Some(rate) = &lr {
                    ops::mul::call(&corrected, rate)?
                } else {
                    ops::mul_scalar::call(&corrected, self.lr.into())?
                };
                if rho > 5.0 {
                    let adaptive = ops::mul_scalar::call(
                        &ops::reciprocal::call(&denom()?)?,
                        second.sqrt().into(),
                    )?;
                    update =
                        ops::mul_scalar::call(&ops::mul::call(&update, &adaptive)?, rect.into())?;
                }
                ops::add_::call(&p, &update, (-1).into())?;
            }
        }
        Ok(())
    }
}
