// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/asgd.py (missing: graph capture)

//! Dense ASGD updates.

use crate::adaptive::{AdaptiveState, gradient, real, scale_buffer};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Layout, Result, torch_check_value, torch_error};

/// ASGD with per-parameter state.
pub type ASGD = Optimizer<ASGDOpts>;

/// Options for [ASGD].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ASGDOpts {
    pub lr: f64,
    pub lambd: f64,
    pub alpha: f64,
    pub t0: f64,
    pub weight_decay: f64,
    pub foreach: Option<bool>,
    pub maximize: bool,
    pub differentiable: bool,
    pub capturable: bool,
}

impl Default for ASGDOpts {
    fn default() -> Self {
        Self {
            lr: 0.01,
            lambd: 1e-4,
            alpha: 0.75,
            t0: 1e6,
            weight_decay: 0.0,
            foreach: None,
            maximize: false,
            differentiable: false,
            capturable: false,
        }
    }
}

impl Algorithm for ASGDOpts {
    const NAME: &'static str = "ASGD";
    type State = AdaptiveState;
    fn check(&self) -> Result<()> {
        torch_check_value!(self.lr >= 0.0, "Invalid learning rate: {:?}", self.lr);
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
            ("lambd", IValue::from(self.lambd)),
            ("alpha", IValue::from(self.alpha)),
            ("t0", IValue::from(self.t0)),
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
            lambd: option(options, "lambd", defaults.lambd, IValue::try_to_double)?,
            alpha: option(options, "alpha", defaults.alpha, IValue::try_to_double)?,
            t0: option(options, "t0", defaults.t0, IValue::try_to_double)?,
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
        // PyTorch casts saved tensors first and creates legacy scalars afterwards.
        // Keep the original insertion order in both cases.
        let mut state = AdaptiveState(values.clone());
        for (key, value) in values.iter() {
            let key = key.try_to_str()?;
            let tensor =
                if matches!(key, "step" | "eta" | "mu") && !matches!(value, IValue::Tensor(_)) {
                    ops::full::call(
                        &[],
                        value.try_to_double()?.into(),
                        Some(torch2rust_c10::get_default_dtype()),
                        None,
                        Some(param.device()),
                        None,
                    )?
                } else if key == "step" {
                    if !self.capturable {
                        continue;
                    }
                    value
                        .try_to_tensor()?
                        .try_to((param.device(), torch2rust_c10::ScalarType::Float))?
                } else {
                    crate::optimizer::cast(value, param)?
                };
            state.0.insert(key, tensor);
        }
        Ok(state)
    }

    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()> {
        for entry in entries.iter_mut() {
            if entry.grad.layout() == Layout::Sparse {
                return Err(torch_error!(Runtime, "ASGD does not support sparse gradients"));
            }
            if entry.state.is_none() {
                let p = entry.param;
                let mut state = AdaptiveState::new(p, true, false)?;
                for (key, value) in [("eta", self.lr), ("mu", 1.0)] {
                    let scalar = ops::full::call(
                        &[],
                        value.into(),
                        Some(state.tensor("step")?.dtype()),
                        None,
                        Some(p.device()),
                        None,
                    )?;
                    state.0.insert(key, scalar);
                }
                state.zeros("ax", p)?;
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
                &["step", "eta", "mu"],
            )?;
            let step = state.advance()?;
            let p = real(p)?;
            let grad = gradient(&p, &real(&entry.grad)?, self.maximize, self.weight_decay)?;
            let eta = state.tensor("eta")?;
            let mu = state.tensor("mu")?;
            let ax = real(state.tensor("ax")?)?;
            let foreach = self.foreach.unwrap_or(p.is_cuda() && !self.differentiable);
            if foreach {
                // PyTorch combines regularization and the gradient before multiplying by eta.
                let combined = ops::add::call(&grad, &p, self.lambd.into())?;
                ops::addcmul_::call(&p, &combined, eta, (-1).into())?;
                let diff = ops::sub::call(&p, &ax, 1.into())?;
                ops::addcmul_::call(&ax, &diff, mu, 1.into())?;
            } else {
                if self.capturable {
                    let decay = ops::mul_scalar::call(eta, (-self.lambd).into())?;
                    ops::add__scalar::call(&decay, 1.into(), 1.into())?;
                    ops::mul_::call(&p, &decay)?;
                    ops::addcmul_::call(&p, &grad, eta, (-1).into())?;
                } else {
                    let rate = eta.try_item()?.to::<f64>()?;
                    scale_buffer(&p, 1.0 - self.lambd * rate, None)?;
                    ops::add_::call(&p, &grad, (-rate).into())?;
                }
                if self.capturable || mu.try_item()?.to::<f64>()? != 1.0 {
                    let diff = ops::sub::call(&p, &ax, 1.into())?;
                    ops::mul_::call(&diff, mu)?;
                    ops::add_::call(&ax, &diff, 1.into())?;
                } else {
                    ops::copy_::call(&ax, &p, false)?;
                }
            }
            if foreach || self.capturable {
                // The foreach path keeps the step tensor's precision even outside capture.
                let base = if foreach && self.capturable {
                    let base = ops::mul_scalar::call(&step, self.lambd.into())?;
                    ops::mul__scalar::call(&base, self.lr.into())?
                } else {
                    ops::mul_scalar::call(&step, (self.lambd * self.lr).into())?
                };
                ops::add__scalar::call(&base, 1.into(), 1.into())?;
                let power = ops::pow::call(&base, self.alpha.into())?;
                let next = ops::mul_scalar::call(&ops::reciprocal::call(&power)?, self.lr.into())?;
                ops::copy_::call(eta, &next, false)?;
            } else {
                let count = step.try_item()?.to::<f64>()?;
                let rate = self.lr / (1.0 + self.lambd * self.lr * count).powf(self.alpha);
                ops::fill__scalar::call(eta, rate.into())?;
            }
            if self.capturable {
                let elapsed = ops::sub_scalar::call(&step, self.t0.into(), 1.into())?;
                let next = ops::reciprocal::call(&ops::clamp_min::call(&elapsed, 1.into())?)?;
                ops::copy_::call(mu, &next, false)?;
            } else {
                let count = step.try_item()?.to::<f64>()?;
                ops::fill__scalar::call(mu, (1.0 / (count - self.t0).max(1.0)).into())?;
            }
        }
        Ok(())
    }
}
