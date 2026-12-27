// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/rprop.py (missing: graph capture)

//! Dense Rprop updates.

use crate::adaptive::{AdaptiveState, gradient, real};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Layout, Result, torch_check_value, torch_error};

/// Rprop with per-parameter state.
pub type Rprop = Optimizer<RpropOpts>;

/// Options for [Rprop].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RpropOpts {
    pub lr: f64,
    pub etas: (f64, f64),
    pub step_sizes: (f64, f64),
    pub foreach: Option<bool>,
    pub maximize: bool,
    pub differentiable: bool,
    pub capturable: bool,
}

impl Default for RpropOpts {
    fn default() -> Self {
        Self {
            lr: 0.01,
            etas: (0.5, 1.2),
            step_sizes: (1e-6, 50.0),
            foreach: None,
            maximize: false,
            differentiable: false,
            capturable: false,
        }
    }
}

impl Algorithm for RpropOpts {
    const NAME: &'static str = "Rprop";
    type State = AdaptiveState;
    fn check(&self) -> Result<()> {
        torch_check_value!(self.lr >= 0.0, "Invalid learning rate: {:?}", self.lr);
        let (minus, plus) = self.etas;
        torch_check_value!(
            0.0 < minus && minus < 1.0 && 1.0 < plus,
            "Invalid eta values: {minus:?}, {plus:?}"
        );
        Ok(())
    }
    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("etas", IValue::from(self.etas)),
            ("step_sizes", IValue::from(self.step_sizes)),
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
            etas: option(options, "etas", defaults.etas, |pair| {
                Ok((pair.try_at(0)?.try_to_double()?, pair.try_at(1)?.try_to_double()?))
            })?,
            step_sizes: option(options, "step_sizes", defaults.step_sizes, |pair| {
                Ok((pair.try_at(0)?.try_to_double()?, pair.try_at(1)?.try_to_double()?))
            })?,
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

    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()> {
        for entry in entries.iter_mut() {
            if entry.grad.layout() == Layout::Sparse {
                return Err(torch_error!(Runtime, "Rprop does not support sparse gradients"));
            }
            if entry.state.is_none() {
                let p = entry.param;
                let mut state = AdaptiveState::new(p, self.capturable, false)?;
                state.zeros("prev", p)?;
                state.zeros("step_size", &entry.grad)?;
                ops::fill__scalar::call(&real(state.tensor("step_size")?)?, self.lr.into())?;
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
            state.advance()?;
            let grad = gradient(p, &entry.grad, self.maximize, 0.0)?;
            let prev = real(state.tensor("prev")?)?;
            let sizes = real(state.tensor("step_size")?)?;
            let prior = if self.differentiable {
                ops::clone::call(&prev, None)?
            } else {
                prev.shallow_clone()
            };
            let sign = ops::sign::call(&ops::mul::call(&grad, &prior)?)?;
            let (minus, plus) = self.etas;
            ops::masked_fill__scalar::call(
                &sign,
                &ops::gt_scalar::call(&sign, 0.into())?,
                plus.into(),
            )?;
            ops::masked_fill__scalar::call(
                &sign,
                &ops::lt_scalar::call(&sign, 0.into())?,
                minus.into(),
            )?;
            ops::masked_fill__scalar::call(
                &sign,
                &ops::eq_scalar::call(&sign, 0.into())?,
                1.into(),
            )?;
            ops::mul_::call(&sizes, &sign)?;
            ops::clamp_::call(
                &sizes,
                Some(self.step_sizes.0.into()),
                Some(self.step_sizes.1.into()),
            )?;
            // A reversal suppresses this update and resets the remembered gradient.
            let reset = ops::eq_scalar::call(&sign, minus.into())?;
            let grad = ops::where_scalarself::call(&reset, 0.into(), &grad)?;
            ops::addcmul_::call(&real(p)?, &ops::sign::call(&grad)?, &sizes, (-1).into())?;
            ops::copy_::call(&prev, &grad, false)?;
        }
        Ok(())
    }
}
