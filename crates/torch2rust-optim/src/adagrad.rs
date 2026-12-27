// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/adagrad.py (missing: sparse gradients)
//   merged  torch/csrc/api/include/torch/optim/adagrad.h
//   merged  torch/csrc/api/src/optim/adagrad.cpp

//! Dense Adagrad updates.

use crate::adaptive::{AdaptiveState, check_mode, gradient, real};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Result, torch_check_value};

/// Adagrad with per-parameter accumulators.
pub type Adagrad = Optimizer<AdagradOpts>;

/// Options for [`Adagrad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdagradOpts {
    pub lr: f64,
    pub lr_decay: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub initial_accumulator_value: f64,
    pub foreach: Option<bool>,
    pub maximize: bool,
    pub differentiable: bool,
    pub fused: Option<bool>,
}

impl Default for AdagradOpts {
    fn default() -> Self {
        Self {
            lr: 0.01,
            lr_decay: 0.0,
            eps: 1e-10,
            weight_decay: 0.0,
            initial_accumulator_value: 0.0,
            foreach: None,
            maximize: false,
            differentiable: false,
            fused: None,
        }
    }
}

impl Algorithm for AdagradOpts {
    const NAME: &'static str = "Adagrad";
    type State = AdaptiveState;
    fn check(&self) -> Result<()> {
        torch_check_value!(self.lr >= 0.0, "Invalid learning rate: {:?}", self.lr);
        torch_check_value!(self.lr_decay >= 0.0, "Invalid lr_decay value: {:?}", self.lr_decay);
        torch_check_value!(
            self.weight_decay >= 0.0,
            "Invalid weight_decay value: {:?}",
            self.weight_decay
        );
        torch_check_value!(
            self.initial_accumulator_value >= 0.0,
            "Invalid initial_accumulator_value value: {:?}",
            self.initial_accumulator_value
        );
        torch_check_value!(self.eps >= 0.0, "Invalid epsilon value: {:?}", self.eps);
        crate::optimizer::check_implementation(self.differentiable, self.foreach, self.fused)?;
        Ok(())
    }

    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("lr_decay", IValue::from(self.lr_decay)),
            ("eps", IValue::from(self.eps)),
            ("weight_decay", IValue::from(self.weight_decay)),
            ("initial_accumulator_value", IValue::from(self.initial_accumulator_value)),
            ("foreach", IValue::from(self.foreach)),
            ("maximize", IValue::from(self.maximize)),
            ("differentiable", IValue::from(self.differentiable)),
            ("fused", IValue::from(self.fused)),
        ])
    }

    fn from_dict(options: &Dict) -> Result<Self> {
        Ok(Self {
            lr: option(options, "lr", Self::default().lr, IValue::try_to_double)?,
            lr_decay: option(options, "lr_decay", Self::default().lr_decay, IValue::try_to_double)?,
            eps: option(options, "eps", Self::default().eps, IValue::try_to_double)?,
            weight_decay: option(
                options,
                "weight_decay",
                Self::default().weight_decay,
                IValue::try_to_double,
            )?,
            initial_accumulator_value: option(
                options,
                "initial_accumulator_value",
                Self::default().initial_accumulator_value,
                IValue::try_to_double,
            )?,
            foreach: option(options, "foreach", Self::default().foreach, optional_flag)?,
            maximize: option(options, "maximize", Self::default().maximize, IValue::try_to_bool)?,
            differentiable: option(
                options,
                "differentiable",
                Self::default().differentiable,
                IValue::try_to_bool,
            )?,
            fused: option(options, "fused", Self::default().fused, optional_flag)?,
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
        self.fused != Some(true)
    }

    fn restore_state(&self, values: &Dict, param: &Tensor) -> Result<Self::State> {
        AdaptiveState::restore(values, param, self.fused == Some(true), self.fused == Some(true))
    }

    fn initial_state(&self, param: &Tensor, defaults: &Self) -> Result<Option<Self::State>> {
        use torch2rust_c10::{Complex, MemoryFormat, Scalar};
        let fused = self.fused == Some(true);
        let mut state = AdaptiveState::new(param, fused, fused)?;
        let v = defaults.initial_accumulator_value;
        let fill =
            if param.is_complex() { Scalar::ComplexDouble(Complex::new(v, v)) } else { v.into() };
        state.0.insert(
            "sum",
            ops::full_like::call(
                param,
                fill,
                None,
                None,
                None,
                None,
                Some(MemoryFormat::Preserve),
            )?,
        );
        Ok(Some(state))
    }

    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()> {
        self.try_update_scaled(entries, None, None)
    }
}

impl AdagradOpts {
    pub fn update_scaled(
        &self,
        entries: &mut [Entry<AdaptiveState>],
        grad_scale: Option<&Tensor>,
        found_inf: Option<&Tensor>,
    ) {
        self.try_update_scaled(entries, grad_scale, found_inf).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Apply a functional update with optional mixed-precision scaling.
    pub fn try_update_scaled(
        &self,
        entries: &mut [Entry<AdaptiveState>],
        grad_scale: Option<&Tensor>,
        found_inf: Option<&Tensor>,
    ) -> Result<()> {
        crate::optimizer::check_implementation(self.differentiable, self.foreach, self.fused)?;
        if self.fused != Some(true) && (grad_scale.is_some() || found_inf.is_some()) {
            return Err(torch2rust_c10::torch_error!(
                Assertion,
                "Expected grad_scale and found_inf to be None"
            ));
        }
        for entry in entries {
            let p = entry.param;
            check_mode(Self::NAME, self.foreach, self.differentiable, false, p)?;

            let state =
                entry.state.as_ref().ok_or_else(|| torch2rust_c10::torch_error!(Key, "'sum'"))?;
            let sum = state.tensor("sum")?;
            if self.fused == Some(true) {
                if p.is_complex() {
                    return Err(torch2rust_c10::torch_error!(
                        Runtime,
                        "`fused` does not support sparse grad or complex param"
                    ));
                }
                let scale = grad_scale.map(|x| x.try_to(p.device())).transpose()?;
                let overflow = found_inf.map(|x| x.try_to(p.device())).transpose()?;
                let step = state.advance()?;
                ops::_fused_adagrad_::call(
                    std::slice::from_ref(p),
                    std::slice::from_ref(&entry.grad),
                    std::slice::from_ref(sum),
                    std::slice::from_ref(&step),
                    self.lr,
                    self.lr_decay,
                    self.weight_decay,
                    self.eps,
                    self.maximize,
                    scale.as_ref(),
                    overflow.as_ref(),
                )?;
                if let Some(flag) = overflow {
                    ops::sub_::call(&step, &flag, 1.into())?;
                }
                continue;
            }
            let step = state.advance()?.try_item()?.to::<f64>()?;
            let rate = -self.lr / (1.0 + (step - 1.0) * self.lr_decay);
            let g = gradient(p, &entry.grad, self.maximize, self.weight_decay)?;
            let sum = real(sum)?;
            ops::addcmul_::call(&sum, &g, &g, 1.into())?;
            let std = ops::add_scalar::call(&ops::sqrt::call(&sum)?, self.eps.into(), 1.into())?;
            // Foreach rounds the scaled numerator before division.
            if self.foreach == Some(true) {
                let numerator = ops::mul_scalar::call(&g, rate.into())?;
                ops::addcdiv_::call(&real(p)?, &numerator, &std, 1.into())?;
            } else {
                ops::addcdiv_::call(&real(p)?, &g, &std, rate.into())?;
            }
        }
        Ok(())
    }
}
