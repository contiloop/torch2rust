// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/_adafactor.py (missing: tensor-valued learning rates in Rust)

//! Adafactor stores two smaller variance factors for matrix gradients.

use crate::adaptive::{AdaptiveState, scale_buffer};
use crate::optimizer::{Algorithm, Entry, Optimizer, option, optional_flag};
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Layout, Result, torch_check_value, torch_error};

/// Adafactor with factored second moments.
pub type Adafactor = Optimizer<AdafactorOpts>;

/// Options for [Adafactor].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdafactorOpts {
    pub lr: f64,
    pub beta2_decay: f64,
    pub eps: (Option<f64>, f64),
    pub d: f64,
    pub weight_decay: f64,
    pub foreach: Option<bool>,
    pub maximize: bool,
}

impl Default for AdafactorOpts {
    fn default() -> Self {
        Self {
            lr: 0.01,
            beta2_decay: -0.8,
            eps: (None, 0.001),
            d: 1.0,
            weight_decay: 0.0,
            foreach: None,
            maximize: false,
        }
    }
}

fn norm(x: &Tensor) -> Result<f64> {
    ops::linalg_vector_norm::call(x, 2.into(), None, false, None)?.try_item()?.to::<f64>()
}

fn variance(grad: &Tensor, state: &AdaptiveState, weight: f64, eps: f64) -> Result<Tensor> {
    if grad.dim() <= 1 {
        let v = state.tensor("variance")?;
        return ops::lerp__scalar::call(v, &ops::mul::call(grad, grad)?, weight.into());
    }
    let factor = |key: &str, dim: i64| -> Result<Tensor> {
        let norm = ops::linalg_vector_norm::call(grad, 2.into(), Some(&[dim]), true, None)?;
        let mean = ops::div_scalar::call(&ops::mul::call(&norm, &norm)?, grad.size(dim).into())?;
        ops::lerp__scalar::call(state.tensor(key)?, &mean, weight.into())
    };
    let row = factor("row_var", -1)?;
    let col = factor("col_var", -2)?;
    let mean = ops::mean_dim::call(&row, Some(&[-2]), true, None)?;
    ops::div::call(&ops::matmul::call(&row, &col)?, &ops::clamp_min::call(&mean, eps.into())?)
}

impl Algorithm for AdafactorOpts {
    const NAME: &'static str = "Adafactor";
    type State = AdaptiveState;
    fn check(&self) -> Result<()> {
        torch_check_value!(self.lr >= 0.0, "Learning rate should be >= 0 but is: {:?}", self.lr);
        torch_check_value!(
            self.beta2_decay <= 0.0,
            "beta2_decay should be <= 0 but is: {:?}",
            self.beta2_decay
        );
        if let Some(e) = self.eps.0 {
            torch_check_value!(e >= 0.0, "epsilon1 should be >= 0 but is: {e:?}");
        }
        torch_check_value!(self.eps.1 >= 0.0, "epsilon2 should be >= 0 but is: {:?}", self.eps.1);
        torch_check_value!(
            self.d >= 1.0,
            "Clipping threshold d should be >= 1 but is: {:?}",
            self.d
        );
        torch_check_value!(
            self.weight_decay >= 0.0,
            "weight_decay should be >= 0 but is: {:?}",
            self.weight_decay
        );
        Ok(())
    }
    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("beta2_decay", self.beta2_decay.into()),
            ("eps", self.eps.into()),
            ("d", self.d.into()),
            ("weight_decay", self.weight_decay.into()),
            ("foreach", self.foreach.into()),
            ("maximize", self.maximize.into()),
        ])
    }
    fn from_dict(o: &Dict) -> Result<Self> {
        let d = Self::default();
        Ok(Self {
            lr: option(o, "lr", d.lr, IValue::try_to_double)?,
            beta2_decay: option(o, "beta2_decay", d.beta2_decay, IValue::try_to_double)?,
            eps: option(o, "eps", d.eps, |v| {
                let first = v.try_at(0)?;
                Ok((
                    if first.is_none() { None } else { Some(first.try_to_double()?) },
                    v.try_at(1)?.try_to_double()?,
                ))
            })?,
            d: option(o, "d", d.d, IValue::try_to_double)?,
            weight_decay: option(o, "weight_decay", d.weight_decay, IValue::try_to_double)?,
            foreach: option(o, "foreach", d.foreach, optional_flag)?,
            maximize: option(o, "maximize", d.maximize, IValue::try_to_bool)?,
        })
    }
    fn lr(&self) -> f64 {
        self.lr
    }
    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }
    fn bumps_version(&self) -> bool {
        true
    }
    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()> {
        for e in entries.iter_mut() {
            if e.param.is_complex() {
                return Err(torch_error!(Runtime, "Adafactor does not support complex parameters"));
            }
            if e.grad.layout() == Layout::Sparse {
                return Err(torch_error!(Runtime, "Adafactor does not support sparse gradients"));
            }
            if e.state.is_none() {
                let mut state = AdaptiveState::new(e.param, false, false)?;
                if e.grad.dim() > 1 {
                    for (key, axis) in [("row_var", 1), ("col_var", 2)] {
                        let mut shape = e.grad.sizes();
                        let i = shape.len() - axis;
                        shape[i] = 1;
                        let v = ops::zeros::call(
                            &shape,
                            Some(e.grad.dtype()),
                            None,
                            Some(e.grad.device()),
                            None,
                        )?;
                        state.0.insert(key, v);
                    }
                } else {
                    state.zeros("variance", &e.grad)?;
                }
                *e.state = Some(state);
            }
        }
        for e in entries {
            let p = e.param;
            let state = e.state.as_ref().expect("initialized above");
            let grad =
                if self.maximize { ops::neg::call(&e.grad)? } else { e.grad.shallow_clone() };
            let eps = match self.eps.0 {
                Some(value) => value,
                None => {
                    let (bits, _) = p
                        .dtype()
                        .float_limits()
                        .ok_or_else(|| torch_error!(Type, "expected floating point parameters"))?;
                    2.0_f64.powi(1 - bits as i32)
                }
            };
            let step = state.advance()?.try_item()?.to::<f64>()?;
            let size = (p.numel() as f64).sqrt();
            if size == 0.0 {
                return Err(torch_error!(Runtime, "float division by zero"));
            }
            let alpha = self.eps.1.max(norm(p)? / size) * self.lr.min(step.sqrt().recip());
            if self.weight_decay != 0.0 {
                scale_buffer(p, 1.0 - self.lr * self.weight_decay, self.foreach)?;
            }
            let v = variance(&grad, state, step.powf(self.beta2_decay), eps)?;
            let inv = ops::rsqrt::call(&ops::clamp_min::call(&v, (eps * eps).into())?)?;
            let update = ops::mul::call(&inv, &grad)?;
            let rate = -alpha / (norm(&update)? / (size * self.d)).max(1.0);
            if self.foreach == Some(true) {
                scale_buffer(&update, rate, self.foreach)?;
                ops::add_::call(p, &update, 1.into())?;
            } else {
                ops::add_::call(p, &update, rate.into())?;
            }
        }
        Ok(())
    }
}
