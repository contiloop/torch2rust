// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/_muon.py (missing: tensor-valued learning rates in Rust)

//! Muon orthogonalizes the momentum update with a quintic Newton-Schulz iteration.

use crate::adaptive::scale_buffer;
use crate::optimizer::{Algorithm, Entry, Optimizer, option};
use crate::sgd::SGDState;
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Layout, MemoryFormat, Result, ScalarType, torch_check_value, torch_error};

/// Muon for two-dimensional parameters.
pub type Muon = Optimizer<MuonOpts>;

/// Options for [Muon].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuonOpts {
    pub lr: f64,
    pub weight_decay: f64,
    pub momentum: f64,
    pub nesterov: bool,
    pub ns_coefficients: (f64, f64, f64),
    pub eps: f64,
    pub ns_steps: i64,
    pub adjust_lr_fn: Option<&'static str>,
}

impl Default for MuonOpts {
    fn default() -> Self {
        Self {
            lr: 0.001,
            weight_decay: 0.1,
            momentum: 0.95,
            nesterov: true,
            ns_coefficients: (3.4445, -4.775, 2.0315),
            eps: 1e-7,
            ns_steps: 5,
            adjust_lr_fn: None,
        }
    }
}

impl MuonOpts {
    fn zeropower_via_newtonschulz(&self, grad: &Tensor) -> Result<Tensor> {
        torch_check_value!(
            self.ns_steps < 100,
            "Number of steps must be less than 100 for computational efficiency"
        );
        if grad.numel() == 0 {
            if grad.size(1) == 0 && matches!(self.adjust_lr_fn, None | Some("original")) {
                return Err(torch_error!(Runtime, "division by zero"));
            }
            return grad.try_to(ScalarType::BFloat16);
        }
        let (a, b, c) = self.ns_coefficients;
        let transpose = grad.size(0) > grad.size(1);
        let mut x = grad.try_to(ScalarType::BFloat16)?;
        if transpose {
            x = ops::t::call(&x)?;
        }
        let norm = ops::linalg_vector_norm::call(&x, 2.into(), None, false, None)?;
        ops::div_::call(&x, &ops::clamp_min::call(&norm, self.eps.into())?)?;
        for _ in 0..self.ns_steps {
            let gram = ops::mm::call(&x, &ops::t::call(&x)?)?;
            let update = ops::addmm::call(&gram, &gram, &gram, b.into(), c.into())?;
            x = ops::addmm::call(&x, &update, &x, a.into(), 1.into())?;
        }
        if transpose { ops::t::call(&x) } else { Ok(x) }
    }

    fn adjust_lr(&self, p: &Tensor) -> f64 {
        let (rows, cols) = (p.size(0) as f64, p.size(1) as f64);
        let ratio = match self.adjust_lr_fn {
            None | Some("original") => (rows / cols).max(1.0).sqrt(),
            Some("match_rms_adamw") => 0.2 * rows.max(cols).sqrt(),
            _ => 1.0,
        };
        self.lr * ratio
    }
}

impl Algorithm for MuonOpts {
    const NAME: &'static str = "Muon";
    type State = SGDState;
    fn check(&self) -> Result<()> {
        torch_check_value!(self.lr >= 0.0, "Learning rate should be >= 0 but is: {:?}", self.lr);
        torch_check_value!(
            self.momentum >= 0.0,
            "momentum should be >= 0 but is: {:?}",
            self.momentum
        );
        torch_check_value!(
            self.weight_decay >= 0.0,
            "weight decay should be >= 0 but is: {:?}",
            self.weight_decay
        );
        if let Some(name) = self.adjust_lr_fn {
            torch_check_value!(
                matches!(name, "original" | "match_rms_adamw"),
                "Adjust learning rate function {name} is not supported"
            );
        }
        Ok(())
    }
    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("weight_decay", self.weight_decay.into()),
            ("momentum", self.momentum.into()),
            ("nesterov", self.nesterov.into()),
            ("ns_coefficients", self.ns_coefficients.into()),
            ("eps", self.eps.into()),
            ("ns_steps", self.ns_steps.into()),
            ("adjust_lr_fn", self.adjust_lr_fn.into()),
        ])
    }
    fn from_dict(o: &Dict) -> Result<Self> {
        let d = Self::default();
        Ok(Self {
            lr: option(o, "lr", d.lr, IValue::try_to_double)?,
            weight_decay: option(o, "weight_decay", d.weight_decay, IValue::try_to_double)?,
            momentum: option(o, "momentum", d.momentum, IValue::try_to_double)?,
            nesterov: option(o, "nesterov", d.nesterov, IValue::try_to_bool)?,
            ns_coefficients: option(o, "ns_coefficients", d.ns_coefficients, |v| {
                torch_check_value!(
                    v.try_to_tuple()?.len() == 3,
                    "Coefficients must be a tuple of exactly 3 values"
                );
                Ok((
                    v.try_at(0)?.try_to_double()?,
                    v.try_at(1)?.try_to_double()?,
                    v.try_at(2)?.try_to_double()?,
                ))
            })?,
            eps: option(o, "eps", d.eps, IValue::try_to_double)?,
            ns_steps: option(o, "ns_steps", d.ns_steps, |v| Ok(v.try_to_double()? as i64))?,
            adjust_lr_fn: match o.get("adjust_lr_fn") {
                None | Some(IValue::None) => None,
                Some(value) => Some(match value.try_to_str()? {
                    "original" => "original",
                    "match_rms_adamw" => "match_rms_adamw",
                    name => {
                        return Err(torch_error!(
                            Value,
                            "Adjust learning rate function {name} is not supported"
                        ));
                    }
                }),
            },
        })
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
    fn set_momentum(&mut self, value: f64) {
        self.momentum = value;
    }
    fn bumps_version(&self) -> bool {
        true
    }
    fn initial_state(&self, param: &Tensor, _defaults: &Self) -> Result<Option<Self::State>> {
        torch_check_value!(
            param.dim() == 2,
            "Muon only supports 2D parameters whereas we found a parameter with size: torch.Size({:?})",
            param.sizes().as_slice()
        );
        Ok(None)
    }
    fn update(&self, entries: &mut [Entry<Self::State>]) -> Result<()> {
        for e in entries {
            if e.param.is_complex() {
                return Err(torch_error!(Runtime, "Muon does not support complex parameters"));
            }
            if e.grad.layout() == Layout::Sparse {
                return Err(torch_error!(Runtime, "Muon does not support sparse gradients"));
            }
            torch_check_value!(
                e.grad.dim() == 2 && e.param.dim() == 2,
                "Param gradient must be a 2D matrix"
            );
            let state = e.state.get_or_insert(SGDState { momentum_buffer: None });
            if state.momentum_buffer.is_none() {
                state.momentum_buffer = Some(ops::zeros_like::call(
                    &e.grad,
                    None,
                    None,
                    None,
                    None,
                    Some(MemoryFormat::Preserve),
                )?);
            }
            let buf = state.momentum_buffer.as_ref().expect("initialized above");
            ops::lerp__scalar::call(buf, &e.grad, (1.0 - self.momentum).into())?;
            let gradient = if self.nesterov {
                ops::lerp_scalar::call(&e.grad, buf, self.momentum.into())?
            } else {
                buf.shallow_clone()
            };
            let update = self.zeropower_via_newtonschulz(&gradient)?;
            let lr = self.adjust_lr(e.param);
            scale_buffer(e.param, 1.0 - self.lr * self.weight_decay, None)?;
            ops::add_::call(e.param, &update, (-lr).into())?;
        }
        Ok(())
    }
}
