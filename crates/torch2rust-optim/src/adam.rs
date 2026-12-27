// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/adam.py (missing: capturable, differentiable, tensors as lr and betas, complex numbers, grad_scale)
//   merged  torch/csrc/api/include/torch/optim/adam.h
//   merged  torch/csrc/api/src/optim/adam.cpp

//! Adam.

use crate::optimizer::{
    Algorithm, Entry, Optimizer, ParamState, cast, check_implementation, check_supported, option,
    optional_flag, step_from,
};
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, torch_check_value, torch_error};

/// Adam (Kingma and Ba, 2014), which scales the step of every element by the size of its gradients so
/// far.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// # use torch2rust_nn::{Linear, Module};
/// # let model = Linear::new(4, 1);
/// use torch2rust_optim::{Adam, AdamOpts};
///
/// let optimizer = Adam::new(model.parameters(), AdamOpts { lr: 3e-4, ..Default::default() });
/// ```
pub type Adam = Optimizer<AdamOpts>;

/// The options of [`Adam`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamOpts {
    /// About how far an element moves in a step.
    pub lr: f64,
    /// How much the averages of the gradient and of its square keep of their old values.
    pub betas: (f64, f64),
    /// Added to the divisor, so that it is not zero.
    pub eps: f64,
    /// Adds this multiple of the parameter to its gradient.
    pub weight_decay: f64,
    /// Divides by the largest average so far (Reddi et al., 2018).
    pub amsgrad: bool,
    /// Accepted, but the fastest implementation is used in any case.
    pub foreach: Option<bool>,
    /// Goes uphill.
    pub maximize: bool,
    /// Not supported.
    pub capturable: bool,
    /// Not supported.
    pub differentiable: bool,
    /// Accepted, but the fastest implementation is used in any case.
    pub fused: Option<bool>,
    /// Shrinks the parameter itself instead of changing the gradient, as [`crate::AdamW`] does.
    pub decoupled_weight_decay: bool,
}

impl Default for AdamOpts {
    fn default() -> AdamOpts {
        AdamOpts {
            lr: 1e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            amsgrad: false,
            foreach: None,
            maximize: false,
            capturable: false,
            differentiable: false,
            fused: None,
            decoupled_weight_decay: false,
        }
    }
}

/// What [`Adam`] and [`crate::AdamW`] remember for a parameter.
pub struct AdamState {
    /// The number of steps, on the CPU, so that nobody waits for a GPU.
    step: Tensor,
    /// The average of the gradient.
    exp_avg: Tensor,
    /// The average of its square.
    exp_avg_sq: Tensor,
    /// The largest `exp_avg_sq` so far, with `amsgrad`.
    max_exp_avg_sq: Option<Tensor>,
}

impl AdamState {
    fn new(param: &Tensor, amsgrad: bool) -> Result<AdamState> {
        let zeros = || {
            let format = Some(MemoryFormat::Preserve);
            ops::zeros_like::call(param, None, None, None, None, format)
        };
        Ok(AdamState {
            step: Tensor::try_from_slice(&[0f32], [])?,
            exp_avg: zeros()?,
            exp_avg_sq: zeros()?,
            max_exp_avg_sq: if amsgrad { Some(zeros()?) } else { None },
        })
    }
}

impl ParamState for AdamState {
    fn to_dict(&self) -> Dict {
        let mut values = Dict::from([
            ("step", &self.step),
            ("exp_avg", &self.exp_avg),
            ("exp_avg_sq", &self.exp_avg_sq),
        ]);
        if let Some(max_exp_avg_sq) = &self.max_exp_avg_sq {
            values.insert("max_exp_avg_sq", max_exp_avg_sq);
        }
        values
    }

    fn from_dict(values: &Dict, param: &Tensor) -> Result<AdamState> {
        let max_exp_avg_sq = values.get("max_exp_avg_sq");
        Ok(AdamState {
            step: step_from(values.try_at("step")?)?,
            exp_avg: cast(values.try_at("exp_avg")?, param)?,
            exp_avg_sq: cast(values.try_at("exp_avg_sq")?, param)?,
            max_exp_avg_sq: max_exp_avg_sq.map(|value| cast(value, param)).transpose()?,
        })
    }

    fn from_own_dict(values: &Dict) -> Result<AdamState> {
        let own = |value: &IValue| value.try_to_tensor().map(|tensor| tensor.shallow_clone());
        Ok(AdamState {
            step: step_from(values.try_at("step")?)?,
            exp_avg: own(values.try_at("exp_avg")?)?,
            exp_avg_sq: own(values.try_at("exp_avg_sq")?)?,
            max_exp_avg_sq: values.get("max_exp_avg_sq").map(own).transpose()?,
        })
    }
}

impl Algorithm for AdamOpts {
    const NAME: &'static str = "Adam";
    type State = AdamState;

    fn check(&self) -> Result<()> {
        let AdamOpts { lr, betas, eps, weight_decay, .. } = *self;
        torch_check_value!(lr >= 0.0, "Invalid learning rate: {lr:?}");
        torch_check_value!(eps >= 0.0, "Invalid epsilon value: {eps:?}");
        for (index, beta) in [betas.0, betas.1].into_iter().enumerate() {
            torch_check_value!(
                (0.0..1.0).contains(&beta),
                "Invalid beta parameter at index {index}: {beta:?}"
            );
        }
        torch_check_value!(weight_decay >= 0.0, "Invalid weight_decay value: {weight_decay:?}");
        check_implementation(self.differentiable, self.foreach, self.fused)?;
        check_supported(Self::NAME, self.capturable, self.differentiable)
    }

    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("betas", self.betas.into()),
            ("eps", self.eps.into()),
            ("weight_decay", self.weight_decay.into()),
            ("amsgrad", self.amsgrad.into()),
            ("maximize", self.maximize.into()),
            ("foreach", self.foreach.into()),
            ("capturable", self.capturable.into()),
            ("differentiable", self.differentiable.into()),
            ("fused", self.fused.into()),
            ("decoupled_weight_decay", self.decoupled_weight_decay.into()),
        ])
    }

    fn from_dict(options: &Dict) -> Result<AdamOpts> {
        let betas = options.try_at("betas")?;
        let opts = AdamOpts {
            lr: options.try_at("lr")?.try_to_double()?,
            betas: (betas.try_at(0)?.try_to_double()?, betas.try_at(1)?.try_to_double()?),
            eps: options.try_at("eps")?.try_to_double()?,
            weight_decay: options.try_at("weight_decay")?.try_to_double()?,
            amsgrad: option(options, "amsgrad", false, IValue::try_to_bool)?,
            maximize: option(options, "maximize", false, IValue::try_to_bool)?,
            foreach: option(options, "foreach", None, optional_flag)?,
            capturable: option(options, "capturable", false, IValue::try_to_bool)?,
            differentiable: option(options, "differentiable", false, IValue::try_to_bool)?,
            fused: option(options, "fused", None, optional_flag)?,
            decoupled_weight_decay: option(
                options,
                "decoupled_weight_decay",
                false,
                IValue::try_to_bool,
            )?,
        };
        check_supported(Self::NAME, opts.capturable, opts.differentiable)?;
        Ok(opts)
    }

    fn update(&self, entries: &mut [Entry<AdamState>]) -> Result<()> {
        check_supported(Self::NAME, self.capturable, self.differentiable)?;
        let count = entries.len();
        let list = || Vec::with_capacity(count);
        let (mut params, mut grads, mut exp_avgs, mut exp_avg_sqs) =
            (list(), list(), list(), list());
        let (mut max_exp_avg_sqs, mut state_steps) = (Vec::new(), list());
        for entry in entries.iter_mut() {
            if entry.state.is_none() {
                *entry.state = Some(AdamState::new(entry.param, self.amsgrad)?);
            }
            let state = entry.state.as_ref().expect("it was just made");
            params.push(entry.param.shallow_clone());
            grads.push(entry.grad.shallow_clone());
            exp_avgs.push(state.exp_avg.shallow_clone());
            exp_avg_sqs.push(state.exp_avg_sq.shallow_clone());
            if self.amsgrad {
                let maximum = state.max_exp_avg_sq.as_ref();
                max_exp_avg_sqs.push(
                    maximum.ok_or_else(|| torch_error!(Key, "'max_exp_avg_sq'"))?.shallow_clone(),
                );
            }
            state_steps.push(state.step.shallow_clone());
        }
        // Preserve complex state in state_dict. The optimizer treats its components independently.
        for list in [&mut params, &mut grads, &mut exp_avgs, &mut exp_avg_sqs, &mut max_exp_avg_sqs]
        {
            for tensor in list {
                if tensor.is_complex() {
                    *tensor = ops::view_as_real::call(tensor)?;
                }
            }
        }
        for step in &state_steps {
            step.try_with_data_mut(|step: &mut [f32]| step[0] += 1.0)?;
        }
        // Each in-place operator rounds its output before the next one
        // reads it in the unfused algorithm.
        if params.first().is_some_and(|x| x.dtype().is_reduced_floating_type()) {
            for i in 0..count {
                let param = &params[i];
                let mut grad = if self.maximize {
                    ops::neg::call(&grads[i])?
                } else {
                    grads[i].shallow_clone()
                };
                if self.weight_decay != 0.0 {
                    if self.decoupled_weight_decay {
                        ops::mul_::call(
                            param,
                            &wrapped_scalar_tensor((1.0 - self.lr * self.weight_decay).into())?,
                        )?;
                    } else {
                        grad = ops::add::call(&grad, param, self.weight_decay.into())?;
                    }
                }
                let (avg, sq) = (&exp_avgs[i], &exp_avg_sqs[i]);
                ops::lerp__scalar::call(avg, &grad, (1.0 - self.betas.0).into())?;
                ops::mul_::call(sq, &wrapped_scalar_tensor(self.betas.1.into())?)?;
                ops::addcmul_::call(sq, &grad, &grad, (1.0 - self.betas.1).into())?;
                let variance = if let Some(max) = max_exp_avg_sqs.get(i) {
                    ops::maximum_out::call(max, sq, max)?
                } else {
                    sq.shallow_clone()
                };
                let t = state_steps[i].try_with_data(|x: &[f32]| f64::from(x[0]))?;
                let step = self.lr / (1.0 - self.betas.0.powf(t));
                let correction = (1.0 - self.betas.1.powf(t)).sqrt();
                let denom = ops::div_scalar::call(&ops::sqrt::call(&variance)?, correction.into())?;
                ops::add__scalar::call(&denom, self.eps.into(), 1.into())?;
                ops::addcdiv_::call(param, avg, &denom, (-step).into())?;
            }
            return Ok(());
        }
        let update = if self.decoupled_weight_decay {
            ops::_fused_adamw_::call
        } else {
            ops::_fused_adam_::call
        };
        update(
            &params,
            &grads,
            &exp_avgs,
            &exp_avg_sqs,
            &max_exp_avg_sqs,
            &state_steps,
            self.lr,
            self.betas.0,
            self.betas.1,
            self.weight_decay,
            self.eps,
            self.amsgrad,
            self.maximize,
            None,
            None,
        )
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

    fn uses_beta1(&self) -> bool {
        true
    }

    fn set_momentum(&mut self, momentum: f64) {
        self.betas.0 = momentum;
    }
}
