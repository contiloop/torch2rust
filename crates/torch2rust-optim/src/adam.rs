// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/adam.py (missing: capturable, differentiable, tensors as lr and betas, complex numbers, grad_scale)
//   merged  torch/csrc/api/include/torch/optim/adam.h
//   merged  torch/csrc/api/src/optim/adam.cpp

//! Adam.

use crate::optimizer::{
    Algorithm, Entry, Optimizer, ParamState, cast, check_implementation, check_supported, option,
    optional_flag,
};
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{
    DeviceType, MemoryFormat, Result, ScalarType, get_default_dtype, torch_check_value, torch_error,
};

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
    /// Keeps the step on the parameter device when enabled.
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
    /// The step stays on the CPU unless the group needs it on the parameter device.
    step: Tensor,
    /// The average of the gradient.
    exp_avg: Tensor,
    /// The average of its square.
    exp_avg_sq: Tensor,
    /// The largest `exp_avg_sq` so far, with `amsgrad`.
    max_exp_avg_sq: Option<Tensor>,
}

fn scalar_dtype() -> ScalarType {
    if get_default_dtype() == ScalarType::Double { ScalarType::Double } else { ScalarType::Float }
}

// Older checkpoints contain a number. Keep tensor handles from the Python state intact.
fn step_from(value: &IValue) -> Result<Tensor> {
    match value {
        IValue::Tensor(step) => Ok(step.shallow_clone()),
        number if scalar_dtype() == ScalarType::Double => {
            Tensor::try_from_slice(&[number.try_to_double()?], [])
        }
        number => Tensor::try_from_slice(&[number.try_to_double()? as f32], []),
    }
}

impl AdamOpts {
    fn device_step(&self) -> bool {
        self.fused == Some(true) || self.capturable
    }

    fn place_step(&self, state: &mut AdamState, param: &Tensor) -> Result<()> {
        if self.device_step() {
            if state.step.device() != param.device() || state.step.dtype() != ScalarType::Float {
                state.step = state.step.try_to((param.device(), ScalarType::Float))?;
            }
        } else if !state.step.is_cpu() {
            state.step = state.step.try_cpu()?;
        }
        Ok(())
    }

    fn new_state(&self, param: &Tensor) -> Result<AdamState> {
        let zeros = || {
            let format = Some(MemoryFormat::Preserve);
            ops::zeros_like::call(param, None, None, None, None, format)
        };
        let (device, dtype) = if self.device_step() {
            (param.device(), ScalarType::Float)
        } else {
            (DeviceType::CPU.into(), scalar_dtype())
        };
        Ok(AdamState {
            step: ops::zeros::call(&[], Some(dtype), None, Some(device), None)?,
            exp_avg: zeros()?,
            exp_avg_sq: zeros()?,
            max_exp_avg_sq: if self.amsgrad { Some(zeros()?) } else { None },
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
        // A capturable checkpoint can be inspected even where capture cannot run.
        check_supported(Self::NAME, false, opts.differentiable)?;
        Ok(opts)
    }

    fn restore_state(&self, values: &Dict, param: &Tensor) -> Result<AdamState> {
        let mut state = AdamState::from_dict(values, param)?;
        self.place_step(&mut state, param)?;
        Ok(state)
    }

    fn update(&self, entries: &mut [Entry<AdamState>]) -> Result<()> {
        check_supported(Self::NAME, self.capturable, self.differentiable)?;
        let count = entries.len();
        let list = || Vec::with_capacity(count);
        let (mut params, mut grads, mut exp_avgs, mut exp_avg_sqs) =
            (list(), list(), list(), list());
        let (mut max_exp_avg_sqs, mut state_steps) = (Vec::new(), list());
        for entry in entries.iter_mut() {
            if let Some(state) = entry.state.as_mut() {
                // Python lends the optimizer its state anew on every update.
                self.place_step(state, entry.param)?;
            } else {
                *entry.state = Some(self.new_state(entry.param)?);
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
            ops::add__scalar::call(step, 1.into(), 1.into())?;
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
                let t = state_steps[i].try_item()?.to::<f64>()?;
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

/// State supplied by the caller of the functional Adam and AdamW updates.
#[derive(Clone, Copy)]
pub struct AdamBuffers<'a> {
    pub exp_avgs: &'a [Tensor],
    pub exp_avg_sqs: &'a [Tensor],
    pub max_exp_avg_sqs: &'a [Tensor],
    pub state_steps: &'a [Tensor],
}

/// Updates tensors in place without reading or replacing parameter gradients.
pub fn try_adam(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: AdamBuffers<'_>,
    opts: AdamOpts,
    scale: crate::sgd::GradScale<'_>,
) -> Result<()> {
    try_adam_with_tensors(params, grads, buffers, opts, scale, AdamTensors::default())
}

/// Tensor-valued hyperparameters retained for autograd.
#[derive(Default, Clone, Copy)]
pub struct AdamTensors<'a> {
    pub lr: Option<&'a Tensor>,
    pub beta1: Option<&'a Tensor>,
    pub beta2: Option<&'a Tensor>,
}

#[doc(hidden)]
pub fn try_adam_with_tensors(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: AdamBuffers<'_>,
    opts: AdamOpts,
    scale: crate::sgd::GradScale<'_>,
    tensors: AdamTensors<'_>,
) -> Result<()> {
    use crate::adaptive::{average, check_mode, gradient, one_minus, real, scale_buffer};
    let AdamBuffers { exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps } = buffers;
    let count = params.len();
    if count == 0 {
        return Ok(());
    }
    if [grads, exp_avgs, exp_avg_sqs, state_steps].iter().any(|x| x.len() != count)
        || (opts.amsgrad && max_exp_avg_sqs.len() != count)
    {
        return Err(torch_error!(Index, "list index out of range"));
    }
    let (beta1, beta2) = opts.betas;
    if opts.fused == Some(true) {
        if opts.differentiable {
            return Err(torch_error!(
                Runtime,
                "Adam with fused=True does not support differentiable=True"
            ));
        }
        let update = if opts.decoupled_weight_decay {
            ops::_fused_adamw_::call
        } else {
            ops::_fused_adam_::call
        };
        for step in state_steps {
            ops::add__scalar::call(step, 1.into(), 1.into())?;
        }
        update(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            if opts.amsgrad { max_exp_avg_sqs } else { &[] },
            state_steps,
            opts.lr,
            beta1,
            beta2,
            opts.weight_decay,
            opts.eps,
            opts.amsgrad,
            opts.maximize,
            scale.grad_scale,
            scale.found_inf,
        )?;
        if let Some(inf) = scale.found_inf {
            for step in state_steps {
                ops::sub_::call(step, inf, 1.into())?;
            }
        }
        return Ok(());
    }
    scale.check_unfused()?;
    let scalar = |value: &Tensor| ops::view::call(value, &[]);
    let lr = tensors.lr.map(scalar).transpose()?;
    let b1 = tensors.beta1.map(scalar).transpose()?;
    let b2 = tensors.beta2.map(scalar).transpose()?;
    for (i, param) in params.iter().enumerate() {
        let step = &state_steps[i];
        let foreach =
            opts.foreach.unwrap_or(opts.fused.is_none() && param.is_cuda() && !opts.differentiable);
        for t in [param, step] {
            check_mode("Adam", Some(foreach), opts.differentiable, opts.capturable, t)?;
        }
        ops::add__scalar::call(step, 1.into(), 1.into())?;
        let p = real(param)?;
        let decay = if opts.decoupled_weight_decay && opts.weight_decay != 0.0 {
            if let Some(lr) = &lr {
                let factor = one_minus(&ops::mul_scalar::call(lr, opts.weight_decay.into())?)?;
                ops::mul_::call(&p, &factor)?;
            } else {
                scale_buffer(&p, 1.0 - opts.lr * opts.weight_decay, Some(foreach))?;
            }
            0.0
        } else {
            opts.weight_decay
        };
        let grad = gradient(param, &grads[i], opts.maximize, decay)?;
        let avg = real(&exp_avgs[i])?;
        let sq = real(&exp_avg_sqs[i])?;
        if let Some(b) = &b1 {
            let beta = b.try_to((avg.device(), avg.dtype()))?;
            ops::lerp_::call(&avg, &grad, &one_minus(&beta)?)?;
        } else {
            ops::lerp__scalar::call(&avg, &grad, (1.0 - beta1).into())?;
        }
        if let Some(b) = b2.as_ref().filter(|b| b.requires_grad()) {
            if !opts.differentiable {
                ops::mul_::call(&sq, b)?;
                return Err(torch_error!(
                    Type,
                    "addcmul_(): argument 'value' must be Number, not Tensor"
                ));
            }
            ops::lerp_::call(&sq, &ops::square::call(&grad)?, &one_minus(b)?)?;
        } else {
            average(&sq, &grad, beta2, Some(foreach))?;
        }
        let variance = if opts.amsgrad {
            let max = real(&max_exp_avg_sqs[i])?;
            let old = if opts.differentiable {
                ops::clone::call(&max, None)?
            } else {
                max.shallow_clone()
            };
            ops::copy_::call(&max, &ops::maximum::call(&old, &sq)?, false)?
        } else {
            sq
        };
        let root = ops::sqrt::call(&variance)?;
        if opts.capturable || opts.differentiable {
            // Backward needs the exponent as it was before a later step changed it.
            let correction = |beta: f64, tensor: Option<&Tensor>| -> Result<Tensor> {
                let power = if let Some(b) = tensor {
                    let count = if b.requires_grad() {
                        ops::clone::call(step, None)?
                    } else {
                        step.shallow_clone()
                    };
                    ops::pow_tensor_tensor::call(b, &count)?
                } else {
                    ops::pow_scalar::call(beta.into(), step)?
                };
                one_minus(&power)
            };
            let first = correction(beta1, b1.as_ref())?;
            let second = ops::sqrt::call(&correction(beta2, b2.as_ref())?)?;
            let rate = if let Some(lr) = &lr {
                ops::neg::call(&ops::div::call(lr, &first)?)?
            } else {
                ops::mul_scalar::call(&ops::reciprocal::call(&first)?, (-opts.lr).into())?
            };
            let denom = if foreach {
                let ratio = ops::div::call(&root, &second)?;
                ops::div::call(&ops::add_scalar::call(&ratio, opts.eps.into(), 1.into())?, &rate)?
            } else {
                let ratio = ops::div::call(&root, &ops::mul::call(&second, &rate)?)?;
                let epsilon =
                    ops::mul_scalar::call(&ops::reciprocal::call(&rate)?, opts.eps.into())?;
                ops::add::call(&ratio, &epsilon, 1.into())?
            };
            let numerator = if opts.differentiable { ops::clone::call(&avg, None)? } else { avg };
            ops::addcdiv_::call(&p, &numerator, &denom, 1.into())?;
        } else {
            if lr.as_ref().is_some_and(Tensor::requires_grad)
                || b1.as_ref().is_some_and(Tensor::requires_grad)
            {
                return Err(torch_error!(
                    Type,
                    "addcdiv_(): argument 'value' must be Number, not Tensor"
                ));
            }
            let t = step.try_item()?.to::<f64>()?;
            let rate = -opts.lr / (1.0 - beta1.powf(t));
            let correction = (1.0 - beta2.powf(t)).sqrt();
            let denom = ops::div_scalar::call(&root, correction.into())?;
            ops::add__scalar::call(&denom, opts.eps.into(), 1.into())?;
            ops::addcdiv_::call(&p, &avg, &denom, rate.into())?;
        }
    }
    Ok(())
}

pub fn adam(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: AdamBuffers<'_>,
    opts: AdamOpts,
    scale: crate::sgd::GradScale<'_>,
) {
    try_adam(params, grads, buffers, opts, scale).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdamW, AdamWOpts};

    #[test]
    fn checkpoint_group_controls_step_dtype() -> Result<()> {
        torch2rust_autograd::register();
        torch2rust_cpu::register();
        let param = Tensor::from_slice(&[1f32], [1]).requires_grad_();
        let count = Tensor::from_slice(&[3f64], []);
        let mut state = AdamOpts::default().new_state(&param)?.to_dict();
        state.insert("step", &count);
        for fused in [true, false] {
            let mut saved =
                Adam::new([&param], AdamOpts { fused: Some(fused), ..Default::default() })
                    .state_dict();
            saved.insert("state", Dict::from([(0, state.clone())]));
            let mut opt =
                AdamW::new([&param], AdamWOpts { fused: Some(!fused), ..Default::default() });
            opt.load_state_dict(&saved);
            let loaded = opt.state_dict();
            let step = loaded["state"][0]["step"].to_tensor();
            assert_eq!(step.dtype(), if fused { ScalarType::Float } else { count.dtype() });
            assert_eq!(step.is_same(&count), !fused);
            param.set_grad(Some(&Tensor::from_slice(&[1f32], [1])));
            let before = step.try_item()?.to::<f64>()?;
            opt.try_step()?;
            assert_eq!(step.try_item()?.to::<f64>()?, before + 1.0);
        }
        Ok(())
    }
}
