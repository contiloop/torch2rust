// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/sgd.py (missing: differentiable, a tensor as lr or weight_decay, sparse gradients, grad_scale)
//   merged  torch/csrc/api/include/torch/optim/sgd.h
//   merged  torch/csrc/api/src/optim/sgd.cpp

//! Stochastic gradient descent.

use crate::optimizer::{
    Algorithm, Entry, Optimizer, ParamState, cast, check_implementation, check_supported, option,
    optional_flag,
};
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{Result, torch_check_value};

/// Stochastic gradient descent, with momentum if wanted.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// # use torch2rust_nn::{Linear, Module};
/// # let model = Linear::new(4, 1);
/// use torch2rust_optim::{SGD, SGDOpts};
///
/// let opts = SGDOpts { lr: 0.1, momentum: 0.9, ..Default::default() };
/// let optimizer = SGD::new(model.parameters(), opts);
/// ```
pub type SGD = Optimizer<SGDOpts>;

/// The options of [`SGD`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SGDOpts {
    /// How far a step goes, relative to the gradient.
    pub lr: f64,
    /// How much of the direction of the steps before is kept.
    pub momentum: f64,
    /// How much less the gradient counts in the direction that is kept.
    pub dampening: f64,
    /// Adds this multiple of the parameter to its gradient.
    pub weight_decay: f64,
    /// Nesterov's momentum, which needs `momentum` and no `dampening`.
    pub nesterov: bool,
    /// Goes uphill.
    pub maximize: bool,
    /// Accepted, but the fastest implementation is used in any case.
    pub foreach: Option<bool>,
    /// Not supported.
    pub differentiable: bool,
    /// Accepted, but the fastest implementation is used in any case.
    pub fused: Option<bool>,
}

impl Default for SGDOpts {
    fn default() -> SGDOpts {
        SGDOpts {
            lr: 1e-3,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            maximize: false,
            foreach: None,
            differentiable: false,
            fused: None,
        }
    }
}

/// What [`SGD`] remembers for a parameter.
pub struct SGDState {
    pub(crate) momentum_buffer: Option<Tensor>,
}

impl ParamState for SGDState {
    fn to_dict(&self) -> Dict {
        Dict::from([("momentum_buffer", IValue::from(self.momentum_buffer.clone()))])
    }

    fn from_dict(values: &Dict, param: &Tensor) -> Result<SGDState> {
        let buffer = values.get("momentum_buffer").filter(|buffer| !buffer.is_none());
        Ok(SGDState { momentum_buffer: buffer.map(|buffer| cast(buffer, param)).transpose()? })
    }

    fn from_own_dict(values: &Dict) -> Result<SGDState> {
        let buffer = values.get("momentum_buffer").filter(|buffer| !buffer.is_none());
        let buffer = buffer.map(|buffer| buffer.try_to_tensor().map(|b| b.shallow_clone()));
        Ok(SGDState { momentum_buffer: buffer.transpose()? })
    }
}

impl Algorithm for SGDOpts {
    const NAME: &'static str = "SGD";
    type State = SGDState;

    fn check(&self) -> Result<()> {
        let SGDOpts { lr, momentum, dampening, weight_decay, .. } = *self;
        // NaN passes, as in Python.
        let is_negative = |number: f64| number < 0.0;
        torch_check_value!(!is_negative(lr), "Invalid learning rate: {lr:?}");
        torch_check_value!(!is_negative(momentum), "Invalid momentum value: {momentum:?}");
        torch_check_value!(
            !is_negative(weight_decay),
            "Invalid weight_decay value: {weight_decay:?}"
        );
        torch_check_value!(
            !(self.nesterov && (momentum <= 0.0 || dampening != 0.0)),
            "Nesterov momentum requires a momentum and zero dampening"
        );
        check_implementation(self.differentiable, self.foreach, self.fused)?;
        check_supported(Self::NAME, false, self.differentiable)
    }

    fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("momentum", self.momentum.into()),
            ("dampening", self.dampening.into()),
            ("weight_decay", self.weight_decay.into()),
            ("nesterov", self.nesterov.into()),
            ("maximize", self.maximize.into()),
            ("foreach", self.foreach.into()),
            ("differentiable", self.differentiable.into()),
            ("fused", self.fused.into()),
        ])
    }

    fn from_dict(options: &Dict) -> Result<SGDOpts> {
        let opts = SGDOpts {
            lr: options.try_at("lr")?.try_to_double()?,
            momentum: options.try_at("momentum")?.try_to_double()?,
            dampening: options.try_at("dampening")?.try_to_double()?,
            weight_decay: options.try_at("weight_decay")?.try_to_double()?,
            nesterov: option(options, "nesterov", false, IValue::try_to_bool)?,
            maximize: option(options, "maximize", false, IValue::try_to_bool)?,
            foreach: option(options, "foreach", None, optional_flag)?,
            differentiable: option(options, "differentiable", false, IValue::try_to_bool)?,
            fused: option(options, "fused", None, optional_flag)?,
        };
        check_supported(Self::NAME, false, opts.differentiable)?;
        Ok(opts)
    }

    fn update(&self, entries: &mut [Entry<SGDState>]) -> Result<()> {
        check_supported(Self::NAME, false, self.differentiable)?;
        if self.momentum == 0.0 {
            return self.update_with(entries, &[], false);
        }
        // Which parameters have no buffer yet differs, because some got their gradient later.
        let has_buffer = |entry: &Entry<SGDState>| {
            entry.state.as_ref().is_some_and(|state| state.momentum_buffer.is_some())
        };
        entries.sort_by_key(has_buffer);
        let num_new = entries.partition_point(|entry| !has_buffer(entry));
        let (new, old) = entries.split_at_mut(num_new);
        if !old.is_empty() {
            let buffers =
                old.iter().filter_map(|entry| entry.state.as_ref()?.momentum_buffer.clone());
            self.update_with(old, &buffers.collect::<Vec<_>>(), false)?;
        }
        if !new.is_empty() {
            let empty = |entry: &Entry<SGDState>| {
                ops::empty_like::call(&entry.grad, None, None, None, None, None)
            };
            let buffers = new.iter().map(empty).collect::<Result<Vec<_>>>()?;
            self.update_with(new, &buffers, true)?;
            for (entry, buffer) in new.iter_mut().zip(buffers) {
                *entry.state = Some(SGDState { momentum_buffer: Some(buffer) });
            }
        }
        Ok(())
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

    fn set_momentum(&mut self, momentum: f64) {
        self.momentum = momentum;
    }
}

impl SGDOpts {
    fn update_with(
        &self,
        entries: &[Entry<SGDState>],
        buffers: &[Tensor],
        is_first_step: bool,
    ) -> Result<()> {
        if entries
            .first()
            .is_some_and(|e| e.param.dtype().is_reduced_floating_type() || e.param.is_complex())
        {
            for (i, entry) in entries.iter().enumerate() {
                let param = entry.param;
                let mut grad = if self.maximize {
                    ops::neg::call(&entry.grad)?
                } else {
                    entry.grad.shallow_clone()
                };
                if self.weight_decay != 0.0 {
                    grad = ops::add::call(&grad, param, self.weight_decay.into())?;
                }
                if let Some(buffer) = buffers.get(i) {
                    if is_first_step {
                        ops::copy_::call(buffer, &grad, false)?;
                    } else {
                        ops::mul_::call(buffer, &wrapped_scalar_tensor(self.momentum.into())?)?;
                        ops::add_::call(buffer, &grad, (1.0 - self.dampening).into())?;
                    }
                    grad = if self.nesterov {
                        ops::add::call(&grad, buffer, self.momentum.into())?
                    } else {
                        buffer.shallow_clone()
                    };
                }
                ops::add_::call(param, &grad, (-self.lr).into())?;
            }
            return Ok(());
        }
        let params: Vec<Tensor> = entries.iter().map(|entry| entry.param.shallow_clone()).collect();
        let grads: Vec<Tensor> = entries.iter().map(|entry| entry.grad.shallow_clone()).collect();
        ops::_fused_sgd_::call(
            &params,
            &grads,
            buffers,
            self.weight_decay,
            self.momentum,
            self.lr,
            self.dampening,
            self.nesterov,
            self.maximize,
            is_first_step,
            None,
            None,
        )
    }
}

/// Inputs supplied by a gradient scaler to the fused optimizer functions.
#[derive(Default, Clone, Copy)]
pub struct GradScale<'a> {
    pub grad_scale: Option<&'a Tensor>,
    pub found_inf: Option<&'a Tensor>,
}

impl GradScale<'_> {
    pub(crate) fn check_unfused(&self) -> Result<()> {
        if self.grad_scale.is_some() || self.found_inf.is_some() {
            return Err(torch2rust_c10::torch_error!(
                Assertion,
                "Expected grad_scale and found_inf to be None"
            ));
        }
        Ok(())
    }
}

/// Standalone SGD borrows the gradients and installs new momentum buffers in the caller's list.
pub fn try_sgd(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: &mut [Option<Tensor>],
    opts: SGDOpts,
    has_sparse_grad: bool,
    scale: GradScale<'_>,
) -> Result<()> {
    try_sgd_with_lr(params, grads, buffers, opts, has_sparse_grad, scale, None)
}

#[doc(hidden)]
pub fn try_sgd_with_lr(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: &mut [Option<Tensor>],
    opts: SGDOpts,
    has_sparse_grad: bool,
    scale: GradScale<'_>,
    tensor_lr: Option<&Tensor>,
) -> Result<()> {
    use torch2rust_c10::torch_error;
    if params.is_empty() {
        return Ok(());
    }
    if grads.len() != params.len() || (opts.momentum != 0.0 && params.len() != buffers.len()) {
        return Err(torch_error!(Index, "list index out of range"));
    }
    let foreach = opts.foreach.unwrap_or(opts.fused.is_none() && params[0].is_cuda());
    if !foreach && opts.fused == Some(true) {
        if has_sparse_grad {
            return Err(torch_error!(Runtime, "`_fused_sgd` does not support sparse gradients"));
        }
        let first = opts.momentum != 0.0 && buffers.iter().all(Option::is_none);
        let mut active = Vec::new();
        if opts.momentum != 0.0 {
            for (slot, g) in buffers.iter_mut().zip(grads) {
                if first {
                    *slot = Some(ops::empty_like::call(g, None, None, None, None, None)?);
                }
                active.push(
                    slot.as_ref()
                        .ok_or_else(|| torch_error!(Type, "expected a momentum buffer tensor"))?
                        .shallow_clone(),
                );
            }
        }
        return ops::_fused_sgd_::call(
            params,
            grads,
            &active,
            opts.weight_decay,
            opts.momentum,
            opts.lr,
            opts.dampening,
            opts.nesterov,
            opts.maximize,
            first,
            scale.grad_scale,
            scale.found_inf,
        );
    }
    scale.check_unfused()?;
    let scale_all = foreach && buffers.iter().all(Option::is_some);
    for (i, (p, g)) in params.iter().zip(grads).enumerate() {
        let mut grad = if opts.maximize { ops::neg::call(g)? } else { g.shallow_clone() };
        if opts.weight_decay != 0.0 {
            grad = ops::add::call(&grad, p, opts.weight_decay.into())?;
        }
        if opts.momentum != 0.0 {
            let buf = match &mut buffers[i] {
                Some(buf) => {
                    crate::adaptive::scale_buffer(buf, opts.momentum, Some(scale_all))?;
                    ops::add_::call(buf, &grad, (1.0 - opts.dampening).into())?
                }
                slot @ None => {
                    let buf = ops::clone::call(&ops::detach::call(&grad)?, None)?;
                    *slot = Some(buf.shallow_clone());
                    buf
                }
            };
            grad = if !opts.nesterov {
                buf
            } else if foreach {
                ops::add_::call(&grad, &buf, opts.momentum.into())?
            } else {
                ops::add::call(&grad, &buf, opts.momentum.into())?
            };
        }
        if let Some(lr) = tensor_lr.filter(|lr| lr.requires_grad()) {
            if foreach {
                return Err(torch_error!(
                    Type,
                    "_foreach_add_() does not accept a differentiable tensor as alpha"
                ));
            }
            ops::addcmul_::call(p, &grad, &ops::view::call(lr, &[])?, (-1).into())?;
        } else {
            ops::add_::call(p, &grad, (-opts.lr).into())?;
        }
    }
    Ok(())
}

pub fn sgd(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: &mut [Option<Tensor>],
    opts: SGDOpts,
    has_sparse_grad: bool,
    scale: GradScale<'_>,
) {
    try_sgd(params, grads, buffers, opts, has_sparse_grad, scale).unwrap_or_else(|e| panic!("{e}"))
}
