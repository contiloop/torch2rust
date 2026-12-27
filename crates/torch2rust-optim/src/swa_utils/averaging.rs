// SPDX-License-Identifier: BSD-3-Clause

//! Tensor operations shared by the native and Python SWA interfaces.

use torch2rust_aten::{Dict, Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Device, Result, torch_check_value, torch_error};

#[derive(Clone, Copy)]
pub enum Count<'a> {
    Integer(i64),
    Tensor(&'a Tensor),
}

pub type AvgFn = Box<dyn Fn(&Tensor, &Tensor, Count<'_>) -> Result<Tensor> + Send + Sync>;
pub type MultiAvgFn = Box<dyn Fn(&[Tensor], &[Tensor], Count<'_>) -> Result<()> + Send + Sync>;

fn check_decay(decay: f64) -> Result<()> {
    torch_check_value!(
        !(decay < 0.0 || decay > 1.0),
        "Invalid decay value {decay} provided. Please provide a value in [0,1] range."
    );
    Ok(())
}

pub fn try_get_ema_avg_fn(decay: f64) -> Result<AvgFn> {
    check_decay(decay)?;
    Ok(Box::new(move |a, b, _| {
        let _guard = no_grad();
        a.try_mul_scalar(decay)?.try_add(&b.try_mul_scalar(1.0 - decay)?)
    }))
}

pub fn get_ema_avg_fn(decay: f64) -> AvgFn {
    try_get_ema_avg_fn(decay).unwrap_or_else(|e| panic!("{e}"))
}

pub fn get_swa_avg_fn() -> AvgFn {
    Box::new(|a, b, n| {
        let _guard = no_grad();
        let diff = b.try_sub(a)?;
        a.try_add(&match n {
            Count::Integer(i) => diff.try_div_scalar(i.wrapping_add(1))?,
            Count::Tensor(t) => diff.try_div(&t.try_add_scalar(1)?)?,
        })
    })
}

fn multi(decay: Option<f64>) -> MultiAvgFn {
    Box::new(move |dst, src, n| {
        let _guard = no_grad();
        let first = dst.first().ok_or_else(|| torch_error!(Index, "list index out of range"))?;
        let lerp = first.is_floating_point() || first.dtype().is_complex_type();
        if dst.len() != src.len() {
            if !lerp && decay.is_some() {
                return Err(torch_error!(Value, "zip() arguments have different lengths"));
            }
            return Err(torch_error!(Runtime, "Tensor lists must have the same number of tensors"));
        }
        let weight = match (decay, n) {
            (Some(d), _) => 1.0 - d,
            (None, Count::Integer(i)) => 1.0 / (i as f64 + 1.0),
            (None, Count::Tensor(t)) if lerp => {
                t.try_add_scalar(1)?.try_reciprocal()?.try_item()?.to::<f64>()?
            }
            _ => 0.0,
        };
        for (a, b) in dst.iter().zip(src) {
            if lerp {
                ops::lerp__scalar::call(a, b, weight.into())?;
            } else if let Some(d) = decay {
                a.try_copy_(&get_ema_avg_fn(d)(a, b, n)?)?;
            } else {
                let diff = b.try_sub(a)?;
                match n {
                    Count::Integer(_) => {
                        ops::add_::call(a, &diff, weight.into())?;
                    }
                    Count::Tensor(t) => {
                        ops::addcdiv_::call(a, &diff, &t.try_add_scalar(1)?, 1.into())?;
                    }
                }
            }
        }
        Ok(())
    })
}

pub fn try_get_ema_multi_avg_fn(decay: f64) -> Result<MultiAvgFn> {
    check_decay(decay)?;
    Ok(multi(Some(decay)))
}

pub fn get_ema_multi_avg_fn(decay: f64) -> MultiAvgFn {
    try_get_ema_multi_avg_fn(decay).unwrap_or_else(|e| panic!("{e}"))
}

pub fn get_swa_multi_avg_fn() -> MultiAvgFn {
    multi(None)
}

#[derive(Default)]
pub enum Average {
    #[default]
    Swa,
    Single(AvgFn),
    Multi(MultiAvgFn),
}

/// Named tensors in module registration order. Pass parameters and buffers separately.
pub type NamedTensors = Vec<(String, Tensor)>;

#[derive(Default)]
pub struct AveragedModelOpts {
    pub device: Option<Device>,
    pub average: Average,
    pub use_buffers: bool,
}

/// Independent model weights. Use the unprefixed module state with Module::load_state_dict.
pub struct AveragedModel {
    pub n_averaged: Tensor,
    parameters: NamedTensors,
    buffers: NamedTensors,
    pub average: Average,
    pub use_buffers: bool,
}

impl AveragedModel {
    pub fn try_new(
        parameters: &NamedTensors,
        buffers: &NamedTensors,
        opts: AveragedModelOpts,
    ) -> Result<Self> {
        let copy = |items: &NamedTensors| -> Result<NamedTensors> {
            items
                .iter()
                .map(|(name, t)| {
                    let v = t.try_detach()?.try_clone()?;
                    Ok((name.clone(), if let Some(d) = opts.device { v.try_to(d)? } else { v }))
                })
                .collect()
        };
        let n = Tensor::try_from_slice(&[0i64], [])?;
        Ok(Self {
            n_averaged: if let Some(d) = opts.device { n.try_to(d)? } else { n },
            parameters: copy(parameters)?,
            buffers: copy(buffers)?,
            average: opts.average,
            use_buffers: opts.use_buffers,
        })
    }

    pub fn new(parameters: &NamedTensors, buffers: &NamedTensors, opts: AveragedModelOpts) -> Self {
        Self::try_new(parameters, buffers, opts).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_update_parameters(
        &mut self,
        parameters: &NamedTensors,
        buffers: &NamedTensors,
    ) -> Result<()> {
        let n = self.n_averaged.try_item()?.to::<i64>()?;
        let mut groups: Vec<(Vec<Tensor>, Vec<Tensor>)> = Vec::new();
        for (items, source, average) in
            [(&self.parameters, parameters, true), (&self.buffers, buffers, self.use_buffers)]
        {
            torch_check_value!(items.len() == source.len(), "Mismatched model tensor counts");
            for ((_, a), (_, b)) in items.iter().zip(source) {
                let b = b.try_detach()?.try_to(a.device())?;
                if !average || n == 0 {
                    a.try_copy_(&b)?;
                } else if let Average::Single(f) = &self.average {
                    a.try_copy_(&f(a, &b, Count::Tensor(&self.n_averaged.try_to(a.device())?))?)?;
                } else {
                    let index = groups
                        .iter()
                        .position(|(g, _)| g[0].device() == a.device() && g[0].dtype() == a.dtype())
                        .unwrap_or_else(|| {
                            groups.push((Vec::new(), Vec::new()));
                            groups.len() - 1
                        });
                    groups[index].0.push(a.shallow_clone());
                    groups[index].1.push(b);
                }
            }
        }
        for (dst, src) in groups.into_iter().rev() {
            let count = self.n_averaged.try_to(dst[0].device())?;
            let n = Count::Tensor(&count);
            if let Average::Multi(f) = &self.average {
                f(&dst, &src, n)?;
            } else if dst[0].is_cuda() {
                get_swa_multi_avg_fn()(&dst, &src, n)?;
            } else {
                for (a, b) in dst.iter().zip(&src) {
                    a.try_copy_(&get_swa_avg_fn()(a, b, n)?)?;
                }
            }
        }
        ops::add__scalar::call(&self.n_averaged, 1.into(), 1.into())?;
        Ok(())
    }

    pub fn update_parameters(&mut self, parameters: &NamedTensors, buffers: &NamedTensors) {
        self.try_update_parameters(parameters, buffers).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn module_state_dict(&self) -> Dict {
        let mut state = Dict::new();
        for (name, t) in self.parameters.iter().chain(&self.buffers) {
            state.insert(name.clone(), t);
        }
        state
    }

    pub fn state_dict(&self) -> Dict {
        let mut state = Dict::new();
        state.insert("n_averaged", &self.n_averaged);
        for (name, t) in self.parameters.iter().chain(&self.buffers) {
            state.insert(format!("module.{name}"), t);
        }
        state
    }

    pub fn try_load_state_dict(&mut self, state: &Dict) -> Result<()> {
        let target = self.state_dict();
        torch_check_value!(target.len() == state.len(), "Mismatched model state size");
        for (key, value) in target.iter() {
            let src = state
                .get(key.clone())
                .ok_or_else(|| torch_error!(Runtime, "Missing model state entry"))?
                .try_to_tensor()?;
            let dst = value.try_to_tensor()?;
            torch_check_value!(dst.shape() == src.shape(), "Mismatched model tensor shape");
            dst.try_copy_(src)?;
        }
        Ok(())
    }

    pub fn load_state_dict(&mut self, state: &Dict) {
        self.try_load_state_dict(state).unwrap_or_else(|e| panic!("{e}"))
    }
}

pub type BatchNormVisitor<'a> =
    dyn FnMut(&mut Option<f64>, &dyn Fn() -> Result<()>) -> Result<()> + 'a;

/// Adapter for a Rust model whose BatchNorm layers can be visited mutably.
pub trait BatchNormModel {
    fn training(&self) -> bool;
    fn train(&mut self, training: bool);
    fn visit_batch_norm(&mut self, visit: &mut BatchNormVisitor<'_>) -> Result<()>;
    fn forward_batch(&mut self, input: &Tensor) -> Result<()>;
}

pub fn try_update_bn(
    loader: impl IntoIterator<Item = Tensor>,
    model: &mut impl BatchNormModel,
    device: Option<Device>,
) -> Result<()> {
    let _guard = no_grad();
    let mut momenta = Vec::new();
    model.visit_batch_norm(&mut |momentum, reset| {
        reset()?;
        momenta.push(momentum.take());
        Ok(())
    })?;
    if momenta.is_empty() {
        return Ok(());
    }
    let training = model.training();
    model.train(true);
    let result = loader.into_iter().try_for_each(|input| {
        let input = if let Some(d) = device { input.try_to(d)? } else { input };
        model.forward_batch(&input)
    });
    let mut saved = momenta.into_iter();
    model.visit_batch_norm(&mut |momentum, _| {
        *momentum = saved
            .next()
            .ok_or_else(|| torch_error!(Runtime, "BatchNorm layers changed during update"))?;
        Ok(())
    })?;
    model.train(training);
    result
}

pub fn update_bn(
    loader: impl IntoIterator<Item = Tensor>,
    model: &mut impl BatchNormModel,
    device: Option<Device>,
) {
    try_update_bn(loader, model, device).unwrap_or_else(|e| panic!("{e}"))
}
