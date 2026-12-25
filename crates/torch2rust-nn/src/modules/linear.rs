// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/linear.py (missing: Bilinear, LazyLinear)
//   merged  torch/csrc/api/include/torch/nn/modules/linear.h
//   merged  torch/csrc/api/include/torch/nn/options/linear.h
//   merged  torch/csrc/api/src/nn/modules/linear.cpp
//   merged  torch/csrc/api/src/nn/options/linear.cpp

//! Linear layers.

use super::module::Forward;
use super::python_bool;
use crate::{Module, Parameter, functional, init};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Device, Result, ScalarType};

/// Returns its input.
#[derive(Debug, Default, Module)]
pub struct Identity {
    /// Gives every module an address of its own, by which [`Module::modules`] knows it.
    _address: u8,
}

impl Identity {
    pub fn new() -> Identity {
        Identity::default()
    }
}

impl Forward<&Tensor> for Identity {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        Ok(input.shallow_clone())
    }
}

/// `y = x * weight^T + bias`, with inputs of the shape `(*, in_features)`.
///
/// The weights are drawn from a uniform distribution between `-1 / sqrt(in_features)` and
/// `1 / sqrt(in_features)`.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, Linear, LinearOpts};
///
/// let layer = Linear::new(20, 30);
/// assert_eq!(layer.forward(&randn([128, 20])).shape()[..], [128, 30]);
/// let layer = Linear::new_opts(20, 30, LinearOpts { bias: false, ..Default::default() });
/// assert!(layer.bias.is_none());
/// ```
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Linear {
    pub in_features: i64,
    pub out_features: i64,
    /// Has the shape `(out_features, in_features)`.
    pub weight: Parameter,
    pub bias: Option<Parameter>,
}

/// Optional arguments of [`Linear::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearOpts {
    pub bias: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for LinearOpts {
    fn default() -> LinearOpts {
        LinearOpts { bias: true, device: None, dtype: None }
    }
}

impl Linear {
    #[track_caller]
    pub fn new(in_features: i64, out_features: i64) -> Linear {
        Linear::new_opts(in_features, out_features, LinearOpts::default())
    }

    /// Like [`Linear::new`], but returns the error.
    pub fn try_new(in_features: i64, out_features: i64) -> Result<Linear> {
        Linear::try_new_opts(in_features, out_features, LinearOpts::default())
    }

    #[track_caller]
    pub fn new_opts(in_features: i64, out_features: i64, opts: LinearOpts) -> Linear {
        Linear::try_new_opts(in_features, out_features, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Linear::new_opts`], but returns the error.
    pub fn try_new_opts(in_features: i64, out_features: i64, opts: LinearOpts) -> Result<Linear> {
        let linear = Linear::try_uninit_opts(in_features, out_features, opts)?;
        linear.try_reset_parameters()?;
        Ok(linear)
    }

    /// A layer whose parameters have no values yet. [`Linear::try_reset_parameters`] draws them.
    pub fn try_uninit_opts(
        in_features: i64,
        out_features: i64,
        opts: LinearOpts,
    ) -> Result<Linear> {
        let parameter = |size: &[i64]| {
            Parameter::try_new(ops::empty::call(size, opts.dtype, None, opts.device, None, None)?)
        };
        let weight = parameter(&[out_features, in_features])?;
        let bias = if opts.bias { Some(parameter(&[out_features])?) } else { None };
        Ok(Linear { in_features, out_features, weight, bias })
    }

    /// Draws new weights.
    #[track_caller]
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Linear::reset_parameters`], but returns the error.
    pub fn try_reset_parameters(&self) -> Result<()> {
        init::reset_weight_and_bias(&self.weight, self.bias.as_ref())
    }

    fn extra_repr(&self) -> String {
        format!(
            "in_features={}, out_features={}, bias={}",
            self.in_features,
            self.out_features,
            python_bool(self.bias.is_some())
        )
    }
}

impl Forward<&Tensor> for Linear {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = functional::LinearOpts { bias: self.bias.as_deref() };
        functional::try_linear_opts(input, &self.weight, opts)
    }
}
