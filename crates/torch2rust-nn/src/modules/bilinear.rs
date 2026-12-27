// SPDX-License-Identifier: BSD-3-Clause

//! The two-input projection of linear.py.
use super::python_bool;
use crate::{Forward, LinearOpts, Module, Parameter, functional, init};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Result, torch_check_value};

pub type BilinearOpts = LinearOpts;

#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Bilinear {
    pub in1_features: i64,
    pub in2_features: i64,
    pub out_features: i64,
    pub weight: Parameter,
    pub bias: Option<Parameter>,
}

impl Bilinear {
    #[track_caller]
    pub fn new(in1_features: i64, in2_features: i64, out_features: i64) -> Self {
        Self::try_new(in1_features, in2_features, out_features).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_new(in1_features: i64, in2_features: i64, out_features: i64) -> Result<Self> {
        Self::try_new_opts(in1_features, in2_features, out_features, Default::default())
    }
    #[track_caller]
    pub fn new_opts(
        in1_features: i64,
        in2_features: i64,
        out_features: i64,
        opts: BilinearOpts,
    ) -> Self {
        Self::try_new_opts(in1_features, in2_features, out_features, opts)
            .unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_new_opts(
        in1_features: i64,
        in2_features: i64,
        out_features: i64,
        opts: BilinearOpts,
    ) -> Result<Self> {
        let layer = Self::try_uninit_opts(in1_features, in2_features, out_features, opts)?;
        layer.try_reset_parameters()?;
        Ok(layer)
    }
    pub fn try_uninit_opts(
        in1_features: i64,
        in2_features: i64,
        out_features: i64,
        opts: BilinearOpts,
    ) -> Result<Self> {
        let param = |s: &[i64]| {
            Parameter::try_new(ops::empty::call(s, opts.dtype, None, opts.device, None, None)?)
        };
        let weight = param(&[out_features, in1_features, in2_features])?;
        let bias = opts.bias.then(|| param(&[out_features])).transpose()?;
        Ok(Self { in1_features, in2_features, out_features, weight, bias })
    }
    #[track_caller]
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_reset_parameters(&self) -> Result<()> {
        torch_check_value!(
            self.in1_features > 0,
            "in1_features must be > 0, but got (in1_features={})",
            self.in1_features
        );
        let bound = 1.0 / (self.weight.try_size(1)? as f64).sqrt();
        for p in std::iter::once(&self.weight).chain(&self.bias) {
            init::try_uniform__opts(p, init::UniformOpts { a: -bound, b: bound, generator: None })?;
        }
        Ok(())
    }
    fn extra_repr(&self) -> String {
        format!(
            "in1_features={}, in2_features={}, out_features={}, bias={}",
            self.in1_features,
            self.in2_features,
            self.out_features,
            python_bool(self.bias.is_some())
        )
    }
}

impl Forward<(&Tensor, &Tensor)> for Bilinear {
    type Output = Tensor;
    fn try_forward(&self, (x, y): (&Tensor, &Tensor)) -> Result<Tensor> {
        functional::try_bilinear_opts(
            x,
            y,
            &self.weight,
            functional::BilinearOpts { bias: self.bias.as_deref() },
        )
    }
}
