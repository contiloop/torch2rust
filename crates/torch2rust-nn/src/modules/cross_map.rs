// SPDX-License-Identifier: BSD-3-Clause

//! The legacy CrossMapLRN2d module and its autograd function in _functions.py.
use super::python_float;
use crate::{Forward, Module};
use std::sync::Arc;
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::{
    VariableList,
    custom_function::{Function, FunctionCtx, try_apply},
};
use torch2rust_c10::{Result, torch_check, torch_check_value, torch_error};

#[derive(Debug, Clone, Copy)]
pub struct CrossMapLRN2dOpts {
    pub alpha: f64,
    pub beta: f64,
    pub k: f64,
}

impl Default for CrossMapLRN2dOpts {
    fn default() -> Self {
        Self { alpha: 1e-4, beta: 0.75, k: 1. }
    }
}

#[derive(Debug, Clone, Copy, Module)]
#[module(extra_repr)]
pub struct CrossMapLRN2d {
    pub size: i64,
    pub alpha: f64,
    pub beta: f64,
    pub k: f64,
}

impl CrossMapLRN2d {
    pub fn new(size: i64) -> Self {
        Self::new_opts(size, Default::default())
    }
    pub fn new_opts(size: i64, opts: CrossMapLRN2dOpts) -> Self {
        Self { size, alpha: opts.alpha, beta: opts.beta, k: opts.k }
    }
    fn extra_repr(&self) -> String {
        format!(
            "{}, alpha={}, beta={}, k={}",
            self.size,
            python_float(self.alpha),
            python_float(self.beta),
            self.k
        )
    }
}

impl Forward<&Tensor> for CrossMapLRN2d {
    type Output = Tensor;
    fn try_forward(&self, x: &Tensor) -> Result<Tensor> {
        try_apply(Arc::new(*self), vec![Some(x.shallow_clone())])?
            .pop()
            .flatten()
            .ok_or_else(|| torch_error!(Runtime, "missing CrossMapLRN2d output"))
    }
}

fn channel(t: &Tensor, c: i64) -> Result<Tensor> {
    ops::select::call(t, 1, c)
}

impl Function for CrossMapLRN2d {
    fn forward(&self, ctx: &mut FunctionCtx, inputs: &VariableList) -> Result<VariableList> {
        let x = inputs[0].as_ref().ok_or_else(|| torch_error!(Runtime, "expected a tensor"))?;
        torch_check_value!(
            x.dim() == 4,
            "CrossMapLRN2d: Expected input to be 4D, got {}D instead.",
            x.dim()
        );
        let channels = x.try_size(1)?;
        let square = ops::pow::call(x, 2.into())?;
        let first = channel(&square, 0)?;
        let mut sum = ops::zeros_like::call(&first, None, None, None, None, None)?;
        let pad = (self.size as f64 * 0.5 + 0.5) as i64;
        for c in 0..pad.min(channels) {
            sum = sum.try_add(&channel(&square, c)?)?;
        }
        let mut scales = vec![sum.shallow_clone()];
        for c in 1..channels {
            if pad <= channels - c {
                sum = sum.try_add(&channel(&square, c - 1 + pad)?)?;
            }
            // The strict boundary here and the shifted backward window below
            // are both intentional in PyTorch's legacy implementation.
            if c > pad {
                sum = sum.try_sub(&channel(&square, c - pad)?)?;
            }
            scales.push(sum.shallow_clone());
        }
        torch_check!(self.size != 0, "division by zero");
        let scale = ops::stack::call(&scales, 1)?;
        ops::mul__scalar::call(&scale, (self.alpha / self.size as f64).into())?;
        ops::add__scalar::call(&scale, self.k.into(), 1.into())?;
        let output = ops::pow::call(&scale, (-self.beta).into())?.try_mul(x)?;
        ctx.save_for_backward(vec![
            Some(x.shallow_clone()),
            Some(output.shallow_clone()),
            Some(scale),
        ]);
        Ok(vec![Some(output)])
    }

    fn backward(&self, ctx: &FunctionCtx, grads: VariableList) -> Result<VariableList> {
        let [Some(x), Some(output), Some(scale)] = ctx.saved_tensors() else {
            return Err(torch_error!(Runtime, "missing CrossMapLRN2d saved tensors"));
        };
        let Some(g) = &grads[0] else { return Ok(vec![None]) };
        let channels = x.try_size(1)?;
        let pad = (self.size as f64 * 0.5 + 0.5) as i64;
        torch_check!(self.size > 0, "invalid normalization window");
        let rows = channels
            .checked_add(self.size - 1)
            .ok_or_else(|| torch_error!(Runtime, "channel count overflow"))?;
        let shape = [rows, x.try_size(2)?, x.try_size(3)?];
        // Reuse one image of scratch space, including the zero padding.
        let padded = ops::zeros::call(&shape, Some(x.dtype()), None, Some(x.device()), None)?;
        let center = ops::narrow::call(&padded, 0, pad, channels)?;
        let base = ops::pow::call(scale, (-self.beta).into())?.try_mul(g)?;
        let factor = -2. * self.alpha * self.beta / self.size as f64;
        for n in 0..x.try_size(0)? {
            let sample = |t: &Tensor| ops::select::call(t, 0, n);
            ops::mul_out::call(&sample(g)?, &sample(output)?, &center)?;
            ops::div_::call(&center, &sample(scale)?)?;
            let initial = ops::narrow::call(&padded, 0, 0, self.size - 1)?;
            let sum = ops::sum_dim_intlist::call(&initial, Some(&[0]), false, None)?;
            let input = sample(x)?;
            let grad = sample(&base)?;
            for c in 0..channels {
                let at = |t: &Tensor, index| ops::select::call(t, 0, index);
                ops::add_::call(&sum, &at(&padded, c + (self.size - 1))?, 1.into())?;
                ops::addcmul_::call(&at(&grad, c)?, &at(&input, c)?, &sum, factor.into())?;
                ops::add_::call(&sum, &at(&padded, c)?, (-1).into())?;
            }
        }
        Ok(vec![Some(base)])
    }
}
