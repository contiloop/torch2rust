// SPDX-License-Identifier: BSD-3-Clause
//! State and operations shared by the dense adaptive optimizers.

use crate::optimizer::{ParamState, cast};
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_c10::{
    DeviceType, MemoryFormat, Result, ScalarType, get_default_dtype, torch_error,
};

/// Keep the original tensors in checkpoint order, including optional RMSprop buffers.
pub struct AdaptiveState(pub(crate) Dict);

fn step_dtype(fused: bool) -> ScalarType {
    if !fused && get_default_dtype() == ScalarType::Double {
        ScalarType::Double
    } else {
        ScalarType::Float
    }
}

impl AdaptiveState {
    pub(crate) fn new(param: &Tensor, device_step: bool, fused: bool) -> Result<Self> {
        let device = if device_step { param.device() } else { DeviceType::CPU.into() };
        let step = ops::zeros::call(&[], Some(step_dtype(fused)), None, Some(device), None)?;
        Ok(Self(Dict::from([("step", step)])))
    }

    pub(crate) fn zeros(&mut self, name: &str, param: &Tensor) -> Result<()> {
        self.0.insert(
            name,
            ops::zeros_like::call(param, None, None, None, None, Some(MemoryFormat::Preserve))?,
        );
        Ok(())
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.0.try_at(name)?.try_to_tensor()
    }

    pub(crate) fn check_mode(
        &self,
        name: &str,
        foreach: Option<bool>,
        differentiable: bool,
        capturable: bool,
        param: &Tensor,
        scalars: &[&str],
    ) -> Result<()> {
        check_mode(name, foreach, differentiable, capturable, param)?;
        if capturable {
            for &key in scalars {
                check_mode(name, foreach, differentiable, true, self.tensor(key)?)?;
            }
        }
        Ok(())
    }

    pub(crate) fn advance(&self) -> Result<Tensor> {
        ops::add__scalar::call(self.tensor("step")?, 1.into(), 1.into())
    }

    pub(crate) fn restore(
        values: &Dict,
        param: &Tensor,
        device_step: bool,
        fused: bool,
    ) -> Result<Self> {
        let mut state = Self::from_dict(values, param)?;
        if device_step {
            let dtype = if matches!(values.try_at("step")?, IValue::Tensor(_)) {
                ScalarType::Float
            } else {
                step_dtype(fused)
            };
            let step = state.tensor("step")?.try_to((param.device(), dtype))?;
            state.0.insert("step", step);
        }
        Ok(state)
    }
}

impl ParamState for AdaptiveState {
    fn to_dict(&self) -> Dict {
        self.0.clone()
    }

    fn from_dict(values: &Dict, param: &Tensor) -> Result<Self> {
        let mut state = Self::from_own_dict(values)?;
        for (key, value) in values.iter() {
            let key = key.try_to_str()?;
            if key != "step" {
                state.0.insert(key, cast(value, param)?);
            }
        }
        Ok(state)
    }

    fn from_own_dict(values: &Dict) -> Result<Self> {
        let mut state = values.clone();
        let step = values.try_at("step")?;
        if !matches!(step, IValue::Tensor(_)) {
            let value = step.try_to_double()?;
            let count = if step_dtype(false) == ScalarType::Double {
                Tensor::try_from_slice(&[value], [])?
            } else {
                Tensor::try_from_slice(&[value as f32], [])?
            };
            state.insert("step", count);
        }
        Ok(Self(state))
    }
}

pub(crate) fn check_mode(
    name: &str,
    foreach: Option<bool>,
    differentiable: bool,
    capturable: bool,
    param: &Tensor,
) -> Result<()> {
    if foreach == Some(true) && differentiable {
        return Err(torch_error!(Assertion, "_foreach ops don't support autograd"));
    }
    if capturable && !param.is_cuda() {
        let devices = if matches!(name, "RMSprop" | "Rprop")
            || (matches!(name, "Adam" | "Adamax" | "ASGD" | "NAdam" | "RAdam")
                && foreach != Some(true))
        {
            "['cuda', 'xpu', 'hpu', 'privateuseone', 'xla']"
        } else {
            "['cuda', 'xpu', 'hpu', 'privateuseone']"
        };
        let inputs = if name == "NAdam" && foreach == Some(true) {
            "params, mu_products, and state_steps"
        } else if name == "NAdam" {
            "params, mu_products and state_steps"
        } else if name == "ASGD" {
            "params, mus, etas, and state_steps"
        } else {
            "params and state_steps"
        };
        return Err(torch_error!(
            Assertion,
            "If capturable=True, {inputs} must be on supported devices: {devices}."
        ));
    }
    Ok(())
}

pub(crate) fn real(x: &Tensor) -> Result<Tensor> {
    if x.is_complex() { ops::view_as_real::call(x) } else { Ok(x.shallow_clone()) }
}

pub(crate) fn gradient(
    param: &Tensor,
    grad: &Tensor,
    maximize: bool,
    decay: f64,
) -> Result<Tensor> {
    let mut g = if maximize { ops::neg::call(grad)? } else { grad.shallow_clone() };
    if decay != 0.0 {
        g = ops::add::call(&g, param, decay.into())?;
    }
    real(&g)
}

// The CPU foreach loop calls mul_.Scalar, which rounds the multiplier to half or
// bfloat16 before multiplying. Python Tensor.mul_ passes a wrapped second operand
// to mul_.Tensor, keeping the multiplier in opmath precision.
pub(crate) fn scale_buffer(buffer: &Tensor, factor: f64, foreach: Option<bool>) -> Result<()> {
    if foreach == Some(true) {
        ops::mul__scalar::call(buffer, factor.into())?;
    } else {
        ops::mul_::call(buffer, &wrapped_scalar_tensor(factor.into())?)?;
    }
    Ok(())
}

pub(crate) fn average(
    square: &Tensor,
    grad: &Tensor,
    factor: f64,
    foreach: Option<bool>,
) -> Result<()> {
    scale_buffer(square, factor, foreach)?;
    ops::addcmul_::call(square, grad, grad, (1.0 - factor).into())?;
    Ok(())
}

pub(crate) fn one_minus(value: &Tensor) -> Result<Tensor> {
    ops::add_scalar::call(&ops::neg::call(value)?, 1.into(), 1.into())
}
