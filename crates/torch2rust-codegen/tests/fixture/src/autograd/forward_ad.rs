// SPDX-License-Identifier: BSD-3-Clause

//! The fixture keeps its tangents for the tensor's lifetime.

use super::variable::autograd_meta;
use crate::aten::{ops, tensor::Tensor};
use torch2rust_c10::{AutoFwGradMode, AutogradState, Result, torch_error};

pub fn any<'a>(args: impl IntoIterator<Item = Option<&'a Tensor>>) -> bool {
    AutogradState::get_tls_state().fw_grad_mode && any_defined(args)
}
pub fn any_defined<'a>(args: impl IntoIterator<Item = Option<&'a Tensor>>) -> bool {
    args.into_iter().flatten().any(|t| autograd_meta(t).tangent.lock().is_some())
}
pub fn disable() -> AutoFwGradMode {
    AutoFwGradMode::new(false)
}
pub fn unsupported(name: &str) -> Result<()> {
    Err(torch_error!(NotImplemented, "forward gradient of {name}"))
}
pub fn tangent_or_zero(t: &Tensor) -> Result<Tensor> {
    let value = autograd_meta(t).tangent.lock().clone();
    match value {
        Some(v) => Ok(v),
        None => ops::zeros_like::call(t, None, None, None, None, None),
    }
}
pub fn set(t: &Tensor, v: Tensor, _inplace: bool) -> Result<()> {
    *autograd_meta(t).tangent.lock() = Some(v);
    Ok(())
}
pub fn set_list(outputs: &[Tensor], values: Vec<Tensor>) -> Result<()> {
    for (output, value) in outputs.iter().zip(values) {
        set(output, value, false)?;
    }
    Ok(())
}
