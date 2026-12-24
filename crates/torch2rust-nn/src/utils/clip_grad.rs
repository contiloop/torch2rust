// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/utils/clip_grad.py (missing: clip_grad_norm, clip_grad_value_, get_total_norm and clip_grads_with_norm_ as public functions)
//   merged  torch/csrc/api/include/torch/nn/utils/clip_grad.h

//! Limiting the length of the gradient.

use std::borrow::Borrow;
use torch2rust_aten::{Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Device, Result, torch_check};

/// Optional arguments of [`clip_grad_norm_`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipGradNormOpts {
    /// The order of the norm. Infinity takes the largest element.
    pub norm_type: f64,
    /// Returns an error if the norm is infinite or NaN. Otherwise the gradients are scaled by it all the
    /// same.
    pub error_if_nonfinite: bool,
    /// Has no effect, because there is only one implementation.
    pub foreach: Option<bool>,
}

impl Default for ClipGradNormOpts {
    fn default() -> ClipGradNormOpts {
        ClipGradNormOpts { norm_type: 2.0, error_if_nonfinite: false, foreach: None }
    }
}

/// Scales the gradients of the parameters down if the norm of all of them together, as if they were one
/// vector, is more than `max_norm`. Returns the norm from before.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, Linear, Module, utils::clip_grad_norm_};
///
/// let model = Linear::new(4, 2);
/// model.forward(&randn([8, 4])).sum().backward();
/// let norm = clip_grad_norm_(model.parameters(), 1.0);
/// ```
#[track_caller]
pub fn clip_grad_norm_(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    max_norm: f64,
) -> Tensor {
    clip_grad_norm__opts(parameters, max_norm, ClipGradNormOpts::default())
}

/// Like [`clip_grad_norm_`], but returns the error.
pub fn try_clip_grad_norm_(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    max_norm: f64,
) -> Result<Tensor> {
    try_clip_grad_norm__opts(parameters, max_norm, ClipGradNormOpts::default())
}

/// [`clip_grad_norm_`] with optional arguments.
#[track_caller]
pub fn clip_grad_norm__opts(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    max_norm: f64,
    opts: ClipGradNormOpts,
) -> Tensor {
    try_clip_grad_norm__opts(parameters, max_norm, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`clip_grad_norm__opts`], but returns the error.
pub fn try_clip_grad_norm__opts(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    max_norm: f64,
    opts: ClipGradNormOpts,
) -> Result<Tensor> {
    let _guard = no_grad();
    let grads: Vec<Tensor> =
        parameters.into_iter().filter_map(|parameter| parameter.borrow().grad()).collect();
    let total_norm = get_total_norm(&grads, opts.norm_type, opts.error_if_nonfinite)?;
    clip_grads_with_norm_(&grads, max_norm, &total_norm)?;
    Ok(total_norm)
}

fn get_total_norm(grads: &[Tensor], norm_type: f64, error_if_nonfinite: bool) -> Result<Tensor> {
    let Some(first) = grads.first() else {
        return Ok(Tensor::from_slice(&[0f32], []));
    };
    let vector_norm =
        |x: &Tensor| ops::linalg_vector_norm::call(x, norm_type.into(), None, false, None);
    let norms: Vec<Tensor> = grads
        .iter()
        .map(|grad| to_device(&vector_norm(grad)?, first.device()))
        .collect::<Result<_>>()?;
    let total_norm = vector_norm(&ops::stack::call(&norms, 0)?)?;
    if error_if_nonfinite {
        let norm: f64 = ops::item::call(&total_norm)?.to()?;
        torch_check!(
            norm.is_finite(),
            "The total norm of order {norm_type:?} for gradients from `parameters` is non-finite, so \
             it cannot be clipped. To disable this error and scale the gradients by the non-finite \
             norm anyway, set `error_if_nonfinite=False`"
        );
    }
    Ok(total_norm)
}

/// Multiplies in any case, because a look at the norm would have to wait for a GPU.
fn clip_grads_with_norm_(grads: &[Tensor], max_norm: f64, total_norm: &Tensor) -> Result<()> {
    if grads.is_empty() {
        return Ok(());
    }
    let one = 1.into();
    let sum = ops::add_scalar::call(total_norm, 1e-6.into(), one)?;
    let factor = ops::mul_scalar::call(&ops::reciprocal::call(&sum)?, max_norm.into())?;
    let factor = ops::clamp::call(&factor, None, Some(1.0.into()))?;
    for grad in grads {
        ops::mul_::call(grad, &to_device(&factor, grad.device())?)?;
    }
    Ok(())
}

fn to_device(tensor: &Tensor, device: Device) -> Result<Tensor> {
    if tensor.device() == device { Ok(tensor.shallow_clone()) } else { tensor.try_to(device) }
}
