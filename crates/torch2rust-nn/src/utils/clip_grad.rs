// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/utils/clip_grad.py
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
    /// Use grouped operations. By default these run on CPU and CUDA.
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
    let total_norm = total(&grads, opts)?;
    scale(&grads, max_norm, &total_norm, opts.foreach)?;
    Ok(total_norm)
}

/// The previous spelling of [`clip_grad_norm_`].
pub use clip_grad_norm_ as clip_grad_norm;
pub use clip_grad_norm__opts as clip_grad_norm_opts;
pub use try_clip_grad_norm_ as try_clip_grad_norm;
pub use try_clip_grad_norm__opts as try_clip_grad_norm_opts;

/// Optional arguments of [`get_total_norm`].
pub type GetTotalNormOpts = ClipGradNormOpts;

/// Selects grouped operations for clipping by value or by a precomputed norm.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClipGradValueOpts {
    pub foreach: Option<bool>,
}

pub type ClipGradsWithNormOpts = ClipGradValueOpts;

/// Keep tensor handles and their order within each device and dtype group.
fn groups(tensors: &[Tensor]) -> Vec<Vec<Tensor>> {
    let mut groups: Vec<Vec<Tensor>> = Vec::new();
    for tensor in tensors {
        let same = |g: &&mut Vec<Tensor>| {
            g[0].device() == tensor.device() && g[0].dtype() == tensor.dtype()
        };
        if let Some(group) = groups.iter_mut().find(same) {
            group.push(tensor.shallow_clone());
        } else {
            groups.push(vec![tensor.shallow_clone()]);
        }
    }
    groups
}

fn use_foreach(device: Device, foreach: Option<bool>) -> Result<bool> {
    let supported = device.is_cpu() || device.is_cuda();
    torch_check!(
        supported || foreach != Some(true),
        "foreach=True was passed, but can't use the foreach API on {} tensors",
        device.device_type()
    );
    Ok(foreach.unwrap_or(supported))
}

/// Computes the norm of tensors themselves, without reading their gradients.
#[track_caller]
pub fn get_total_norm(tensors: impl IntoIterator<Item = impl Borrow<Tensor>>) -> Tensor {
    get_total_norm_opts(tensors, GetTotalNormOpts::default())
}

pub fn try_get_total_norm(
    tensors: impl IntoIterator<Item = impl Borrow<Tensor>>,
) -> Result<Tensor> {
    try_get_total_norm_opts(tensors, GetTotalNormOpts::default())
}

#[track_caller]
pub fn get_total_norm_opts(
    tensors: impl IntoIterator<Item = impl Borrow<Tensor>>,
    opts: GetTotalNormOpts,
) -> Tensor {
    try_get_total_norm_opts(tensors, opts).unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_get_total_norm_opts(
    tensors: impl IntoIterator<Item = impl Borrow<Tensor>>,
    opts: GetTotalNormOpts,
) -> Result<Tensor> {
    let _guard = no_grad();
    let tensors: Vec<_> = tensors.into_iter().map(|t| t.borrow().shallow_clone()).collect();
    total(&tensors, opts)
}

fn total(tensors: &[Tensor], opts: GetTotalNormOpts) -> Result<Tensor> {
    let Some(first) = tensors.first() else {
        return ops::zeros::call(&[], None, None, None, None);
    };
    let ClipGradNormOpts { norm_type, error_if_nonfinite, foreach } = opts;
    let vector_norm =
        |x: &Tensor| ops::linalg_vector_norm::call(x, norm_type.into(), None, false, None);
    let mut norms = Vec::with_capacity(tensors.len());
    for group in groups(tensors) {
        let local = if use_foreach(group[0].device(), foreach)? {
            ops::_foreach_norm::call(&group, norm_type.into(), None)?
        } else {
            group.iter().map(vector_norm).collect::<Result<Vec<_>>>()?
        };
        for norm in local {
            norms.push(to_device(&norm, first.device())?);
        }
    }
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
fn scale(
    grads: &[Tensor],
    max_norm: f64,
    total_norm: &Tensor,
    foreach: Option<bool>,
) -> Result<()> {
    if grads.is_empty() {
        return Ok(());
    }
    let one = 1.into();
    let sum = ops::add_scalar::call(total_norm, 1e-6.into(), one)?;
    let factor = ops::mul_scalar::call(&ops::reciprocal::call(&sum)?, max_norm.into())?;
    let factor = ops::clamp::call(&factor, None, Some(1.0.into()))?;
    for group in groups(grads) {
        let device = group[0].device();
        let grouped = use_foreach(device, foreach)?;
        let factor = to_device(&factor, device)?;
        if grouped {
            ops::_foreach_mul_::call(&group, &factor)?;
        } else {
            for grad in &group {
                ops::mul_::call(grad, &factor)?;
            }
        }
    }
    Ok(())
}

fn to_device(tensor: &Tensor, device: Device) -> Result<Tensor> {
    if tensor.device() == device { Ok(tensor.shallow_clone()) } else { tensor.try_to(device) }
}

/// Scales gradients in place using a previously computed total norm.
#[track_caller]
pub fn clip_grads_with_norm_(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    max_norm: f64,
    total_norm: &Tensor,
) {
    clip_grads_with_norm__opts(parameters, max_norm, total_norm, ClipGradsWithNormOpts::default())
}

pub fn try_clip_grads_with_norm_(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    max_norm: f64,
    total_norm: &Tensor,
) -> Result<()> {
    try_clip_grads_with_norm__opts(
        parameters,
        max_norm,
        total_norm,
        ClipGradsWithNormOpts::default(),
    )
}

#[track_caller]
pub fn clip_grads_with_norm__opts(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    max_norm: f64,
    total_norm: &Tensor,
    opts: ClipGradsWithNormOpts,
) {
    try_clip_grads_with_norm__opts(parameters, max_norm, total_norm, opts)
        .unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_clip_grads_with_norm__opts(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    max_norm: f64,
    total_norm: &Tensor,
    opts: ClipGradsWithNormOpts,
) -> Result<()> {
    let _guard = no_grad();
    let grads: Vec<_> = parameters.into_iter().filter_map(|p| p.borrow().grad()).collect();
    scale(&grads, max_norm, total_norm, opts.foreach)
}

/// Limits each gradient component to the interval from `-clip_value` to `clip_value`.
#[track_caller]
pub fn clip_grad_value_(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    clip_value: f64,
) {
    clip_grad_value__opts(parameters, clip_value, ClipGradValueOpts::default())
}

pub fn try_clip_grad_value_(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    clip_value: f64,
) -> Result<()> {
    try_clip_grad_value__opts(parameters, clip_value, ClipGradValueOpts::default())
}

#[track_caller]
pub fn clip_grad_value__opts(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    clip_value: f64,
    opts: ClipGradValueOpts,
) {
    try_clip_grad_value__opts(parameters, clip_value, opts)
        .unwrap_or_else(|error| panic!("{error}"))
}

pub fn try_clip_grad_value__opts(
    parameters: impl IntoIterator<Item = impl Borrow<Tensor>>,
    clip_value: f64,
    opts: ClipGradValueOpts,
) -> Result<()> {
    let _guard = no_grad();
    let grads: Vec<_> = parameters.into_iter().filter_map(|p| p.borrow().grad()).collect();
    torch_check!(
        !grads.is_empty(),
        "Expected !nested_tensorlist[0].empty() to be true, but got false.  (Could this error message be improved?  If so, please report an enhancement request to PyTorch.)"
    );
    for group in groups(&grads) {
        if use_foreach(group[0].device(), opts.foreach)? {
            ops::_foreach_clamp_min_::call(&group, (-clip_value).into())?;
            ops::_foreach_clamp_max_::call(&group, clip_value.into())?;
        } else {
            for grad in &group {
                ops::clamp_::call(grad, Some((-clip_value).into()), Some(clip_value.into()))?;
            }
        }
    }
    Ok(())
}
