// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/csrc/autograd/forward_grad.h
//   ported torch/csrc/autograd/forward_grad.cpp

//! A forward AD level is shared by threads. The level owns weak references to
//! tangent slots so that intermediate tensors can die before the level ends.

use crate::functions::utils::is_differentiable_type;
use crate::variable::{autograd_meta, materialize_autograd_meta};
use parking_lot::Mutex;
use std::sync::{
    Arc, Weak,
    atomic::{AtomicBool, Ordering},
};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{
    AutoFwGradMode, AutogradState, MemoryFormat, Result, torch_check, torch_check_value,
};

pub(crate) type Slot = Arc<Mutex<Option<Tensor>>>;
static ACTIVE: AtomicBool = AtomicBool::new(false);
type Slots = Vec<Weak<Mutex<Option<Tensor>>>>;
static LEVEL: Mutex<Option<Slots>> = Mutex::new(None);

/// Releases the tangents of all surviving tensors on drop.
#[must_use]
pub struct DualLevel(());

pub fn try_dual_level() -> Result<DualLevel> {
    let mut current = LEVEL.lock();
    torch_check!(current.is_none(), "Nested forward mode AD is not supported at the moment");
    *current = Some(Vec::new());
    ACTIVE.store(true, Ordering::Release);
    Ok(DualLevel(()))
}

#[track_caller]
pub fn dual_level() -> DualLevel {
    try_dual_level().unwrap_or_else(|e| panic!("{e}"))
}

impl Drop for DualLevel {
    fn drop(&mut self) {
        let mut level = LEVEL.lock();
        ACTIVE.store(false, Ordering::Release);
        let old: Vec<_> = level
            .take()
            .into_iter()
            .flatten()
            .filter_map(|weak| weak.upgrade())
            .filter_map(|slot| slot.lock().take())
            .collect();
        drop(level);
        drop(old);
    }
}

pub(crate) fn enabled() -> bool {
    ACTIVE.load(Ordering::Acquire) && AutogradState::get_tls_state().fw_grad_mode
}

pub(crate) fn tangent(t: &Tensor) -> Option<Tensor> {
    autograd_meta(t)?.forward.get()?.lock().as_ref().map(Tensor::shallow_clone)
}

fn forward_view(t: &Tensor) -> Option<&crate::ViewInfo> {
    let meta = autograd_meta(t)?;
    if meta.forward_boundary.load(Ordering::Acquire) {
        return None;
    }
    meta.view()
}

fn has_tangent(t: &Tensor) -> bool {
    tangent(t).is_some() || forward_view(t).is_some_and(|view| tangent(&view.base).is_some())
}

/// A view may predate the first in-place write of a dual to its base.
pub(crate) fn get(t: &Tensor) -> Result<Option<Tensor>> {
    if let Some(v) = tangent(t) {
        return Ok(Some(v));
    }
    let Some(view) = forward_view(t) else { return Ok(None) };
    let Some(base) = tangent(&view.base) else { return Ok(None) };
    let _guard = disable();
    let value = match &view.view_fn {
        Some(f) => f(&base)?,
        None => ops::as_strided::call(&base, &t.sizes(), &t.strides(), Some(t.storage_offset()))?,
    };
    Ok(Some(value))
}

pub(crate) fn any<'a>(args: impl IntoIterator<Item = Option<&'a Tensor>>) -> bool {
    enabled() && any_defined(args)
}

pub(crate) fn any_defined<'a>(args: impl IntoIterator<Item = Option<&'a Tensor>>) -> bool {
    args.into_iter().flatten().any(has_tangent)
}

pub(crate) fn tangent_or_zero(t: &Tensor) -> Result<Tensor> {
    match get(t)? {
        Some(v) => Ok(v),
        None => zero_like(t),
    }
}

/// PyTorch uses ZeroTensor for an absent tangent. In particular its product
/// with an infinite derivative is still zero.
pub(crate) fn zero_like(t: &Tensor) -> Result<Tensor> {
    let v = ops::zeros_like::call(t, None, None, None, None, Some(MemoryFormat::Contiguous))?;
    materialize_autograd_meta(&v).zero_tangent.store(true, Ordering::Release);
    Ok(v)
}
pub(crate) fn is_zero(t: &Tensor) -> bool {
    ACTIVE.load(Ordering::Acquire)
        && !AutogradState::get_tls_state().fw_grad_mode
        && autograd_meta(t).is_some_and(|m| m.zero_tangent.load(Ordering::Acquire))
        && matches!(t.as_impl().current_version(), Ok(0))
}

pub(crate) fn set(t: &Tensor, v: Tensor, inplace: bool) -> Result<()> {
    torch_check!(
        is_differentiable_type(t.dtype()) && is_differentiable_type(v.dtype()),
        "Forward gradients and their primals must be floating point or complex"
    );
    torch_check!(
        tangent(&v).is_none(),
        "Setting a forward grad that itself has a forward gradient at the same level is not supported."
    );
    if inplace
        && tangent(t).is_none()
        && let Some(view) = forward_view(t)
        && tangent(&view.base).is_none()
    {
        let base = &view.base;
        let n = (base.try_storage()?.nbytes() / base.itemsize()) as i64;
        let flat = ops::zeros::call(&[n], Some(base.dtype()), None, Some(base.device()), None)?;
        let zeros = ops::as_strided::call(
            &flat,
            &base.sizes(),
            &base.strides(),
            Some(base.storage_offset()),
        )?;
        set(base, zeros, false)?;
    }
    if inplace && let Some(old) = get(t)? {
        if !old.is_same(&v) {
            old.try_copy_(&v)?;
        }
        return Ok(());
    }
    torch_check!(
        t.sizes() == v.sizes(),
        "Trying to set a forward gradient that has a different size than that of the original Tensor"
    );
    let v = with_layout_of(t, v)?;
    let slot = materialize_autograd_meta(t).forward.get_or_init(Slot::default);
    let mut current = LEVEL.lock();
    if let Some(slots) = current.as_mut() {
        let mut value = slot.lock();
        torch_check!(value.is_none(), "Tensor already has a forward gradient at this level");
        slots.push(Arc::downgrade(slot));
        *value = Some(v);
    }
    Ok(())
}

/// The tangent with the strides, the offset and the size of the storage of the primal, so that a view of the
/// one fits the other. A tangent that has them keeps its own type, and a copy gets that of the primal
/// (`_new_zeros_with_same_feature_meta`).
fn with_layout_of(t: &Tensor, v: Tensor) -> Result<Tensor> {
    let elements = |x: &Tensor| -> Result<usize> { Ok(x.try_storage()?.nbytes() / x.itemsize()) };
    let n = elements(t)?;
    let sizes = t.sizes();
    let same_strides = (0..sizes.len()).all(|i| sizes[i] == 1 || t.strides()[i] == v.strides()[i]);
    if n == elements(&v)?
        && (t.numel() == 0 || same_strides && t.storage_offset() == v.storage_offset())
    {
        return Ok(v);
    }
    let flat = ops::zeros::call(&[n as i64], Some(t.dtype()), None, Some(t.device()), None)?;
    ops::as_strided::call(&flat, &sizes, &t.strides(), Some(t.storage_offset()))?.try_copy_(&v)
}

/// Returns a view of the primal that carries the supplied tangent.
pub fn try_make_dual(primal: &Tensor, v: &Tensor) -> Result<Tensor> {
    torch_check!(
        ACTIVE.load(Ordering::Acquire),
        "Trying to create a dual Tensor for forward AD but no level exists, make sure to enter_dual_level() first."
    );
    for (name, t) in [("primal", primal), ("tangent", v)] {
        torch_check_value!(
            is_differentiable_type(t.dtype()),
            "Expected {name} to be floating point or complex, but got: {}",
            t.dtype()
        );
    }
    torch_check!(
        !has_tangent(primal),
        "Making a dual Tensor based on a Tensor that already has a forward gradient at the same level is not supported."
    );
    let _guard = AutoFwGradMode::new(false);
    let dual = primal.try_alias()?;
    if dual.as_impl().is_inference() {
        return Ok(dual);
    }
    torch_check!(
        primal.sizes() == v.sizes(),
        "Trying to set a forward gradient that has a different size than that of the original Tensor"
    );
    materialize_autograd_meta(&dual).forward_boundary.store(true, Ordering::Release);
    set(&dual, v.shallow_clone(), false)?;
    Ok(dual)
}

#[track_caller]
pub fn make_dual(primal: &Tensor, v: &Tensor) -> Tensor {
    try_make_dual(primal, v).unwrap_or_else(|e| panic!("{e}"))
}

pub fn try_unpack_dual(t: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
    if !ACTIVE.load(Ordering::Acquire) {
        return Ok((t.shallow_clone(), None));
    }
    let _guard = AutoFwGradMode::new(false);
    let primal = t.try_alias()?;
    if !primal.as_impl().is_inference() {
        materialize_autograd_meta(&primal).forward_boundary.store(true, Ordering::Release);
    }
    Ok((primal, get(t)?))
}

#[track_caller]
pub fn unpack_dual(t: &Tensor) -> (Tensor, Option<Tensor>) {
    try_unpack_dual(t).unwrap_or_else(|e| panic!("{e}"))
}

pub(crate) fn disable() -> AutoFwGradMode {
    AutoFwGradMode::new(false)
}
pub(crate) fn unsupported(name: &str) -> Result<()> {
    Err(torch2rust_c10::torch_error!(
        NotImplemented,
        "Trying to use forward AD with {name} that does not support it because it has not been implemented yet."
    ))
}
pub(crate) fn set_list(outputs: &[Tensor], values: Vec<Tensor>) -> Result<()> {
    torch_check!(outputs.len() == values.len(), "Forward gradient count does not match outputs");
    for (output, value) in outputs.iter().zip(values) {
        set(output, value, false)?;
    }
    Ok(())
}

/// Saved values retain their tangent only until the level exits.
pub(crate) fn save(t: &Tensor) -> Result<Option<Slot>> {
    if !enabled() {
        return Ok(None);
    }
    let Some(v) = get(t)? else { return Ok(None) };
    let slot = Arc::new(Mutex::new(Some(v)));
    if let Some(level) = LEVEL.lock().as_mut() {
        level.push(Arc::downgrade(&slot));
    }
    Ok(Some(slot))
}

pub(crate) fn clear(t: &Tensor) {
    if let Some(slot) = autograd_meta(t).and_then(|m| m.forward.get()) {
        let old = slot.lock().take();
        drop(old);
    }
}
