// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/_decomp/decompositions_for_jvp.py (missing: JIT registration, batch_norm_backward, trace, log_sigmoid_forward)

//! Forward-mode decompositions used by PyTorch's autograd fallback.
//! Dispatch the component operators with dual tensors, as the JIT decompositions do.

use crate::{forward_ad, generated::variable_type};
use torch2rust_aten::expand_utils::infer_size;
use torch2rust_aten::native::type_properties::result_type;
use torch2rust_aten::{KernelFunction, Tensor, ops};
use torch2rust_c10::{DispatchKey, Result, Scalar, ScalarType, torch_error};

pub(crate) fn register() {
    // A missing tangent annihilates products even at a pole, unlike IEEE zero.
    ops::mul::OP.register(
        DispatchKey::Autograd,
        KernelFunction::Keyed(|keys, a, b| {
            if forward_ad::is_zero(a) || forward_ad::is_zero(b) {
                let shape = ops::add::call(a, b, Scalar::Long(1))?;
                // An absent tangent times a primal is zero even at infinity.
                // Preserve the zero derivative with respect to that primal.
                if shape.requires_grad() {
                    return ops::zero_::call(&shape);
                }
                return forward_ad::zero_like(&shape);
            }
            variable_type::mul(keys, a, b)
        }),
    );
    ops::div::OP.register(
        DispatchKey::Autograd,
        KernelFunction::Keyed(|keys, a, b| {
            if forward_ad::is_zero(a) {
                return forward_ad::zero_like(&variable_type::div(keys, a, b)?);
            }
            variable_type::div(keys, a, b)
        }),
    );
    // PyTorch finds the type of these on the meta device, where the number is an ordinary tensor of
    // its own type. A tangent without dimensions gets the type of the number that way.
    ops::mul_scalar::OP.register(
        DispatchKey::Autograd,
        KernelFunction::Keyed(|keys, a, b| {
            if forward_ad::is_zero(a) {
                return zero_with_number(a, b);
            }
            variable_type::mul_scalar(keys, a, b)
        }),
    );
    ops::div_scalar::OP.register(
        DispatchKey::Autograd,
        KernelFunction::Keyed(|keys, a, b| {
            if forward_ad::is_zero(a) {
                return zero_with_number(a, b);
            }
            variable_type::div_scalar(keys, a, b)
        }),
    );
    ops::add::OP.register(
        DispatchKey::Autograd,
        KernelFunction::Keyed(|keys, a, b, alpha| {
            if forward_ad::is_zero(a) || forward_ad::is_zero(b) {
                return add_absent(a, b, alpha);
            }
            variable_type::add(keys, a, b, alpha)
        }),
    );
    ops::sub::OP.register(
        DispatchKey::Autograd,
        KernelFunction::Keyed(|keys, a, b, alpha| {
            if a.dtype() == ScalarType::Bool && forward_ad::is_zero(a) {
                return variable_type::sub(keys, &a.try_to(b.dtype())?, b, alpha);
            }
            if forward_ad::is_zero(a) || forward_ad::is_zero(b) {
                return add_absent(a, b, alpha.negate()?);
            }
            variable_type::sub(keys, a, b, alpha)
        }),
    );
    macro_rules! decompose {
        ($name:ident($($arg:ident),*) if [$($input:expr),*] => $expr:expr) => {
            ops::$name::OP.register(DispatchKey::Autograd, KernelFunction::Keyed(|keys,$($arg),*|{
                if forward_ad::any([$($input),*]){$expr}else{variable_type::$name(keys,$($arg),*)}
            }));
        };
    }
    decompose!(_softmax_backward_data(g,y,dim,dtype) if [Some(g),Some(y)]=>softmax(g,y,dim,dtype,false));
    decompose!(_log_softmax_backward_data(g,y,dim,dtype) if [Some(g),Some(y)]=>softmax(g,y,dim,dtype,true));
    decompose!(nll_loss_backward(g,x,target,w,reduction,ignore,total) if [Some(g),Some(x),w,Some(total)]=>nll(g,x,target,w,reduction,ignore,total));
    decompose!(nll_loss2d_backward(g,x,target,w,reduction,ignore,total) if [Some(g),Some(x),w,Some(total)]=>nll(g,x,target,w,reduction,ignore,total));
    decompose!(native_layer_norm_backward(g,x,shape,mean,rstd,w,b,mask) if [Some(g),Some(x),Some(mean),Some(rstd),w,b]=>layer(g,x,shape,rstd,w,b,mask));
    decompose!(native_batch_norm_backward(g,x,w,rm,rv,m,r,training,eps,mask) if [Some(g),Some(x),w,rm,rv,m,r]=>batch(g,x,w,rm,rv,r,training,eps,mask));
}

/// `a + alpha * b`, where at least one is an absent tangent: the other one in the common type, with its own
/// strides (`maybe_add_maybe_sub`).
fn add_absent(a: &Tensor, b: &Tensor, alpha: Scalar) -> Result<Tensor> {
    let like = |x: &Tensor| -> Result<Tensor> {
        let x = x.try_expand(&infer_size(&a.sizes(), &b.sizes())?)?;
        ops::to_dtype::call(&x, result_type([a, b])?, false, true, None)
    };
    match (forward_ad::is_zero(a), forward_ad::is_zero(b)) {
        (true, true) => forward_ad::zero_like(&like(a)?),
        (true, false) if !alpha.equal(1i64) => like(b)?.try_mul_scalar(alpha),
        (true, false) => like(b),
        _ => like(a),
    }
}

/// The absent tangent `a` times or divided by the number `b`.
fn zero_with_number(a: &Tensor, b: Scalar) -> Result<Tensor> {
    let number = ops::scalar_tensor::call(b, Some(b.scalar_type()), None, Some(a.device()), None)?;
    forward_ad::zero_like(&ops::mul::call(a, &number)?)
}

fn sum(x: &Tensor, dims: &[i64], keep: bool) -> Result<Tensor> {
    ops::sum_dim_intlist::call(x, Some(dims), keep, None)
}
fn softmax(g: &Tensor, y: &Tensor, dim: i64, dtype: ScalarType, log: bool) -> Result<Tensor> {
    let p = if log { y.try_exp()? } else { y.shallow_clone() };
    let t = if log { g.shallow_clone() } else { g.try_mul(y)? };
    t.try_sub(&p.try_mul(&sum(&t, &[dim], true)?)?)?.try_to(dtype)
}
fn zeros(x: &Tensor) -> Result<Tensor> {
    ops::zeros_like::call(x, None, None, None, None, None)
}
fn nll(
    g: &Tensor,
    x: &Tensor,
    target: &Tensor,
    w: Option<&Tensor>,
    reduction: i64,
    ignore: i64,
    total: &Tensor,
) -> Result<Tensor> {
    let channel = if x.dim() < 2 { 0 } else { 1 };
    let mut grad = if reduction == 1 { g.try_div(total)? } else { g.shallow_clone() };
    let target = if x.dim() == 1 && target.dim() > 0 {
        target.try_select(0, 0)?
    } else {
        target.shallow_clone()
    };
    let target = target.try_unsqueeze(channel)?;
    let valid = target.try_ne_scalar(ignore)?;
    let indices = ops::where_scalarother::call(&valid, &target, Scalar::Long(0))?;
    let mask = zeros(x)?.try_scatter_value(channel, &indices, -1.)?;
    if grad.dim() > 0 && grad.dim() < x.dim() {
        grad = grad.try_unsqueeze(channel)?;
    }
    if let Some(w) = w {
        let mut shape = vec![1; x.dim() as usize];
        shape[channel as usize] = w.try_size(0)?;
        grad = grad.try_mul(&w.try_reshape(&shape[..])?)?;
    }
    mask.try_mul(&ops::where_scalarother::call(&valid, &grad, Scalar::Long(0))?)
}

type Gradients = (Option<Tensor>, Option<Tensor>, Option<Tensor>);

fn recompute(x: &Tensor, rstd: &Tensor, dims: &[i64], keep: bool) -> Result<(Tensor, Tensor)> {
    let mean = ops::mean_dim::call(x, Some(dims), keep, None)?;
    let var = ops::var_dim::call(x, Some(dims), false, keep)?;
    let eps = rstd.try_reciprocal()?.try_pow(2)?.try_sub(&var)?.try_detach()?;
    Ok((mean, var.try_add(&eps)?.try_sqrt()?.try_reciprocal()?))
}

fn layer(
    g: &Tensor,
    x: &Tensor,
    shape: &[i64],
    r: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    mask: [bool; 3],
) -> Result<Gradients> {
    let axis = x.dim() - shape.len() as i64;
    let inner: Vec<_> = (axis..x.dim()).collect();
    let outer: Vec<_> = (0..axis).collect();
    let n = shape.iter().product::<i64>();
    if x.numel() == 0 {
        let empty = || ops::zeros::call(shape, Some(x.dtype()), None, Some(x.device()), None);
        return Ok((Some(zeros(x)?), Some(empty()?), Some(empty()?)));
    }
    let (mean, r) = recompute(x, r, &inner, true)?;
    let z = x.try_sub(&mean)?.try_mul(&r)?;
    let dz = match w {
        Some(w) => g.try_mul(w)?,
        None => g.shallow_clone(),
    };
    let dx = if mask[0] {
        let a = dz.try_mul_scalar(n)?.try_sub(&sum(&dz, &inner, true)?)?;
        let c = z.try_mul(&sum(&dz.try_mul(&z)?, &inner, true)?)?;
        r.try_div_scalar(n)?.try_mul(&a.try_sub(&c)?)?
    } else {
        zeros(x)?
    };
    let reduce = |t: Tensor| if outer.is_empty() { Ok(t) } else { sum(&t, &outer, false) };
    let empty = || ops::zeros::call(&[], None, None, None, None);
    let dw = match w {
        Some(_) if mask[1] => reduce(g.try_mul(&z)?)?,
        Some(w) => zeros(w)?,
        None => empty()?,
    };
    let db = match b {
        Some(_) if mask[2] => reduce(g.try_clone()?)?,
        Some(b) => zeros(b)?,
        None => empty()?,
    };
    Ok((Some(dx), Some(dw), Some(db)))
}

#[allow(clippy::too_many_arguments)]
fn batch(
    g: &Tensor,
    x: &Tensor,
    w: Option<&Tensor>,
    rm: Option<&Tensor>,
    rv: Option<&Tensor>,
    saved: Option<&Tensor>,
    training: bool,
    eps: f64,
    mask: [bool; 3],
) -> Result<Gradients> {
    let dims: Vec<_> = (0..x.dim()).filter(|i| *i != 1).collect();
    let missing = || torch_error!(Runtime, "missing batch normalization statistics");
    let (mean, r) = if training {
        recompute(x, saved.ok_or_else(missing)?, &dims, false)?
    } else {
        (
            rm.ok_or_else(missing)?.shallow_clone(),
            rv.ok_or_else(missing)?.try_add_scalar(eps)?.try_rsqrt()?,
        )
    };
    let mut shape = vec![1; x.dim() as usize];
    shape[1] = x.try_size(1)?;
    let view = |t: &Tensor| t.try_reshape(&shape[..]);
    let centered = x.try_sub(&view(&mean)?)?;
    let total = sum(g, &dims, false)?;
    let dot = sum(&g.try_mul(&centered)?, &dims, false)?;
    let scale = match w {
        Some(w) => view(&r.try_mul(w)?)?,
        None => view(&r)?,
    };
    let dx = if training {
        let norm = 1. / (x.numel() as f64 / shape[1] as f64);
        let proj = view(&dot.try_mul_scalar(norm)?.try_mul(&r.try_mul(&r)?)?)?;
        g.try_sub(&centered.try_mul(&proj)?)?
            .try_sub(&view(&total.try_mul_scalar(norm)?)?)?
            .try_mul(&scale)?
    } else {
        g.try_mul(&scale)?
    };
    let dw = if mask[1] {
        dot.try_mul(&r)?
    } else if let Some(w) = w {
        zeros(w)?
    } else {
        ops::zeros::call(&[], None, None, None, None)?
    };
    let db = if mask[2] { total } else { zeros(&total)? };
    Ok((Some(dx), Some(dw), Some(db)))
}
