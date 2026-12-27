// SPDX-License-Identifier: BSD-3-Clause

//! Normalization entry points shared by all backends.
#![allow(clippy::too_many_arguments)] // The functions match the ATen schemas.
use crate::{Tensor, ops};
use torch2rust_c10::{
    Result, ScalarType, torch_check, torch_check_not_implemented, torch_check_value, torch_error,
};

pub fn instance_norm(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    use_input_stats: bool,
    momentum: f64,
    eps: f64,
    cudnn_enabled: bool,
) -> Result<Tensor> {
    let sizes = input.sizes();
    torch_check!(
        use_input_stats || (running_mean.is_some() && running_var.is_some()),
        "Expected running_mean and running_var to be defined when use_input_stats is false"
    );
    let (batch, channels) = (input.try_size(0)?, input.try_size(1)?);
    // Fold the sample index into the channel index so each pair has its own statistics.
    torch_check!(sizes.len() >= 2, "expected at least two dimensions");
    let mut shape = sizes.to_vec();
    shape[0] = 1;
    shape[1] = batch
        .checked_mul(channels)
        .ok_or_else(|| torch_error!(Runtime, "channel count overflow"))?;
    let x = ops::view::call(&input.try_contiguous()?, &shape)?;
    let repeat = |t: &Tensor| ops::repeat::call(t, &[batch]);
    let dtype = weight.map_or_else(|| input.dtype(), Tensor::dtype);
    let mixed = running_mean.is_some_and(|m| m.dtype() != dtype);
    let stats = |t: &Tensor| {
        if mixed { repeat(&ops::to_dtype::call(t, dtype, false, false, None)?) } else { repeat(t) }
    };
    let weight = weight.map(repeat).transpose()?;
    let bias = bias.map(repeat).transpose()?;
    let mean = running_mean.map(stats).transpose()?;
    let var = running_var.map(stats).transpose()?;
    let out = ops::batch_norm::call(
        &x,
        weight.as_ref(),
        bias.as_ref(),
        mean.as_ref(),
        var.as_ref(),
        use_input_stats,
        momentum,
        eps,
        cudnn_enabled,
    )?;
    if use_input_stats {
        for (target, values) in [(running_mean, mean), (running_var, var)] {
            if let (Some(target), Some(values)) = (target, values) {
                let samples = ops::view::call(&values, &[batch, channels])?;
                let average = ops::mean_dim::call(&samples, Some(&[0]), false, None)?;
                ops::copy_::call(target, &average, false)?;
            }
        }
    }
    ops::view::call(&out, &sizes)
}

pub fn rms_norm(
    input: &Tensor,
    normalized_shape: &[i64],
    weight: Option<&Tensor>,
    eps: Option<f64>,
) -> Result<Tensor> {
    torch_check!(
        !normalized_shape.is_empty(),
        "Expected normalized_shape to be at least 1-dimensional, i.e., containing at least one element, but got normalized_shape = {normalized_shape:?}"
    );
    if let Some(weight) = weight {
        torch_check!(
            *weight.sizes() == *normalized_shape,
            "Expected weight to be of same shape as normalized_shape, but got weight of shape {:?} and normalized_shape = {normalized_shape:?}",
            weight.sizes()
        );
    }
    let shape = input.sizes();
    let count = normalized_shape.len();
    torch_check_value!(
        shape.len() >= count,
        "Input tensor must have at least {count} dimensions, but got {}",
        shape.len()
    );
    if !shape.ends_with(normalized_shape) {
        let expected = normalized_shape.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
        return Err(torch_error!(
            Runtime,
            "Given normalized_shape={normalized_shape:?}, expected input with shape [*{expected}], but got input of size{shape:?}"
        ));
    }

    // Both device paths use the same differentiable decomposition.
    Ok(_fused_rms_norm(input, normalized_shape, weight, eps)?.0)
}

pub fn _fused_rms_norm(
    input: &Tensor,
    normalized_shape: &[i64],
    weight: Option<&Tensor>,
    eps: Option<f64>,
) -> Result<(Tensor, Tensor)> {
    let count = normalized_shape.len();
    let dtype = input.dtype();

    torch_check_not_implemented!(
        input.is_floating_point() || input.is_complex(),
        "\"rms_norm\" not implemented for '{dtype:?}'"
    );
    if let Some(weight) = weight
        && weight.dtype() != dtype
        && !input.is_complex()
    {
        torch2rust_c10::torch_warn_once!(
            "Mismatch dtype between input and weight: input dtype = {dtype:?}, weight dtype = {:?}, Cannot dispatch to fused implementation.",
            weight.dtype()
        );
    }
    let compute = match dtype {
        ScalarType::Half | ScalarType::BFloat16 => ScalarType::Float,
        _ => dtype,
    };
    let eps = eps.unwrap_or(match compute {
        ScalarType::Double | ScalarType::ComplexDouble => f64::EPSILON,
        _ => f64::from(f32::EPSILON),
    });
    let x = input.try_to(compute)?;
    let dims: Vec<_> = (input.dim() - count as i64..input.dim()).rev().collect();
    let square = ops::pow::call(&x, 2.into())?;
    let mean = ops::mean_dim::call(&square, Some(&dims), true, None)?;
    let scale = ops::rsqrt::call(&mean.try_add_scalar(eps)?)?;
    let mut result = ops::mul::call(&x, &scale)?;
    if let Some(weight) = weight {
        result = ops::mul::call(&result, weight)?;
    }

    Ok((ops::contiguous::call(&result.try_to(dtype)?, input.suggest_memory_format())?, scale))
}

// The native batch normalization kernel handles layout, parameter checks and statistics.
type Triple = (Tensor, Tensor, Tensor);
type Four = (Tensor, Tensor, Tensor, Tensor);
type Grads = (Option<Tensor>, Option<Tensor>, Option<Tensor>);

pub fn legit(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    m: &Tensor,
    v: &Tensor,
    train: bool,
    p: f64,
    eps: f64,
) -> Result<Triple> {
    ops::native_batch_norm::call(x, w, b, Some(m), Some(v), train, p, eps)
}
pub fn legit_out(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    m: &Tensor,
    v: &Tensor,
    train: bool,
    p: f64,
    eps: f64,
    out: &Tensor,
    mean: &Tensor,
    inv: &Tensor,
) -> Result<Triple> {
    ops::native_batch_norm_out::call(x, w, b, Some(m), Some(v), train, p, eps, out, mean, inv)
}
pub fn no_stats(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    train: bool,
    p: f64,
    eps: f64,
) -> Result<Triple> {
    ops::native_batch_norm::call(x, w, b, None, None, train, p, eps)
}
pub fn no_stats_out(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    train: bool,
    p: f64,
    eps: f64,
    out: &Tensor,
    mean: &Tensor,
    inv: &Tensor,
) -> Result<Triple> {
    ops::native_batch_norm_out::call(x, w, b, None, None, train, p, eps, out, mean, inv)
}
pub fn no_training(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    m: &Tensor,
    v: &Tensor,
    p: f64,
    eps: f64,
) -> Result<Triple> {
    legit(x, w, b, m, v, false, p, eps)
}

fn reserve(x: &Tensor) -> Result<Tensor> {
    ops::empty::call(&[0], Some(ScalarType::Byte), None, Some(x.device()), None, None)
}
pub fn no_update(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    p: f64,
    eps: f64,
) -> Result<Four> {
    let (y, mean, inv) = ops::native_batch_norm::call(x, w, b, m, v, false, p, eps)?;
    Ok((y, mean, inv, reserve(x)?))
}
pub fn with_update(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    m: &Tensor,
    v: &Tensor,
    p: f64,
    eps: f64,
) -> Result<Four> {
    let (y, mean, inv) = legit(x, w, b, m, v, true, p, eps)?;
    Ok((y, mean, inv, reserve(x)?))
}
pub fn with_update_out(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    m: &Tensor,
    v: &Tensor,
    p: f64,
    eps: f64,
    out: &Tensor,
    mean: &Tensor,
    inv: &Tensor,
    space: &Tensor,
) -> Result<Four> {
    let (y, mean, inv) = legit_out(x, w, b, m, v, true, p, eps, out, mean, inv)?;
    Ok((y, mean, inv, space.shallow_clone()))
}
pub fn backward(
    g: &Tensor,
    x: &Tensor,
    w: &Tensor,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    sm: Option<&Tensor>,
    sv: Option<&Tensor>,
    train: bool,
    eps: f64,
    mask: [bool; 3],
    _space: &Tensor,
) -> Result<Grads> {
    ops::native_batch_norm_backward::call(g, x, Some(w), m, v, sm, sv, train, eps, mask)
}

fn axes(x: &Tensor) -> Vec<i64> {
    (0..x.dim()).filter(|&d| d != 1).collect()
}

pub fn index_backward(
    index: i64,
    x: &Tensor,
    g: &Tensor,
    w: Option<&Tensor>,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    sm: Option<&Tensor>,
    sv: Option<&Tensor>,
    train: bool,
    eps: f64,
    mask: [bool; 3],
    _space: &Tensor,
) -> Result<Grads> {
    if x.numel() == 0 {
        let dims = axes(x);
        let sum = |t: &Tensor| ops::sum_dim_intlist::call(t, Some(&dims), false, None);
        let dx =
            w.filter(|_| mask[0]).map(|a| g.try_mul(&ops::select::call(a, 0, 0)?)).transpose()?;
        let dw = mask[1].then(|| sum(&g.try_mul(x)?)).transpose()?;
        let db = mask[2].then(|| sum(g)).transpose()?;
        return Ok((dx, dw, db));
    }
    torch_check!(!train || (0..=2).contains(&index), "invalid batch norm implementation index");
    // The vendor entry points compute all three outputs, even for a partial mask.
    let mask = if train && index != 0 { [true; 3] } else { mask };
    ops::native_batch_norm_backward::call(g, x, w, m, v, sm, sv, train, eps, mask)
}

fn precision(x: &Tensor) -> ScalarType {
    if x.dtype().is_reduced_floating_type() { ScalarType::Float } else { x.dtype() }
}
fn moments(x: &Tensor) -> Result<(Tensor, Tensor)> {
    torch_check!(
        x.dim() >= 2 && x.numel() > 0,
        "input tensor must have at least one element, but got input_sizes = {:?}",
        x.sizes()
    );
    torch_check_not_implemented!(
        x.is_floating_point(),
        "batch_norm_stats requires floating point input"
    );
    ops::var_mean_dim::call(&x.try_to(precision(x))?, Some(&axes(x)), false, false)
}

fn update(target: Option<&Tensor>, value: &Tensor, momentum: f64) -> Result<()> {
    if let Some(t) = target {
        torch_check!(
            t.sizes() == value.sizes(),
            "running statistics must match the number of channels"
        );
        let next = t.try_mul_scalar(1. - momentum)?.try_add(&value.try_mul_scalar(momentum)?)?;
        ops::copy_::call(t, &next, false)?;
    }
    Ok(())
}

pub fn update_stats(
    x: &Tensor,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    momentum: f64,
) -> Result<(Tensor, Tensor)> {
    let (variance, mean) = moments(x)?;
    let channels = x.try_size(1)?;
    torch_check!(channels > 0, "expected non-empty channels");
    let n = (x.numel() / channels) as f64;
    let dtype = if !x.is_cpu() || m.or(v).is_some_and(|t| t.dtype() != x.dtype()) {
        precision(x)
    } else {
        x.dtype()
    };
    if !x.is_cpu() {
        torch_check!(m.is_some() == v.is_some(), "expected both running statistics");
    }
    for t in [m, v].into_iter().flatten() {
        torch_check!(t.dtype() == dtype && t.sizes() == mean.sizes(), "invalid running statistics");
    }
    update(m, &mean, momentum)?;
    update(v, &variance.try_mul_scalar(n / (n - 1.))?, momentum)?;
    Ok((mean.try_to(dtype)?, variance.try_to(dtype)?))
}

pub fn rms_backward(
    g: &Tensor,
    x: &Tensor,
    shape: &[i64],
    inv: &Tensor,
    w: Option<&Tensor>,
    mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    torch_check!(x.sizes().ends_with(shape), "invalid normalized shape");
    let dims: Vec<_> = (x.dim() - shape.len() as i64..x.dim()).collect();
    let y = x.try_to(precision(x))?.try_mul(inv)?;
    let grad = g.try_to(precision(x))?;
    let dx = if mask[0] {
        let dy = match w {
            Some(w) => grad.try_mul(w)?,
            None => grad.shallow_clone(),
        };
        let dot = ops::mean_dim::call(&dy.try_mul(&y)?, Some(&dims), true, None)?;
        Some(dy.try_sub(&y.try_mul(&dot)?)?.try_mul(inv)?.try_to(x.dtype())?)
    } else {
        None
    };
    let dw = w
        .filter(|_| mask[1])
        .map(|w| crate::expand_utils::sum_to(&grad.try_mul(&y)?, shape)?.try_to(w.dtype()))
        .transpose()?;
    Ok((dx, dw))
}

fn channel(x: &Tensor, t: &Tensor) -> Result<Tensor> {
    let mut shape = vec![1; x.dim() as usize];
    let c = x.try_size(1)?;
    torch_check!(shape.len() >= 2 && t.numel() == c, "expected one value per channel");
    shape[1] = c;
    ops::reshape::call(t, &shape)
}

pub fn stats(x: &Tensor, eps: f64) -> Result<(Tensor, Tensor)> {
    let (variance, mean) = moments(x)?;
    let inv = ops::rsqrt::call(&variance.try_add_scalar(eps)?)?;
    let inv = if eps == 0. {
        ops::where_self::call(&variance.try_eq_scalar(0)?, &variance, &inv)?
    } else {
        inv
    };
    Ok((mean, inv))
}

pub fn elemt(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    mean: &Tensor,
    inv: &Tensor,
    _eps: f64,
) -> Result<Tensor> {
    let mut y = x.try_to(precision(x))?.try_sub(&channel(x, mean)?)?.try_mul(&channel(x, inv)?)?;
    if let Some(w) = w {
        y = y.try_mul(&channel(x, w)?)?;
    }
    if let Some(b) = b {
        y = y.try_add(&channel(x, b)?)?;
    }
    ops::contiguous::call(&y.try_to(x.dtype())?, x.suggest_memory_format())
}
pub fn elemt_out(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    mean: &Tensor,
    inv: &Tensor,
    eps: f64,
    out: &Tensor,
) -> Result<Tensor> {
    let y = elemt(x, w, b, mean, inv, eps)?;
    crate::native::resize::resize_output(out, &y.sizes())?;
    ops::copy_::call(out, &y, false)
}

pub fn gather(
    x: &Tensor,
    mean: &Tensor,
    inv: &Tensor,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    p: f64,
    eps: f64,
    count: i64,
) -> Result<(Tensor, Tensor)> {
    let counts = ops::full::call(
        &[mean.try_size(0)?],
        count.into(),
        Some(mean.dtype()),
        None,
        Some(x.device()),
        None,
    )?;
    gather_counts(x, mean, inv, m, v, p, eps, &counts)
}
/// Combine local central moments with the between-worker squared offsets.
pub fn gather_counts(
    x: &Tensor,
    mean: &Tensor,
    inv: &Tensor,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    p: f64,
    eps: f64,
    counts: &Tensor,
) -> Result<(Tensor, Tensor)> {
    torch_check!(
        mean.dim() == 2 && mean.sizes() == inv.sizes() && mean.try_size(0)? == counts.numel(),
        "invalid batch statistics"
    );
    let dtype = precision(x);
    let counts = ops::reshape::call(&counts.try_to(dtype)?, &[-1, 1])?;
    let n = ops::sum::call(&counts, None)?;
    let weighted = |a: &Tensor| -> Result<Tensor> {
        let term = ops::where_self::call(
            &counts.try_eq_scalar(0)?,
            &ops::zeros_like::call(a, None, None, None, None, None)?,
            &a.try_mul(&counts)?,
        )?;
        ops::sum_dim_intlist::call(&term, Some(&[0]), false, None)
    };
    let avg = weighted(mean)?.try_div(&n)?;
    let delta = mean.try_sub(&avg)?;
    let std = ops::reciprocal::call(inv)?;
    let ss = weighted(&std.try_mul(&std)?.try_sub_scalar(eps)?.try_add(&delta.try_mul(&delta)?)?)?;
    update(m, &avg, p)?;
    update(v, &ss.try_div(&n.try_sub_scalar(1)?)?, p)?;
    Ok((avg, ops::rsqrt::call(&ss.try_div(&n)?.try_add_scalar(eps)?)?))
}

type Reduced = (Option<Tensor>, Option<Tensor>, Option<Tensor>, Option<Tensor>);
pub fn backward_reduce(
    g: &Tensor,
    x: &Tensor,
    mean: &Tensor,
    inv: &Tensor,
    w: Option<&Tensor>,
    input_g: bool,
    weight_g: bool,
    bias_g: bool,
) -> Result<Reduced> {
    let dy = g.try_to(precision(x))?;
    let sum = |t: &Tensor| ops::sum_dim_intlist::call(t, Some(&axes(x)), false, None);
    let a = sum(&dy)?;
    let b = sum(&dy.try_mul(&x.try_sub(&channel(x, mean)?)?)?)?;
    let dtype = w.map_or(mean.dtype(), Tensor::dtype);
    let dw = weight_g.then(|| b.try_mul(inv)?.try_to(dtype)).transpose()?;
    let db = bias_g.then(|| a.try_to(dtype)).transpose()?;
    Ok((input_g.then_some(a), input_g.then_some(b), dw, db))
}
pub fn backward_elemt(
    g: &Tensor,
    x: &Tensor,
    mean: &Tensor,
    inv: &Tensor,
    w: Option<&Tensor>,
    sum: &Tensor,
    dot: &Tensor,
    count: &Tensor,
) -> Result<Tensor> {
    let n = ops::sum::call(&count.try_to(precision(x))?, None)?;
    let centered = x.try_sub(&channel(x, mean)?)?;
    let along = dot.try_mul(inv)?.try_mul(inv)?.try_div(&n)?;
    let dx = g
        .try_sub(&channel(x, &sum.try_div(&n)?)?)?
        .try_sub(&centered.try_mul(&channel(x, &along)?)?)?;
    let scale = match w {
        Some(w) => w.try_mul(inv)?,
        None => inv.shallow_clone(),
    };
    dx.try_mul(&channel(x, &scale)?)?.try_to(x.dtype())
}

/// The Rust backward path consumes saved statistics and needs no opaque workspace.
pub fn cudnn(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    train: bool,
    p: f64,
    eps: f64,
) -> Result<Four> {
    let (y, sm, sv) = ops::native_batch_norm::call(x, Some(w), b, m, v, train, p, eps)?;
    Ok((y, sm, sv, reserve(x)?))
}
pub fn cudnn_out(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    train: bool,
    p: f64,
    eps: f64,
    out: &Tensor,
    mean: &Tensor,
    inv: &Tensor,
    space: &Tensor,
) -> Result<Four> {
    let (y, sm, sv) =
        ops::native_batch_norm_out::call(x, Some(w), b, m, v, train, p, eps, out, mean, inv)?;
    ops::resize_::call(space, &[0], None)?;
    Ok((y, sm, sv, space.shallow_clone()))
}
pub fn cudnn_backward(
    x: &Tensor,
    g: &Tensor,
    w: &Tensor,
    m: Option<&Tensor>,
    v: Option<&Tensor>,
    sm: Option<&Tensor>,
    sv: Option<&Tensor>,
    eps: f64,
    space: &Tensor,
) -> Result<Triple> {
    match backward(g, x, w, m, v, sm, sv, true, eps, [true; 3], space)? {
        (Some(dx), Some(dw), Some(db)) => Ok((dx, dw, db)),
        _ => Err(torch_error!(Runtime, "batch normalization returned incomplete gradients")),
    }
}
