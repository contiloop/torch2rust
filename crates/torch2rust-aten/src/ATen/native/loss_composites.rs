// SPDX-License-Identifier: BSD-3-Clause
//! Composite losses from Loss.cpp and Distance.cpp.
use crate::{Reduction, Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check};

fn reduce_loss(loss: Tensor, reduction: i64) -> Result<Tensor> {
    super::loss::apply_loss_reduction(&loss, Reduction::try_from(reduction)?)
}

fn clamp_copy(t: &Tensor, eps: f64) -> Result<Tensor> {
    let copy = ops::clone::call(t, None)?;
    let _guard = torch2rust_c10::AutoGradMode::no_grad();
    ops::clamp_min_::call(&copy, eps.into())
}

fn cosine_unit(t: &Tensor, size: &[i64], dtype: ScalarType, dim: i64, eps: f64) -> Result<Tensor> {
    let x = if t.dtype().is_floating_type() { t.shallow_clone() } else { t.try_to(dtype)? };
    let x = ops::expand::call(&x, size, false)?;
    let norm = ops::linalg_vector_norm::call(&x, 2.into(), Some(&[dim]), true, None)?;
    x.try_div(&clamp_copy(&norm, eps)?)
}

fn sum_axis(t: &Tensor, dim: i64) -> Result<Tensor> {
    ops::sum_dim_intlist::call(t, Some(&[dim]), false, None)
}

pub fn cosine_similarity(x1: &Tensor, x2: &Tensor, dim: i64, eps: f64) -> Result<Tensor> {
    let dtype = crate::native::type_properties::result_type([x1, x2])?;
    torch_check!(
        dtype.is_floating_type(),
        "expected common dtype to be floating point, yet common dtype is {dtype}"
    );
    torch_check!(eps >= 0., "eps must be non-negative, got: {}", eps);
    let size = crate::expand_utils::infer_size(&x1.sizes(), &x2.sizes())?;
    let a = cosine_unit(x1, &size, dtype, dim, eps)?;
    let b = cosine_unit(x2, &size, dtype, dim, eps)?;
    sum_axis(&a.try_mul(&b)?, dim)
}

pub fn cosine_embedding_loss(
    input1: &Tensor,
    input2: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: i64,
) -> Result<Tensor> {
    let dim = target.dim();
    torch_check!(dim <= 1, "0D or 1D target tensor expected, multi-target not supported");
    torch_check!(
        input1.dim() == dim + 1 && input2.dim() == dim + 1,
        "{dim}D target tensor expects {}D input tensors, but found inputs with sizes {:?} and {:?}.",
        dim + 1,
        input1.sizes(),
        input2.sizes()
    );
    let mag = |x: &Tensor| sum_axis(&x.try_mul(x)?, dim)?.try_add_scalar(1e-12_f32 as f64);
    let denom = ops::sqrt::call(&mag(input1)?.try_mul(&mag(input2)?)?)?;
    let cos = sum_axis(&input1.try_mul(input2)?, dim)?.try_div(&denom)?;
    let pos = cos.try_neg()?.try_add_scalar(1)?;
    let neg = ops::clamp_min::call(&cos.try_sub_scalar(margin)?, 0.into())?;
    let pos = ops::where_scalarother::call(&target.try_eq_scalar(1)?, &pos, 0.into())?;
    let neg = ops::where_scalarother::call(&target.try_eq_scalar(-1)?, &neg, 0.into())?;
    reduce_loss(pos.try_add(&neg)?, reduction)
}

pub fn hinge_embedding_loss(
    input: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: i64,
) -> Result<Tensor> {
    let gap = ops::clamp_min::call(&input.try_neg()?.try_add_scalar(margin)?, 0.into())?;
    let a = ops::where_scalarother::call(&ops::ne_scalar::call(target, 1.into())?, &gap, 0.into())?;
    let b =
        ops::where_scalarother::call(&ops::ne_scalar::call(target, (-1).into())?, input, 0.into())?;
    reduce_loss(a.try_add(&b)?, reduction)
}

pub fn kl_div(input: &Tensor, target: &Tensor, reduction: i64, log_target: bool) -> Result<Tensor> {
    torch_check!(
        !input.dtype().is_complex_type() && !target.dtype().is_complex_type(),
        "kl_div: Complex inputs not supported."
    );
    torch_check!(
        input.dtype().is_floating_type() && target.dtype().is_floating_type(),
        "kl_div: Integral inputs not supported."
    );
    let loss = if log_target {
        target.try_exp()?.try_mul(&target.try_sub(input)?)?
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) && target.is_cpu() {
        // Loss.cpp evaluates xlogy(t,t) - t*x. In the Linux x86 wheel the
        // product is constructed first. Reverse traversal then accumulates
        // both xlogy contributions before -grad*x, observable in float16.
        let product = target.try_mul(input)?;
        ops::xlogy::call(target, target)?.try_sub(&product)?
    } else {
        ops::xlogy::call(target, target)?.try_sub(&target.try_mul(input)?)?
    };
    reduce_loss(loss, reduction)
}

pub fn poisson_nll_loss(
    input: &Tensor,
    target: &Tensor,
    log_input: bool,
    full: bool,
    eps: f64,
    reduction: i64,
) -> Result<Tensor> {
    let mut loss = if log_input {
        input.try_exp()?.try_sub(&target.try_mul(input)?)?
    } else {
        input.try_sub(&target.try_mul(&input.try_add_scalar(eps)?.try_log()?)?)?
    };
    if full {
        let log = target.try_mul_scalar(std::f64::consts::TAU)?.try_log()?.try_mul_scalar(0.5)?;
        let stirling = target.try_mul(&target.try_log()?)?.try_sub(target)?.try_add(&log)?;
        loss = loss.try_add(&ops::where_scalarself::call(
            &ops::le_scalar::call(target, 1.into())?,
            0.into(),
            &stirling,
        )?)?;
    }
    reduce_loss(loss, reduction)
}

#[allow(clippy::too_many_arguments)]
pub fn triplet_margin_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    margin: f64,
    p: f64,
    eps: f64,
    swap: bool,
    reduction: i64,
) -> Result<Tensor> {
    torch_check!(
        anchor.dim() == positive.dim() && anchor.dim() == negative.dim(),
        "The anchor, positive, and negative tensors are expected to have the same number of dimensions"
    );
    let distance = |x, y| ops::pairwise_distance::call(x, y, p, eps, false);
    let pos = distance(anchor, positive)?;
    let neg = distance(anchor, negative)?;
    let swap = swap.then(|| distance(positive, negative)).transpose()?;
    let neg = if let Some(other) = swap { ops::minimum::call(&neg, &other)? } else { neg };
    let gap = pos.try_add_scalar(margin)?.try_sub(&neg)?;
    reduce_loss(ops::clamp_min::call(&gap, 0.into())?, reduction)
}

pub fn margin_ranking_loss(
    input1: &Tensor,
    input2: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: i64,
) -> Result<Tensor> {
    let gap = target.try_neg()?.try_mul(&input1.try_sub(input2)?)?.try_add_scalar(margin)?;
    reduce_loss(ops::clamp_min::call(&gap, 0.into())?, reduction)
}
