// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------------------------------
// Losses

/// Keep the generated NLL formula, but round only after the weighted CPU reduction.
/// See the exact products in `reduced_loss_tangent` in autograd_ops.py.
pub(crate) fn nll_loss2d_jvp(
    tangent: Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    evaluate: impl FnOnce(Tensor, Option<&Tensor>) -> Result<Tensor>,
) -> Result<Tensor> {
    let dtype = tangent.dtype();
    if let Some(w) = weight
        && tangent.is_cpu()
        && w.dtype() == dtype
        && dtype.is_reduced_floating_type()
        && matches!(Reduction::try_from(reduction)?, Reduction::Mean | Reduction::Sum)
    {
        let w = w.try_to(ScalarType::Double)?;
        return evaluate(tangent.try_to(ScalarType::Double)?, Some(&w))?.try_to(dtype);
    }
    evaluate(tangent, weight)
}

pub fn mse_loss_double_backward(grad: &Tensor, input: &Tensor, reduction: i64) -> Result<Tensor> {
    torch_check!(
        !crate::forward_ad::is_zero(grad) || Reduction::try_from(reduction)? != Reduction::Mean,
        "ZeroTensors are immutable. Please use the materialized zero tensor obtained using .clone() if you want a mutable tensor."
    );
    let grad_input = grad.try_mul_scalar(2)?;
    if Reduction::try_from(reduction)? == Reduction::Mean {
        return grad_input.try_div_scalar(input.numel());
    }
    Ok(grad_input)
}

pub fn binary_cross_entropy_with_logits_backward(
    grad: &Tensor,
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: i64,
) -> Result<Tensor> {
    if !torch2rust_c10::AutogradState::get_tls_state().fw_grad_mode {
        torch_check!(
            !crate::forward_ad::any_defined([weight, pos_weight]),
            "Setting a forward grad that itself has a forward gradient at the same level is not supported."
        );
    }
    // -w * [pos * y * (1 - sigmoid(x)) - (1 - y) * sigmoid(x)] * grad
    let sigmoid = input.try_sigmoid()?;
    let mut grad_input = match pos_weight {
        Some(pos_weight) => {
            let t = pos_weight.try_mul(target)?;
            t.try_add_scalar(1)?.try_sub(target)?.try_mul(&sigmoid)?.try_sub(&t)?
        }
        None => sigmoid.try_sub(target)?,
    };
    grad_input = mul_reusing(&grad_input, grad)?;
    if let Some(weight) = weight {
        grad_input = mul_reusing(&grad_input, weight)?;
    }
    if Reduction::try_from(reduction)? == Reduction::Mean {
        // The mean is over the broadcast shape, which `input.numel()` of the original ignores.
        return ops::div__scalar::call(&grad_input, Scalar::Long(grad_input.numel()));
    }
    Ok(grad_input)
}

pub fn binary_cross_entropy_with_logits_target_backward(
    grad_output: &Tensor,
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: i64,
) -> Result<Tensor> {
    let negative = self_.try_neg()?;
    let mut grad_target = match pos_weight {
        Some(pos_weight) => {
            let positive = ops::log_sigmoid::call(self_)?.try_mul(pos_weight)?;
            ops::log_sigmoid::call(&negative)?.try_sub(&positive)?.try_mul(grad_output)?
        }
        None => negative.try_mul(grad_output)?,
    };
    if let Some(weight) = weight {
        grad_target = mul_reusing(&grad_target, weight)?;
    }
    // The mean is over the broadcast shape, which `target.numel()` of the original ignores.
    let sizes = infer_size(&grad_target.sizes(), &target.sizes())?;
    if grad_target.sizes() != sizes {
        grad_target = grad_target.try_expand(&sizes)?;
    }
    if Reduction::try_from(reduction)? == Reduction::Mean {
        return grad_target.try_div_scalar(grad_target.numel());
    }
    Ok(grad_target)
}

// ---------------------------------------------------------------------------------------------------
// Normalization

/// The sum over all dimensions but that of the channels, with or without the others of length 1.
fn sum_exclude_dim1(tensor: &Tensor, keepdim: bool) -> Result<Tensor> {
    // Each sum in FunctionsManual writes a tensor of the input type.
    let mut result = sum_dims(tensor, &[0], keepdim)?;
    let first = if keepdim { 2 } else { 1 };
    for dim in (first..result.dim()).rev() {
        result = sum_dims(&result, &[dim], keepdim)?;
    }
    Ok(result)
}

/// A tensor with one element for each channel, so that it broadcasts with one of `rank` dimensions.
fn along_dim1(tensor: &Tensor, rank: i64) -> Result<Tensor> {
    let mut size = DimVector::from_elem(1, rank as usize);
    size[1] = -1;
    ops::reshape::call(tensor, &size)
}

/// The gradients of `native_batch_norm_backward` for the gradients `gg_i`, `gg_g` and `gg_b` of its three
/// results: those of the input, the weight `gamma` and the gradient `g_o` of the output.
///
/// The original computes in place where it can. Here nothing is, because the terms may be recorded.
#[allow(clippy::too_many_arguments)]
pub fn batchnorm_double_backward(
    input: &Tensor,
    gamma: Option<&Tensor>,
    gg_i: Option<&Tensor>,
    gg_g: Option<&Tensor>,
    gg_b: Option<&Tensor>,
    g_o: &Tensor,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    eps: f64,
    save_mean: Option<&Tensor>,
    save_invstd: Option<&Tensor>,
    _output_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let rank = input.dim();
    let per_channel = |tensor: &Tensor| along_dim1(tensor, rank);
    let sum = |tensor: &Tensor| sum_exclude_dim1(tensor, true);
    let statistic = |tensor: Option<&Tensor>| {
        tensor.map(per_channel).unwrap_or_else(|| {
            Err(torch_error!(Runtime, "the derivative of a batch norm needs its statistics"))
        })
    };
    let add = |total: Option<Tensor>, term: Tensor| match total {
        Some(total) => total.try_add(&term).map(Some),
        None => Ok(Some(term)),
    };

    let m = (input.numel() / input.try_size(1)?.max(1)) as f64;
    let mu = statistic(if training { save_mean } else { running_mean })?;
    let input_sub_mu = input.try_sub(&mu)?;
    // The inverse of the standard deviation, and its powers.
    let invstd = if training {
        statistic(save_invstd)?
    } else {
        statistic(running_var)?.try_add_scalar(eps)?.try_pow(-0.5)?
    };
    let invvar = invstd.try_pow(2)?;
    let expand = |x: &Tensor| ops::expand::call(&per_channel(x)?, &input.sizes(), false);
    let gamma_expanded = match gamma {
        Some(gamma) => expand(gamma)?,
        None => scalar_like(1.0, input)?,
    };
    // Without `gamma`, nothing depends on it.
    let gg_g = gg_g.filter(|_| gamma.is_some()).map(expand).transpose()?;

    // The gradient of the input that the first backward pass computes from a gradient of the output.
    let first_back_grad_input = |g_o: &Tensor, scale: &Tensor| {
        let scale = scale.try_div_scalar(m)?;
        let centered = g_o.try_mul_scalar(m)?.try_sub(&sum(g_o)?)?;
        // FunctionsManual.cpp multiplies two expressions. The Linux wheel
        // evaluates the right operand first, the macOS wheel the left one.
        // Creation order determines which contribution reaches input_sub_mu
        // first in the next backward pass. Half additions are not associative.
        let slope = || input_sub_mu.try_mul(&invvar);
        let projection = || sum(&g_o.try_mul(&input_sub_mu)?);
        let (slope, projection) =
            if cfg!(target_os = "linux") && input.dtype().is_reduced_floating_type() {
                let p = projection()?;
                (slope()?, p)
            } else {
                (slope()?, projection()?)
            };
        let slope = slope.try_mul(&projection)?;
        scale.try_mul(&centered.try_sub(&slope)?)
    };

    // Keep the same shared intermediates as batchnorm_double_backward:
    // their gradients are accumulated before the backward of their producer.
    let cube = invstd.try_pow(3)?;
    let weighted = input_sub_mu.try_mul(&cube)?;
    let g_o_inmu_sum = sum(&g_o.try_mul(&input_sub_mu)?)?;
    let g_o_sum = sum(g_o)?;
    let mut g_i = None;
    if let Some(gg_i) = gg_i.filter(|_| training) {
        let gg_i_sum = sum(gg_i)?;
        let gg_i_inmu_sum = sum(&gg_i.try_mul(&input_sub_mu)?)?;
        // The C++ mul_.Scalar overload casts its scalar to the tensor dtype
        // (533 * 0.05 gives 26.640625 in half, versus 26.65625 for mul.Tensor).
        let all_sub = gg_i_sum
            .try_mul(&g_o_sum)?
            .try_div_scalar(m)?
            .try_sub(&sum(&g_o.try_mul(gg_i)?)?)?
            .try_add(&ops::mul__scalar::call(
                &invvar.try_mul(&g_o_inmu_sum)?.try_mul(&gg_i_inmu_sum)?,
                (3.0 / m).into(),
            )?)?;
        // What an element adds because the mean and the variance depend on it.
        let term = |weight: &Tensor, tensor: &Tensor, sum: &Tensor| {
            let factor = weight.try_mul(&cube)?.try_div_scalar(m)?;
            factor.try_mul(&sum.try_div_scalar(m)?.try_sub(tensor)?)
        };
        let g_i_0t = weighted.try_mul(&all_sub)?.try_div_scalar(m)?;
        let g_i_1t = term(&gg_i_inmu_sum, g_o, &g_o_sum)?;
        let g_i_2t = term(&g_o_inmu_sum, gg_i, &gg_i_sum)?;
        g_i = Some(gamma_expanded.try_mul(&g_i_0t.try_add(&g_i_1t)?.try_add(&g_i_2t)?)?);
    }
    if let Some(gg_g) = &gg_g {
        let term = if training {
            let t0 = g_o.try_mul(&invstd)?;
            let t1 = invstd.try_mul(&g_o_sum)?.try_div_scalar(-m)?;
            let t2 = weighted.try_mul(&sum(&g_o.try_mul(&input_sub_mu)?)?)?.try_div_scalar(-m)?;
            gg_g.try_mul(&t0.try_add(&t1)?.try_add(&t2)?)?
        } else {
            gg_g.try_mul(&invstd)?.try_mul(g_o)?
        };
        g_i = add(g_i, term)?;
    }

    let g_g = match gg_i.filter(|_| gamma.is_some()) {
        Some(gg_i) if training => {
            Some(sum_exclude_dim1(&gg_i.try_mul(&first_back_grad_input(g_o, &invstd)?)?, false)?)
        }
        Some(gg_i) => Some(sum_exclude_dim1(&gg_i.try_mul(g_o)?.try_mul(&invstd)?, false)?),
        None => None,
    };

    let mut gg_o = None;
    if let Some(gg_i) = gg_i {
        gg_o = Some(if training {
            first_back_grad_input(gg_i, &gamma_expanded.try_mul(&invstd)?)?
        } else {
            gg_i.try_mul(&invstd)?.try_mul(&gamma_expanded)?
        });
    }
    if let Some(gg_g) = &gg_g {
        gg_o = add(gg_o, gg_g.try_mul(&input_sub_mu)?.try_mul(&invstd)?)?;
    }
    if let Some(gg_b) = gg_b {
        gg_o = add(gg_o, ops::expand::call(&per_channel(gg_b)?, &input.sizes(), false)?)?;
    }
    Ok((g_i, g_g, gg_o))
}

/// Adds two gradients of which either can be missing.
fn add_grads(a: Option<Tensor>, b: Option<Tensor>) -> Result<Option<Tensor>> {
    match (a, b) {
        (Some(a), Some(b)) => a.try_add(&b).map(Some),
        (a, b) => Ok(a.or(b)),
    }
}

/// The gradients of the input, the weight and the gradient of the output, from those of the three
/// results of `native_layer_norm_backward`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_double_backward(
    input: &Tensor,
    gamma: Option<&Tensor>,
    gg_i: Option<&Tensor>,
    gg_g: Option<&Tensor>,
    gg_b: Option<&Tensor>,
    g_o: &Tensor,
    save_mean: &Tensor,
    save_invstd: &Tensor,
    normalized_shape: &[i64],
    _output_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let shape = input.sizes();
    let axis = shape.len() - normalized_shape.len();
    let m: i64 = shape[..axis].iter().product();
    let n: i64 = shape[axis..].iter().product();
    let length = n as f64;
    let rows = |x: &Tensor| ops::reshape::call(x, &[m, n]);
    let statistic = |x: &Tensor| ops::reshape::call(x, &[m, 1])?.try_to(input.dtype());
    let parameter = |x: Option<&Tensor>| x.map(|x| ops::reshape::call(x, &[1, n])).transpose();
    let sum = |x: &Tensor| sum_dims(x, &[1], true);

    let g_o = rows(g_o)?;
    let gg_i = gg_i.map(rows).transpose()?;
    let weight = parameter(gamma)?;
    // Without a weight, there is no gradient of one.
    let (gg_g, gg_b) = (parameter(gg_g.filter(|_| gamma.is_some()))?, parameter(gg_b)?);
    let weighted = |x: &Tensor| match &weight {
        Some(weight) => x.try_mul(weight),
        None => Ok(x.shallow_clone()),
    };
    let centered = rows(input)?.try_sub(&statistic(save_mean)?)?;
    let invstd = statistic(save_invstd)?;
    let normal = centered.try_mul(&invstd)?;

    // The original writes the same sums with `centered` and powers of the inverse deviation.
    let mut g_i = None;
    if let Some(gg_i) = &gg_i {
        let gxhat = weighted(&g_o)?;
        let gxhat_normal = sum(&gxhat.try_mul(&normal)?)?;
        let ggi_normal = sum(&gg_i.try_mul(&normal)?)?;
        let (gxhat_mean, ggi_mean) =
            (sum(&gxhat)?.try_div_scalar(length)?, sum(gg_i)?.try_div_scalar(length)?);
        let both = gxhat_mean
            .try_mul(&ggi_mean)?
            .try_mul_scalar(length)?
            .try_sub(&sum(&gg_i.try_mul(&gxhat)?)?)?
            .try_add(&gxhat_normal.try_mul(&ggi_normal)?.try_mul_scalar(3.0 / length)?)?;
        let first = normal.try_mul(&both)?;
        let second = ggi_normal.try_mul(&gxhat_mean.try_sub(&gxhat)?)?;
        let third = gxhat_normal.try_mul(&ggi_mean.try_sub(gg_i)?)?;
        let scale = invstd.try_mul(&invstd)?.try_div_scalar(length)?;
        g_i = Some(first.try_add(&second)?.try_add(&third)?.try_mul(&scale)?);
    }
    // The first derivative with respect to the input, for a weight of 1.
    let derivative = |g: &Tensor| {
        let along = sum(&g.try_mul(&normal)?)?.try_div_scalar(length)?;
        let rest = g.try_sub(&sum(g)?.try_div_scalar(length)?)?;
        rest.try_sub(&normal.try_mul(&along)?)?.try_mul(&invstd)
    };
    if let Some(gg_g) = &gg_g {
        g_i = add_grads(g_i, Some(derivative(&g_o.try_mul(gg_g)?)?))?;
    }

    let mut g_g = None;
    let mut gg_o = None;
    if let Some(gg_i) = &gg_i {
        let ggi_derivative = derivative(gg_i)?;
        if let Some(gamma) = gamma {
            let sum = sum_dims(&g_o.try_mul(&ggi_derivative)?, &[0], false)?;
            g_g = Some(ops::reshape::call(&sum, &gamma.sizes())?);
        }
        gg_o = Some(weighted(&ggi_derivative)?);
    }
    if let Some(gg_g) = &gg_g {
        gg_o = add_grads(gg_o, Some(gg_g.try_mul(&normal)?))?;
    }
    gg_o = add_grads(gg_o, gg_b)?;
    let gg_o = gg_o.map(|x| ops::reshape::call(&ops::expand::call(&x, &[m, n], false)?, &shape));
    let g_i = g_i.map(|x| ops::reshape::call(&x, &shape));
    Ok((g_i.transpose()?, g_g, gg_o.transpose()?))
}

/// The first derivative in a form that can be differentiated again.
#[allow(clippy::too_many_arguments)]
pub fn infinitely_differentiable_native_group_norm_backward(
    dy: Option<&Tensor>,
    dmean: Option<&Tensor>,
    drstd: Option<&Tensor>,
    x: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
    gamma: Option<&Tensor>,
    n: i64,
    c: i64,
    hxw: i64,
    group: i64,
    _eps: f64,
    grad_input_mask: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let channels = c / group;
    let length = (channels * hxw) as f64;
    let sizes = x.sizes();
    let rows = |x: &Tensor| ops::reshape::call(x, &[n, group, channels, hxw]);
    let statistic = |x: &Tensor| ops::reshape::call(x, &[n, group, 1, 1]);
    let input = rows(x)?;
    let mean = statistic(mean)?;
    let rstd = statistic(rstd)?;
    let [needs_input, needs_gamma, needs_beta] = grad_input_mask;
    // Both branches share this node. Its gradient accumulates before
    // differentiating the cube, as in FunctionsManual.
    let cube = rstd.try_mul(&rstd)?.try_mul(&rstd)?;
    let dvar = drstd.map(|d| cube.try_mul_scalar(-0.5)?.try_mul(&statistic(d)?)).transpose()?;
    let (mut dx, mut dgamma, mut dbeta) = (None, None, None);
    if let Some(dy) = dy {
        // FunctionsManual sums each channel before multiplying by gamma.
        // Reassociating these products changes where reduced gradients round.
        let dy = rows(dy)?;
        let ds = sum_dims(&dy.try_mul(&input)?, &[3], true)?;
        let db = sum_dims(&dy, &[3], true)?;
        if needs_input {
            let scale =
                gamma.map(|g| ops::reshape::call(g, &[1, group, channels, 1])).transpose()?;
            let scaled = |x: &Tensor| match &scale {
                Some(g) => x.try_mul(g),
                None => Ok(x.clone()),
            };
            let a = scaled(&rstd)?;
            let b = sum_dims(&scaled(&ds)?, &[2], true)?;
            let c = sum_dims(&scaled(&db)?, &[2], true)?;
            let b = c.try_mul(&mean)?.try_sub(&b)?.try_mul(&cube)?.try_mul_scalar(1.0 / length)?;
            let c = b
                .try_neg()?
                .try_mul(&mean)?
                .try_sub(&c.try_mul(&rstd)?.try_mul_scalar(1.0 / length)?)?;
            dx = Some(a.try_mul(&dy)?.try_add(&b.try_mul(&input)?)?.try_add(&c)?);
        }
        let shape = gamma.map_or(DimVector::from_elem(c, 1), |gamma| gamma.sizes());
        let batch_sum = |x: &Tensor| ops::reshape::call(&sum_dims(x, &[0], false)?, &shape);
        if needs_gamma {
            dgamma = Some(batch_sum(&ds.try_sub(&db.try_mul(&mean)?)?.try_mul(&rstd)?)?);
        }
        if needs_beta {
            dbeta = Some(batch_sum(&db)?);
        }
    }
    if needs_input && let (Some(dmean), Some(dvar)) = (dmean, dvar) {
        // The gradient of the inverse deviation, as one of the variance and then of the input.
        let centered = input.try_sub(&ops::mean_dim::call(&input, Some(&[2, 3]), true, None)?)?;
        let from_variance = dvar.try_mul_scalar(2.0 / length)?.try_mul(&centered)?;
        let from_mean = statistic(dmean)?.try_div_scalar(length)?;
        dx = add_grads(dx, Some(from_variance.try_add(&from_mean)?))?;
    }
    let dx = dx.map(|dx| ops::reshape::call(&dx, &sizes)).transpose()?;
    Ok((dx, dgamma, dbeta))
}

// ---------------------------------------------------------------------------------------------------
// Attention

/// `_scaled_dot_product_efficient_attention_backward` in a form that can be differentiated again. The
/// original has none, because it does not use that operator on `mps`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn infinitely_differentiable_attention_backward(
    grad: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    attn_bias: &Tensor,
    grad_input_mask: [bool; 4],
    is_causal: bool,
    scale: Option<f64>,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let transposed = |x: &Tensor| ops::transpose::call(x, -2, -1);
    let scale = scale.unwrap_or(1.0 / (query.try_size(-1)? as f64).sqrt());
    let mask = (attn_bias.numel() > 0).then_some(attn_bias);
    let scores = ops::_scaled_dot_product_attention_math::call(
        query,
        key,
        value,
        mask,
        0.0,
        is_causal,
        None,
        Some(scale),
        false,
    )?
    .1;
    // The gradient of the probabilities, and then of the products of the query and the key.
    let slope = grad.try_matmul(&transposed(value)?)?;
    let mean = sum_dims(&slope.try_mul(&scores)?, &[-1], true)?;
    let slope = slope.try_sub(&mean)?.try_mul(&scores)?;
    let [needs_query, needs_key, needs_value, needs_bias] = grad_input_mask;
    let scaled =
        if needs_query || needs_key { slope.try_mul_scalar(scale)? } else { slope.shallow_clone() };
    let query_grad = needs_query.then(|| scaled.try_matmul(key));
    let key_grad = needs_key.then(|| transposed(&scaled)?.try_matmul(query));
    let value_grad = needs_value.then(|| transposed(&scores)?.try_matmul(grad));
    let bias_grad = needs_bias.then(|| torch2rust_aten::sum_to(&slope, &attn_bias.sizes()));
    Ok((
        query_grad.transpose()?,
        key_grad.transpose()?,
        value_grad.transpose()?,
        bias_grad.transpose()?,
    ))
}

// ---------------------------------------------------------------------------------------------------
// Embedding

pub fn embedding_dense_double_backward(
    grad: &Tensor,
    indices: &Tensor,
    padding_idx: i64,
) -> Result<Tensor> {
    // The first derivative has taken the frequency into account already.
    let gg_weight = ops::index_select::call(grad, 0, &ops::reshape::call(indices, &[-1])?)?;
    if padding_idx >= 0 {
        let is_padding = ops::reshape::call(&indices.try_eq_scalar(padding_idx)?, &[-1, 1])?;
        ops::masked_fill__scalar::call(&gg_weight, &is_padding, Scalar::Long(0))?;
    }
    let mut size = indices.sizes();
    size.push(-1);
    ops::view::call(&gg_weight, &size)
}

pub fn apply_loss_reduction(t: &Tensor, reduction: i64) -> Result<Tensor> {
    match Reduction::try_from(reduction)? {
        Reduction::None => Ok(t.shallow_clone()),
        Reduction::Mean => t.try_mean(),
        Reduction::Sum => t.try_sum(),
    }
}

fn centered(t: &Tensor, dims: &[i64]) -> Result<Tensor> {
    t.try_sub(&ops::mean_dim::call(t, Some(dims), true, None)?)
}

fn invstd_jvp(x: &Tensor, t: &Tensor, mean: &Tensor, r: &Tensor, dims: &[i64]) -> Result<Tensor> {
    let product =
        centered(t, dims)?.try_mul(&x.try_sub(mean)?)?.try_mul(&r.try_pow(3)?.try_neg()?)?;
    ops::mean_dim::call(&product, Some(dims), true, None)
}

fn normalized_jvp(
    x: &Tensor,
    t: &Tensor,
    mean: &Tensor,
    r: &Tensor,
    dims: &[i64],
) -> Result<Tensor> {
    centered(t, dims)?
        .try_mul(r)?
        .try_add(&x.try_sub(mean)?.try_mul(&invstd_jvp(x, t, mean, r, dims)?)?)
}

fn affine_jvp(
    x: &Tensor,
    t: &Tensor,
    w: Option<&Tensor>,
    dw: Option<&Tensor>,
    db: Option<&Tensor>,
    shape: &[i64],
) -> Result<Tensor> {
    let t = if let Some((w, dw)) = w.zip(dw) {
        t.try_mul(&w.try_view(shape)?)?.try_add(&x.try_mul(&dw.try_view(shape)?)?)?
    } else {
        t.shallow_clone()
    };
    match db {
        Some(db) => t.try_add(&db.try_view(shape)?),
        None => Ok(t),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn layer_norm_jvp(
    x: &Tensor,
    t: &Tensor,
    w: Option<&Tensor>,
    dw: Option<&Tensor>,
    _b: Option<&Tensor>,
    db: Option<&Tensor>,
    mean: &Tensor,
    r: &Tensor,
    shape: &[i64],
) -> Result<Tensor> {
    let dims: Vec<_> = (x.dim() - shape.len() as i64..x.dim()).collect();
    let dt = normalized_jvp(x, t, mean, r, &dims)?;
    affine_jvp(&x.try_sub(mean)?.try_mul(r)?, &dt, w, dw, db, shape)
}

fn channel_shape(x: &Tensor) -> Result<DimVector> {
    let mut shape = DimVector::from_elem(1, x.dim() as usize);
    shape[1] = x.try_size(1)?;
    Ok(shape)
}

#[allow(clippy::too_many_arguments)]
pub fn batch_norm_jvp(
    x: &Tensor,
    t: &Tensor,
    w: Option<&Tensor>,
    dw: Option<&Tensor>,
    _b: Option<&Tensor>,
    db: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    saved_mean: &Tensor,
    saved_r: &Tensor,
    training: bool,
    eps: f64,
) -> Result<Tensor> {
    let shape = channel_shape(x)?;
    let (mean, r, dt) = if training {
        let dims: Vec<_> = (0..x.dim()).filter(|d| *d != 1).collect();
        let mean = saved_mean.try_view(&shape[..])?;
        let r = saved_r.try_view(&shape[..])?;
        let dt = normalized_jvp(x, t, &mean, &r, &dims)?;
        (mean, r, dt)
    } else {
        let (Some(m), Some(v)) = (running_mean, running_var) else {
            return Err(torch_error!(Runtime, "expected running statistics in evaluation mode"));
        };
        torch_check!(
            crate::forward_ad::tangent(m).is_none() && crate::forward_ad::tangent(v).is_none(),
            "batch_norm is not differentiable wrt running_mean and running_var, they cannot have forward grad defined"
        );
        let r = v.try_add_scalar(eps)?.try_rsqrt()?.try_view(&shape[..])?;
        let dt = t.try_mul(&r)?;
        (m.try_view(&shape[..])?, r, dt)
    };
    affine_jvp(&x.try_sub(&mean)?.try_mul(&r)?, &dt, w, dw, db, &shape)
}

fn grouped(x: &Tensor, groups: i64) -> Result<Tensor> {
    let n = x.try_size(0)?;
    x.try_view([1, n * groups, if n == 0 { 1 } else { -1 }])
}

pub fn group_norm_mean_jvp(t: &Tensor, mean: &Tensor, groups: i64) -> Result<Tensor> {
    ops::mean_dim::call(&grouped(t, groups)?, Some(&[2]), false, None)?.try_view(&mean.sizes()[..])
}

pub fn group_norm_invstd_jvp(
    x: &Tensor,
    t: &Tensor,
    mean: &Tensor,
    r: &Tensor,
    groups: i64,
) -> Result<Tensor> {
    invstd_jvp(
        &grouped(t, groups)?,
        &grouped(x, groups)?,
        &mean.try_view([1, -1, 1])?,
        &r.try_view([1, -1, 1])?,
        &[2],
    )?
    .try_view(&r.sizes()[..])
}

#[allow(clippy::too_many_arguments)]
pub fn group_norm_jvp(
    x: &Tensor,
    t: &Tensor,
    w: Option<&Tensor>,
    dw: Option<&Tensor>,
    _b: Option<&Tensor>,
    db: Option<&Tensor>,
    mean: &Tensor,
    r: &Tensor,
    groups: i64,
) -> Result<Tensor> {
    let (m, r) = (mean.try_view([1, -1, 1])?, r.try_view([1, -1, 1])?);
    let xg = grouped(x, groups)?;
    let dt =
        normalized_jvp(&xg, &grouped(t, groups)?, &m, &r, &[2])?.try_reshape(&x.sizes()[..])?;
    let value = xg.try_sub(&m)?.try_mul(&r)?.try_reshape(&x.sizes()[..])?;
    affine_jvp(&value, &dt, w, dw, db, &channel_shape(x)?)
}

// Recomputing the gates with differentiable operators supports higher derivatives.
pub use torch2rust_aten::native::mkldnn_rnn::mkldnn_rnn_layer_backward as mkldnn_rnn_layer_differentiable_backward;
