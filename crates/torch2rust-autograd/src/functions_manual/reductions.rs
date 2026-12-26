// SPDX-License-Identifier: BSD-3-Clause

pub fn softmax_double_backward(
    grad: &Tensor,
    grad_output: &Tensor,
    dim: i64,
    output: &Tensor,
) -> Result<Tensor> {
    let product = grad_output.try_mul(grad)?;
    let own = sum_dims(&output.try_mul(grad_output)?, &[dim], true)?.try_mul(grad)?;
    let other = grad_output.try_mul(&sum_dims(&output.try_mul(grad)?, &[dim], true)?)?;
    product.try_sub(&own)?.try_sub(&other)
}

// ---------------------------------------------------------------------------------------------------
// Reductions

pub fn restore_reduced_dims(output: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
    if keepdim {
        return Ok(output.shallow_clone());
    }
    let rank = output.dim() + dims.len() as i64;
    let mut shape = DimVector::from_elem(0, rank as usize);
    for dim in dims {
        shape[maybe_wrap_dim(*dim, rank, false)? as usize] = 1;
    }
    let sizes = output.sizes();
    let mut sizes = sizes.iter();
    for size in shape.iter_mut().filter(|size| **size == 0) {
        *size = *sizes.next().expect("every other dimension is one of the output");
    }
    ops::reshape::call(output, &shape)
}

/// Shares the gradient among the elements of the mask.
pub fn scale_grad_by_count(grad: &Tensor, mask: &Tensor, dims: &[i64]) -> Result<Tensor> {
    grad.try_div(&sum_dims(mask, dims, true)?)?.try_mul(mask)
}

pub fn sum_backward(
    grad: &Tensor,
    sizes: &[i64],
    opt_dims: Option<&[i64]>,
    keepdim: bool,
) -> Result<Tensor> {
    let dims = opt_dims.filter(|dims| !(keepdim || sizes.is_empty() || dims.is_empty()));
    let grad = match dims {
        Some(dims) => &unsqueeze_multiple(grad, Some(dims), sizes.len() as i64)?,
        None => grad,
    };
    ops::expand::call(grad, sizes, false)
}

pub fn mean_backward(
    grad: &Tensor,
    shape: &[i64],
    opt_dim: Option<&[i64]>,
    numel: i64,
    keepdim: bool,
) -> Result<Tensor> {
    let count = match opt_dim.filter(|dims| !dims.is_empty()) {
        Some(dims) => safe_size(shape, dims)?,
        None => numel,
    };
    sum_backward(grad, shape, opt_dim, keepdim)?.try_div_scalar(count)
}

pub fn cumsum_backward(grad: &Tensor, dim: i64) -> Result<Tensor> {
    if grad.numel() <= 1 || grad.try_size(dim)? == 1 {
        return Ok(grad.shallow_clone());
    }
    let reversed = ops::flip::call(grad, &[dim])?;
    ops::flip::call(&ops::cumsum::call(&reversed, dim, None)?, &[dim])
}

/// The product of all other elements along a dimension, which is right for elements that are 0.
fn prod_safe_zeros_backward(grad: &Tensor, input: &Tensor, dim: i64) -> Result<Tensor> {
    if input.numel() == 0 {
        return ops::expand_as::call(grad, input);
    }
    let size = input.try_size(dim)?;
    if size == 1 {
        return Ok(grad.shallow_clone());
    }
    let mut ones_size = input.sizes();
    ones_size[dim as usize] = 1;
    let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = grad.options();
    let ones = ops::ones::call(&ones_size, dtype_opt, layout_opt, device_opt, None)?;
    let before = ops::narrow::call(input, dim, 0, size - 1)?;
    let before = ops::cat::call(&[ones.shallow_clone(), before], dim)?;
    let after = ops::flip::call(&ops::narrow::call(input, dim, 1, size - 1)?, &[dim])?;
    let after = ops::cat::call(&[ones, after], dim)?;
    let after = ops::flip::call(&ops::cumprod::call(&after, dim, None)?, &[dim])?;
    let others = ops::cumprod::call(&before, dim, None)?.try_mul(&after)?;
    grad.try_mul(&conj(&others)?)
}

pub fn prod_backward(grad: &Tensor, input: &Tensor, result: &Tensor) -> Result<Tensor> {
    if input.dim() == 0 {
        return Ok(grad.shallow_clone());
    }
    if !input.is_meta() {
        let num_zeros = ops::nonzero::call(&input.try_eq_scalar(0)?)?.try_size(0)?;
        if num_zeros == 0 {
            return grad.try_mul(&conj(&result.try_div(input)?)?);
        }
        if num_zeros > 1 && !GradMode::is_enabled() {
            return zeros_like(input);
        }
    }
    let flat = ops::contiguous::call(input, MemoryFormat::Contiguous)?.try_view([-1])?;
    prod_safe_zeros_backward(grad, &flat, 0)?.try_view(&input.sizes()[..])
}

pub fn prod_backward_dim(
    grad: &Tensor,
    input: &Tensor,
    result: &Tensor,
    dim: i64,
    keepdim: bool,
) -> Result<Tensor> {
    if input.dim() == 0 {
        return Ok(grad.shallow_clone());
    }
    let dim = maybe_wrap_dim(dim, input.dim(), true)?;
    let (mut grad, mut result) = (grad.shallow_clone(), result.shallow_clone());
    if !keepdim {
        grad = ops::unsqueeze::call(&grad, dim)?;
        result = ops::unsqueeze::call(&result, dim)?;
    }
    if !input.is_meta() {
        let num_zeros: i64 = ops::item::call(&input.try_eq_scalar(0)?.try_sum()?)?.to()?;
        if num_zeros == 0 {
            return grad.try_mul(&conj(&result.try_div(input)?)?);
        }
    }
    prod_safe_zeros_backward(&grad, input, dim)
}

/// The gradient of the largest or smallest element. Several equal ones share it.
pub fn evenly_distribute_backward(grad: &Tensor, input: &Tensor, value: &Tensor) -> Result<Tensor> {
    if !input.is_cpu() {
        // Asking for the value would wait for the device.
        let both_nan = ops::isnan::call(input)?.try_logical_and_(&ops::isnan::call(value)?)?;
        let mask = input.try_eq(value)?.try_logical_or_(&both_nan)?;
        return mask.try_mul(&grad.try_div(&mask.try_sum()?)?);
    }
    let is_nan: bool = ops::item::call(&ops::isnan::call(value)?)?.to()?;
    let mask = if is_nan { ops::isnan::call(input)? } else { input.try_eq(value)? };
    let share = grad.try_div(&mask.try_sum()?)?;
    let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = input.options();
    let sizes = input.sizes();
    let zeros = ops::new_zeros::call(grad, &sizes, dtype_opt, layout_opt, device_opt, None)?;
    ops::masked_fill_::call(&zeros, &mask, &share)
}

pub fn var_backward(
    grad: &Tensor,
    self_: &Tensor,
    dim_opt: Option<&[i64]>,
    correction: Option<Scalar>,
    keepdim: bool,
) -> Result<Tensor> {
    let correction: f64 = correction.unwrap_or(ONE).to()?;
    let Some(dims) = dim_opt.filter(|_| self_.dim() != 0) else {
        let mean = self_.try_mean()?;
        let degrees = self_.numel() as f64 - correction;
        if degrees <= 0.0 {
            // The factor is infinite. Its product with a distance of 0 is no number.
            let (nan, infinity) = (Scalar::Double(f64::NAN), Scalar::Double(f64::INFINITY));
            let is_mean = self_.try_eq(&mean)?;
            return grad.try_mul(&ops::where_scalar::call(&is_mean, nan, infinity)?);
        }
        return grad.try_mul_scalar(2.0 / degrees)?.try_mul(&self_.try_sub(&mean)?);
    };
    let grad = if !keepdim && self_.dim() > 1 {
        &unsqueeze_multiple(grad, Some(dims), self_.dim())?
    } else {
        grad
    };
    let degrees = safe_size(&self_.sizes(), dims)? as f64 - correction;
    let mean = ops::mean_dim::call(self_, Some(dims), true, None)?;
    grad.try_mul_scalar(2.0 / degrees)?.try_mul(&self_.try_sub(&mean)?)
}

pub fn std_backward(
    result: &Tensor,
    grad: &Tensor,
    self_: &Tensor,
    dim: Option<&[i64]>,
    correction: Option<Scalar>,
    keepdim: bool,
) -> Result<Tensor> {
    let grad_var = grad.try_div(&result.try_mul_scalar(2)?)?;
    let grad_var = zero_where_zero(&grad_var, result)?;
    var_backward(&grad_var, self_, dim, correction, keepdim)
}

/// Replaces the elements of a new tensor with 0 where another tensor is 0.
fn zero_where_zero(tensor: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::masked_fill__scalar::call(tensor, &other.try_eq_scalar(0)?, Scalar::Long(0))
}

pub fn norm_backward(
    grad: &Tensor,
    self_: &Tensor,
    p: Option<Scalar>,
    norm: &Tensor,
) -> Result<Option<Tensor>> {
    norm_backward_dim(grad, self_, p, norm, &[], true)
}

pub fn norm_backward_dim(
    grad: &Tensor,
    self_: &Tensor,
    p: Option<Scalar>,
    norm: &Tensor,
    dim: &[i64],
    keepdim: bool,
) -> Result<Option<Tensor>> {
    let p: f64 = p.unwrap_or(Scalar::Double(2.0)).to()?;
    let (mut grad, mut norm) = (grad.shallow_clone(), norm.shallow_clone());
    if !keepdim && self_.dim() != 0 {
        grad = unsqueeze_multiple(&grad, Some(dim), self_.dim())?;
        norm = unsqueeze_multiple(&norm, Some(dim), self_.dim())?;
    }
    if p == 0.0 {
        return Ok(None);
    }
    if p == 1.0 {
        return self_.try_sgn()?.try_mul(&grad).map(Some);
    }
    if p == 2.0 {
        return grad.try_mul(&zero_where_zero(&self_.try_div(&norm)?, &norm)?).map(Some);
    }
    if p.is_infinite() {
        let self_abs = self_.try_abs()?;
        let mask = self_abs.try_eq(&norm)?.try_logical_or(&ops::isnan::call(&self_abs)?)?;
        let share = grad.try_div(&sum_dims(&mask, dim, true)?)?;
        return self_.try_sgn()?.try_mul(&share.try_mul(&mask)?).map(Some);
    }
    if p < 1.0 {
        let power = zero_where_zero(&self_.try_abs()?.try_pow(p - 1.0)?, self_)?;
        let self_scaled = self_.try_sgn()?.try_mul(&power)?;
        return self_scaled.try_mul(&grad)?.try_mul(&norm.try_pow(1.0 - p)?).map(Some);
    }
    let self_scaled = if p < 2.0 {
        self_.try_sgn()?.try_mul(&self_.try_abs()?.try_pow(p - 1.0)?)?
    } else {
        self_.try_mul(&self_.try_abs()?.try_pow(p - 2.0)?)?
    };
    let scale = zero_where_zero(&grad.try_div(&norm.try_pow(p - 1.0)?)?, &norm)?;
    self_scaled.try_mul(&scale).map(Some)
}

pub fn linalg_vector_norm_backward(
    grad: &Tensor,
    self_: &Tensor,
    ord: Scalar,
    norm: &Tensor,
    opt_dim: Option<&[i64]>,
    keepdim: bool,
) -> Result<Option<Tensor>> {
    norm_backward_dim(grad, self_, Some(ord), norm, opt_dim.unwrap_or(&[]), keepdim)
}

pub fn evenly_read_jvp(t: &Tensor, x: &Tensor, value: &Tensor) -> Result<Tensor> {
    let mask = x.try_eq(value)?;
    mask.try_mul(&t.try_div(&mask.try_sum()?)?)?.try_sum()
}
pub fn amaxamin_jvp(
    x: &Tensor,
    t: &Tensor,
    value: &Tensor,
    dims: &[i64],
    keep: bool,
) -> Result<Tensor> {
    let mask = x.try_eq(&restore_reduced_dims(value, dims, keep)?)?;
    sum_dims(&grad_where(&mask, t)?, dims, keep)?.try_div(&sum_dims(&mask, dims, keep)?)
}
pub fn logsumexp_jvp(x: &Tensor, t: &Tensor, dims: &[i64], keep: bool) -> Result<Tensor> {
    let exp = if x.numel() == 0 {
        x.try_exp()?
    } else {
        x.try_sub(&ops::amax::call(&ops::real::call(x)?, dims, true)?)?.try_exp()?
    };
    sum_dims(&exp.try_mul(t)?, dims, keep)?.try_div(&sum_dims(&exp, dims, keep)?)
}
pub fn safe_logsumexp_jvp(x: &Tensor, t: &Tensor, dims: &[i64], keep: bool) -> Result<Tensor> {
    let result = logsumexp_jvp(x, t, dims, keep)?;
    let count = sum_dims(&x.try_ne_scalar(f64::NEG_INFINITY)?, dims, keep)?;
    grad_where(&count.try_ne_scalar(0)?, &result)
}
pub fn cumprod_jvp(t: &Tensor, x: &Tensor, y: &Tensor, dim: i64) -> Result<Tensor> {
    let dx = ops::cumsum::call(&t.try_div(x)?, dim, None)?.try_mul(y)?;
    let zeros = x.try_eq_scalar(0)?;
    if x.dim() == 0 {
        return ops::where_self::call(&zeros, t, &dx);
    }
    let count = ops::cumsum::call(&zeros, dim, None)?;
    let first = zeros.try_logical_and(&count.try_eq_scalar(1)?)?;
    let replaced = ops::where_self::call(&first, t, x)?;
    ops::where_self::call(&count.try_ne_scalar(0)?, &ops::cumprod::call(&replaced, dim, None)?, &dx)
}
pub fn norm_jvp(
    x: &Tensor,
    t: &Tensor,
    p: Option<Scalar>,
    y: &Tensor,
    dims: &[i64],
    keep: bool,
) -> Result<Tensor> {
    let order: f64 = p.unwrap_or(Scalar::Double(2.)).to()?;
    if order == 2.0 {
        let dot = sum_dims(&ops::real::call(&x.try_mul(&conj(t)?)?)?, dims, keep)?;
        return zero_where_zero(&dot.try_div(y)?.try_to(dot.dtype())?, y);
    }
    let ones = ops::ones_like::call(y, None, None, None, None, None)?;
    let Some(slope) = norm_backward_dim(&ones, x, p, y, dims, keep)? else { return zeros_like(y) };
    sum_dims(&ops::real::call(&conj(&slope)?.try_mul(t)?)?, dims, keep)
}
pub fn norm_jvp_dim(x: &Tensor, t: &Tensor, p: Option<Scalar>, y: &Tensor) -> Result<Tensor> {
    norm_jvp(x, t, p, y, &[], true)
}
pub fn linalg_vector_norm_jvp(
    x: &Tensor,
    t: &Tensor,
    p: Scalar,
    y: &Tensor,
    dims: Option<&[i64]>,
    keep: bool,
) -> Result<Tensor> {
    norm_jvp(x, t, Some(p), y, dims.unwrap_or_default(), keep)
}

pub fn logsumexp_backward(
    grad: &Tensor,
    x: &Tensor,
    result: &Tensor,
    dim: &[i64],
    keep: bool,
) -> Result<Tensor> {
    let restore = |v: &Tensor| restore_reduced_dims(v, dim, keep || x.dim() == 0);
    restore(grad)?.try_mul(&conj(&x.try_sub(&restore(result)?)?.try_exp()?)?)
}

pub fn nansum_backward(
    grad: &Tensor,
    x: &Tensor,
    dims: Option<&[i64]>,
    keep: bool,
) -> Result<Tensor> {
    sum_backward(grad, &x.sizes(), dims, keep)?
        .try_mul(&ops::logical_not::call(&ops::isnan::call(x)?)?)
}

fn with_mean_gradient(
    dispersion: Option<Tensor>,
    mean: Option<&Tensor>,
    x: &Tensor,
    dims: Option<&[i64]>,
    keep: bool,
) -> Result<Tensor> {
    let Some(grad) = mean else {
        return dispersion.map_or_else(|| zeros_like(x), Ok);
    };
    let term = mean_backward(grad, &x.sizes(), dims, x.numel(), keep)?;
    match dispersion {
        Some(other) => other.try_add(&term),
        None => Ok(term),
    }
}

pub fn std_mean_backward(
    gstd: Option<&Tensor>,
    gmean: Option<&Tensor>,
    x: &Tensor,
    std: &Tensor,
    dims: Option<&[i64]>,
    correction: Option<Scalar>,
    keep: bool,
) -> Result<Tensor> {
    let term = gstd.map(|g| std_backward(std, g, x, dims, correction, keep)).transpose()?;
    with_mean_gradient(term, gmean, x, dims, keep)
}

pub fn var_mean_backward(
    gvar: Option<&Tensor>,
    gmean: Option<&Tensor>,
    x: &Tensor,
    dims: Option<&[i64]>,
    correction: Option<Scalar>,
    keep: bool,
) -> Result<Tensor> {
    let term = gvar.map(|g| var_backward(g, x, dims, correction, keep)).transpose()?;
    with_mean_gradient(term, gmean, x, dims, keep)
}

fn aminmax_dims(x: &Tensor, dim: Option<i64>) -> Result<DimVector> {
    match dim {
        Some(d) if x.dim() > 0 => Ok(DimVector::from_slice(&[maybe_wrap_dim(d, x.dim(), true)?])),
        _ => Ok((0..x.dim()).collect()),
    }
}

pub fn aminmax_jvp(
    x: &Tensor,
    t: &Tensor,
    value: &Tensor,
    dim: Option<i64>,
    keep: bool,
) -> Result<Tensor> {
    amaxamin_jvp(x, t, value, &aminmax_dims(x, dim)?, keep)
}

pub fn aminmax_backward(
    x: &Tensor,
    dim: Option<i64>,
    keep: bool,
    gmin: Option<&Tensor>,
    gmax: Option<&Tensor>,
    min: &Tensor,
    max: &Tensor,
) -> Result<Tensor> {
    let dims = aminmax_dims(x, dim)?;
    let part = |g: &Tensor, value: &Tensor| {
        let mask = x.try_eq(&restore_reduced_dims(value, &dims, keep)?)?;
        scale_grad_by_count(&restore_reduced_dims(g, &dims, keep)?, &mask, &dims)
    };
    match (gmin, gmax) {
        (Some(a), Some(b)) => part(a, min)?.try_add(&part(b, max)?),
        (Some(a), None) => part(a, min),
        (None, Some(b)) => part(b, max),
        (None, None) => zeros_like(x),
    }
}

pub fn logcumsumexp_backward(grad: &Tensor, x: &Tensor, y: &Tensor, dim: i64) -> Result<Tensor> {
    if grad.dim() == 0 || grad.numel() == 0 {
        return Ok(grad.shallow_clone());
    }
    let weighted = |log_grad: &Tensor| {
        let rev = ops::flip::call(&log_grad.try_sub(y)?, &[dim])?;
        let acc = ops::logcumsumexp::call(&rev, dim)?;
        ops::flip::call(&acc, &[dim])?.try_add(x)?.try_exp()
    };
    if grad.is_complex() {
        return conj(&weighted(&conj(grad)?.try_log()?)?);
    }
    let floor = -grad.dtype().float_limits().expect("floating gradient").1;
    let magnitude = grad.try_abs()?.try_log()?;
    let part =
        |mask: &Tensor| weighted(&ops::where_scalarother::call(mask, &magnitude, floor.into())?);
    part(&grad.try_gt_scalar(0)?)?.try_sub(&part(&grad.try_lt_scalar(0)?)?)
}

pub fn logcumsumexp_jvp(x: &Tensor, t: &Tensor, dim: i64) -> Result<Tensor> {
    let exp = if x.is_complex() {
        x.try_exp()?
    } else {
        x.try_sub(&ops::max_dim::call(x, dim, true)?.0)?.try_exp()?
    };
    let denominator = ops::cumsum::call(&exp, dim, None)?.try_add_scalar(1e-13)?;
    ops::cumsum::call(&exp.try_mul(t)?, dim, None)?.try_div(&denominator)
}

pub fn renorm_backward(
    grad: &Tensor,
    x: &Tensor,
    p: Scalar,
    dim: i64,
    maxnorm: Scalar,
) -> Result<Tensor> {
    let (norm, dims) = torch2rust_aten::native::normalization::renorm_norm(x, p, dim, true)?;
    let product = ops::real::call(&conj(x)?.try_mul(grad)?)?;
    let dot = ops::sum_dim_intlist::call(&product, Some(&dims), true, Some(norm.dtype()))?;
    let nb =
        norm_backward_dim(&dot, x, Some(p), &norm, &dims, true)?.expect("renorm requires p > 0");
    let inv = norm.try_add_scalar(1e-7)?.try_reciprocal()?;
    let scaled = inv.try_mul_scalar(maxnorm)?.try_mul(&grad.try_sub(&inv.try_mul(&nb)?)?)?;
    ops::where_self::call(&norm.try_gt_scalar(maxnorm)?, &scaled.try_to(grad.dtype())?, grad)
}

pub fn renorm_jvp(x: &Tensor, t: &Tensor, p: Scalar, dim: i64, maxnorm: Scalar) -> Result<Tensor> {
    let (norm, dims) = torch2rust_aten::native::normalization::renorm_norm(x, p, dim, false)?;
    let dn = norm_jvp(x, t, Some(p), &norm, &dims, true)?;
    let inv = norm.try_add_scalar(1e-7)?.try_reciprocal()?;
    let scaled =
        inv.try_mul_scalar(maxnorm)?.try_mul(&t.try_sub(&x.try_mul(&inv)?.try_mul(&dn)?)?)?;
    ops::where_self::call(&norm.try_gt_scalar(maxnorm)?, &scaled, t)
}
