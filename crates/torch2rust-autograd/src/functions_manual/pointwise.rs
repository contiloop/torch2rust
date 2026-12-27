// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------------------------------
// Elementwise operators

pub fn mul_tensor_backward(grad: &Tensor, other: &Tensor, self_st: ScalarType) -> Result<Tensor> {
    handle_r_to_c(self_st, &ops::mul::call(grad, &conj(other)?)?)
}

pub fn mul_tensor_backward_scalar(
    grad: &Tensor,
    other: Scalar,
    self_st: ScalarType,
) -> Result<Tensor> {
    handle_r_to_c(self_st, &ops::mul_scalar::call(grad, other.conj())?)
}

/// The gradient of a quotient that is rounded.
fn rounded(grad: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    ops::zeros_like::call(grad, Some(dtype), None, None, None, None)
}

pub fn div_tensor_self_backward(
    grad: &Tensor,
    other: &Tensor,
    self_st: ScalarType,
    rounding_mode: Option<&str>,
) -> Result<Tensor> {
    if rounding_mode.is_some() {
        return rounded(grad, self_st);
    }
    handle_r_to_c(self_st, &ops::div::call(grad, &conj(other)?)?)
}

pub fn div_tensor_self_backward_scalar(
    grad: &Tensor,
    other: Scalar,
    self_st: ScalarType,
    rounding_mode: Option<&str>,
) -> Result<Tensor> {
    if rounding_mode.is_some() {
        return rounded(grad, self_st);
    }
    handle_r_to_c(self_st, &ops::div_scalar::call(grad, other.conj())?)
}

pub fn div_tensor_other_backward(
    grad: &Tensor,
    self_: &Tensor,
    other: &Tensor,
    rounding_mode: Option<&str>,
) -> Result<Tensor> {
    if rounding_mode.is_some() {
        return rounded(grad, other.dtype());
    }
    let quotient = self_.try_div(other)?.try_div(other)?;
    handle_r_to_c(other.dtype(), &grad.try_neg()?.try_mul(&conj(&quotient)?)?)
}

pub fn pow_backward(grad: &Tensor, self_: &Tensor, exponent: Scalar) -> Result<Tensor> {
    if exponent.equal(0.0) {
        return zeros_like(self_);
    }
    let previous = match exponent {
        Scalar::ComplexDouble(z) => Scalar::from(torch2rust_c10::Complex::new(z.re - 1.0, z.im)),
        _ => Scalar::Double(exponent.try_to_double()? - 1.0),
    };
    let slope = self_.try_pow(previous)?.try_mul_scalar(exponent)?;
    handle_r_to_c(self_.dtype(), &grad.try_mul(&conj(&slope)?)?)
}

pub fn pow_backward_self(grad: &Tensor, self_: &Tensor, exponent: &Tensor) -> Result<Tensor> {
    let slope = exponent.try_mul(&self_.try_pow_tensor_tensor(&exponent.try_sub_scalar(1)?)?)?;
    let result = grad.try_mul(&conj(&slope)?)?;
    let is_constant = exponent.try_eq_scalar(0.0)?;
    let result = ops::where_self::call(&is_constant, &scalar_like(0.0, grad)?, &result)?;
    handle_r_to_c(self_.dtype(), &result)
}

fn nonnegative_real(x: &Tensor) -> Result<Tensor> {
    if !x.is_complex() {
        return x.try_ge_scalar(0);
    }
    ops::imag::call(x)?.try_eq_scalar(0)?.try_logical_and(&ops::real::call(x)?.try_ge_scalar(0)?)
}

/// At a base of 0, the derivative is 0 for exponents from 0 on, and minus infinity below.
pub fn pow_backward_exponent(
    grad: &Tensor,
    self_: &Tensor,
    exponent: &Tensor,
    result: &Tensor,
) -> Result<Tensor> {
    let is_zero = self_.try_eq_scalar(0)?.try_logical_and(&nonnegative_real(exponent)?)?;
    let base = self_.try_to(result_type([self_, exponent])?)?;
    let slope = conj(&result.try_mul(&base.try_log()?)?)?;
    let slope = ops::where_self::call(&is_zero, &scalar_like(0.0, grad)?, &slope)?;
    handle_r_to_c(exponent.dtype(), &grad.try_mul(&slope)?)
}

pub fn pow_backward_exponent_scalar(
    grad: &Tensor,
    base: Scalar,
    exponent: &Tensor,
    result: &Tensor,
) -> Result<Tensor> {
    let base = if exponent.is_complex() && !base.is_complex() {
        Scalar::ComplexDouble(base.to()?)
    } else {
        base
    };
    let mut slope = conj(&result.try_mul_scalar(base.log()?)?)?;
    if base.equal(0.0) {
        let is_zero = nonnegative_real(exponent)?;
        slope = ops::where_self::call(&is_zero, &scalar_like(0.0, grad)?, &slope)?;
    }
    handle_r_to_c(exponent.dtype(), &grad.try_mul(&slope)?)
}

pub fn angle_backward(grad: &Tensor, x: &Tensor) -> Result<Tensor> {
    if !x.is_complex() {
        return zeros_like(x);
    }
    let slope = grad
        .try_mul(x)?
        .try_div(&x.try_abs()?.try_square()?)?
        .try_mul_scalar(torch2rust_c10::Complex::new(0f64, 1.))?;
    grad_where(&x.try_ne_scalar(0)?, &slope)
}

pub fn polar_backward(grad: &Tensor, result: &Tensor) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let g = conj(grad)?;
    let radius = ops::real::call(&g.try_mul(&result.try_sgn()?)?)?;
    let phase = ops::real::call(
        &g.try_mul(&result.try_mul_scalar(torch2rust_c10::Complex::new(0f64, 1.))?)?,
    )?;
    Ok((Some(radius), Some(phase)))
}

pub fn sgn_backward(x: &Tensor, gx: &Tensor, sgn: &Tensor) -> Result<Tensor> {
    if !x.is_complex() {
        return zeros_like(sgn);
    }
    let magnitude = x.try_abs()?;
    let numerator = gx.try_sub(&sgn.try_mul(sgn)?.try_mul(&conj(gx)?)?)?;
    grad_where(&magnitude.try_ne_scalar(0)?, &numerator.try_div(&magnitude.try_mul_scalar(2)?)?)
}

pub fn log1p_backward(grad: &Tensor, self_: &Tensor) -> Result<Tensor> {
    grad.try_div(&conj(&self_.try_add_scalar(1)?)?)
}

/// At a limit itself, the gradient passes.
pub fn clamp_backward(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<Scalar>,
    max: Option<Scalar>,
) -> Result<Tensor> {
    let is_inside = match (min, max) {
        (Some(min), Some(max)) => {
            self_.try_ge_scalar(min)?.try_logical_and_(&self_.try_le_scalar(max)?)?
        }
        (Some(min), None) => self_.try_ge_scalar(min)?,
        (None, Some(max)) => self_.try_le_scalar(max)?,
        (None, None) => return Ok(grad.shallow_clone()),
    };
    grad_where(&is_inside, grad)
}

pub fn clamp_backward_tensor(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
) -> Result<Tensor> {
    let is_inside = match (min, max) {
        // The original writes to the first condition, which fails if only the second is broadcast.
        (Some(min), Some(max)) => self_.try_ge(min)?.try_logical_and(&self_.try_le(max)?)?,
        (Some(min), None) => self_.try_ge(min)?,
        (None, Some(max)) => self_.try_le(max)?,
        (None, None) => return Ok(grad.shallow_clone()),
    };
    grad_where(&is_inside, grad)
}

/// The gradients of the limits. If the lower one is above the upper one, the latter gets it all.
pub fn clamp_backward_min_max(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
    grad_input_mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let [needs_min, needs_max] = grad_input_mask;
    let min_grad = match min.filter(|_| needs_min) {
        None => None,
        Some(min) => {
            let mut is_below = self_.try_lt(min)?;
            if let Some(max) = max {
                is_below = is_below.try_logical_and(&min.try_lt(max)?)?;
            }
            Some(grad_where(&is_below, grad)?)
        }
    };
    let max_grad = match max.filter(|_| needs_max) {
        None => None,
        Some(max) => {
            let mut is_above = self_.try_gt(max)?;
            if let Some(min) = min {
                is_above = is_above.try_logical_or(&max.try_lt(min)?)?;
            }
            Some(grad_where(&is_above, grad)?)
        }
    };
    Ok((min_grad, max_grad))
}

pub fn masked_fill_backward(grad: &Tensor, mask: &Tensor) -> Result<Tensor> {
    ops::where_scalarother::call(mask, grad, Scalar::Long(0))?.try_sum()
}

// ---------------------------------------------------------------------------------------------------
// Activations

pub fn infinitely_differentiable_silu_backward(
    grad_output: &Tensor,
    input: &Tensor,
) -> Result<Tensor> {
    let sigmoid = input.try_sigmoid()?;
    let rest = input.try_mul(&sigmoid.try_neg()?.try_add_scalar(1.0)?)?.try_add_scalar(1.0)?;
    grad_output.try_mul(&sigmoid)?.try_mul(&rest)
}

pub fn gelu_double_backward(
    ggi: &Tensor,
    go: &Tensor,
    input: &Tensor,
    approximate: &str,
) -> Result<Tensor> {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, SQRT_2};
    let square = input.try_mul(input)?;
    let slope = if approximate == "tanh" {
        const BETA: f64 = SQRT_2 * FRAC_2_SQRT_PI * 0.5;
        const KAPPA: f64 = 0.044715;
        let inner = input.try_pow(3)?.try_mul_scalar(KAPPA)?.try_add(input)?;
        let tanh_inner = inner.try_mul_scalar(BETA)?.try_tanh()?;
        let f = input.try_mul_scalar(0.5)?;
        // The square of `1 / cosh(inner)`, for which there is no operator here.
        let g = tanh_inner.try_mul(&tanh_inner)?.try_neg()?.try_add_scalar(1)?;
        let h = square.try_mul_scalar(3.0 * KAPPA)?.try_add_scalar(1)?.try_mul_scalar(BETA)?;
        let f_prime_gh = g.try_mul(&h)?.try_mul_scalar(0.5)?;
        let g_prime = g.try_mul(&tanh_inner)?.try_mul(&h)?.try_mul_scalar(-2.0)?;
        let g_prime_fh = f.try_mul(&h)?.try_mul(&g_prime)?;
        let h_prime = input.try_mul_scalar(6.0 * KAPPA * BETA)?;
        let h_prime_fg = f.try_mul(&g)?.try_mul(&h_prime)?;
        f_prime_gh.try_mul_scalar(2)?.try_add(&g_prime_fh)?.try_add(&h_prime_fg)?
    } else {
        const BETA: f64 = FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * 0.5;
        let pdf = square.try_mul_scalar(-0.5)?.try_exp()?.try_mul_scalar(BETA)?;
        pdf.try_mul_scalar(2)?.try_sub(&square.try_mul(&pdf)?)?
    };
    ggi.try_mul(go)?.try_mul(&slope)
}

pub fn log_sigmoid_double_backward(grad: &Tensor, input: &Tensor) -> Result<Tensor> {
    let z = input.try_sigmoid()?;
    grad.try_mul(&z.try_sub_scalar(1)?)?.try_mul(&z)
}

pub fn clamp_jvp(
    x: &Tensor,
    dx: &Tensor,
    lo: Option<&Tensor>,
    dlo: Option<&Tensor>,
    hi: Option<&Tensor>,
    dhi: Option<&Tensor>,
) -> Result<Tensor> {
    use ops::where_self::call as choose;
    match (lo.zip(dlo), hi.zip(dhi)) {
        (Some((a, da)), Some((b, db))) => {
            let inside = choose(&x.try_gt(b)?, db, dx)?;
            choose(&a.try_gt(b)?, db, &choose(&x.try_lt(a)?, da, &inside)?)
        }
        (Some((a, da)), None) => choose(&x.try_gt(a)?, dx, da),
        (None, Some((b, db))) => choose(&x.try_lt(b)?, dx, db),
        (None, None) => Ok(dx.shallow_clone()),
    }
}

pub fn deg2rad_backward(grad: &Tensor) -> Result<Tensor> {
    grad.try_mul_scalar(1.0f64.to_radians())
}
pub fn rad2deg_backward(grad: &Tensor) -> Result<Tensor> {
    grad.try_mul_scalar(1.0f64.to_degrees())
}

pub fn sinc_backward(grad: &Tensor, x: &Tensor) -> Result<Tensor> {
    let pi = std::f64::consts::PI;
    let t = x.try_mul_scalar(pi)?;
    let denom = x.try_mul(x)?.try_mul_scalar(pi)?;
    // GCC evaluates the right operand of the subtraction first. Matching
    // that node order keeps the three half-precision contributions to t's
    // gradient in the same order as PyTorch's second backward pass.
    let numerator = if cfg!(target_env = "gnu") {
        let sin = t.try_sin()?;
        t.try_mul(&t.try_cos()?)?.try_sub(&sin)?
    } else {
        t.try_mul(&t.try_cos()?)?.try_sub(&t.try_sin()?)?
    };
    let value = grad.try_mul(&conj(&numerator.try_div(&denom)?)?)?;
    ops::where_scalarself::call(&denom.try_eq_scalar(0.0)?, 0.0.into(), &value)
}

pub fn atan2_backward(
    grad: &Tensor,
    a: &Tensor,
    b: &Tensor,
    mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let d = a.try_mul(a)?.try_add(&b.try_mul(b)?)?;
    let inv =
        ops::masked_fill_scalar::call(&d.try_reciprocal()?, &d.try_eq_scalar(0.0)?, 0.0.into())?;
    let first = mask[0].then(|| grad.try_mul(b)?.try_mul(&inv)).transpose()?;
    let second = mask[1].then(|| grad.try_mul(&a.try_neg()?)?.try_mul(&inv)).transpose()?;
    Ok((first, second))
}

pub fn copysign_tensor_self_backward(grad: &Tensor, a: &Tensor, result: &Tensor) -> Result<Tensor> {
    let ratio = result.try_div(a)?;
    grad.try_mul(&ops::masked_fill_scalar::call(&ratio, &a.try_eq_scalar(0.)?, 0.0.into())?)
}

pub fn infinitely_differentiable_logit_backward(
    grad: &Tensor,
    a: &Tensor,
    eps: Option<f64>,
) -> Result<Tensor> {
    let low = eps.unwrap_or(0.);
    let mask = ops::logical_and::call(&a.try_ge_scalar(low)?, &a.try_le_scalar(1. - low)?)?;
    let denom = a.try_mul(&a.try_neg()?.try_add_scalar(1.)?)?;
    let outside = if eps.is_some() { 0. } else { f64::NAN };
    ops::where_scalarother::call(&mask, &grad.try_div(&denom)?, outside.into())
}

pub fn mvlgamma_backward(grad: &Tensor, x: &Tensor, p: i64) -> Result<Tensor> {
    let args = torch2rust_aten::native::unary_ops::mvlgamma_args(x, p)?;
    grad.try_mul(&sum_dims(&args.try_digamma()?, &[-1], false)?)
}
fn bessel_i1_backward(grad: &Tensor, x: &Tensor, result: &Tensor, scaled: bool) -> Result<Tensor> {
    let eps = match x.dtype() {
        ScalarType::Float => f64::from(f32::EPSILON),
        ScalarType::Double => f64::EPSILON,
        _ => {
            return Err(torch2rust_c10::torch_error!(
                NotImplemented,
                "i1 backward for {}",
                x.dtype()
            ));
        }
    };
    let mask = x.try_abs()?.try_gt_scalar(eps)?;
    let safe = ops::where_scalarother::call(&mask, x, eps.into())?;
    let inv = safe.try_reciprocal()?;
    let (base, factor) = if scaled {
        (ops::special_i0e::call(&safe)?, inv.try_add(&safe.try_sgn()?)?)
    } else {
        (safe.try_i0()?, inv)
    };
    let slope = base.try_sub(&result.try_mul(&factor)?)?;
    grad.try_mul(&ops::where_scalarother::call(&mask, &slope, 0.5.into())?)
}
pub fn i1_backward(grad: &Tensor, x: &Tensor, result: &Tensor) -> Result<Tensor> {
    bessel_i1_backward(grad, x, result, false)
}
pub fn i1e_backward(grad: &Tensor, x: &Tensor, result: &Tensor) -> Result<Tensor> {
    bessel_i1_backward(grad, x, result, true)
}

pub fn elu_double_backward(
    grad: &Tensor,
    grad_output: &Tensor,
    alpha: Scalar,
    scale: Scalar,
    input_scale: Scalar,
    is_result: bool,
    x: &Tensor,
) -> Result<Tensor> {
    let product = grad.try_mul(grad_output)?.try_mul_scalar(input_scale)?;
    let derivative = if is_result {
        product
    } else {
        ops::elu_backward::call(&product, alpha, scale, input_scale, false, x)?
    };
    derivative.try_mul(&ops::lt_scalar::call(x, 0.into())?.try_to(grad.dtype())?)
}

pub fn softplus_double_backward(
    grad: &Tensor,
    input: &Tensor,
    beta: Scalar,
    threshold: Scalar,
) -> Result<Tensor> {
    let x = input.try_mul_scalar(beta)?;
    let slope = ops::sigmoid_backward::call(grad, &ops::sigmoid::call(&x)?)?;
    slope.try_mul(&ops::lt_scalar::call(&x, threshold)?.try_to(grad.dtype())?)?.try_mul_scalar(beta)
}

pub fn infinitely_differentiable_mish_backward(grad: &Tensor, input: &Tensor) -> Result<Tensor> {
    let t = ops::tanh::call(&ops::log1p::call(&input.try_exp()?)?)?;
    let rest = ops::rsub_scalar::call(&t.try_mul(&t)?, 1.into(), 1.into())?;
    grad.try_mul(&t.try_add(&input.try_mul(&ops::sigmoid::call(input)?)?.try_mul(&rest)?)?)
}

pub fn glu_double_backward(
    grad: &Tensor,
    grad_output: &Tensor,
    input: &Tensor,
    dim: i64,
) -> Result<Tensor> {
    let n = input.try_size(dim)? / 2;
    let a = ops::narrow::call(input, dim, 0, n)?;
    let s = ops::sigmoid::call(&ops::narrow::call(input, dim, n, n)?)?;
    let ga = ops::narrow::call(grad, dim, 0, n)?;
    let gb = ops::narrow::call(grad, dim, n, n)?;
    let rest = ops::rsub_scalar::call(&s, 1.into(), 1.into())?;
    let ds = s.try_mul(&rest)?;
    let first = gb.try_mul(grad_output)?.try_mul(&ds)?;
    let dds = ds.try_mul(&rest)?.try_sub(&s.try_mul(&ds)?)?;
    let second = gb
        .try_mul(&a)?
        .try_mul(grad_output)?
        .try_mul(&dds)?
        .try_add(&ga.try_mul(grad_output)?.try_mul(&ds)?)?;
    ops::cat::call(&[first, second], dim)
}

pub fn glu_double_backward_grad_output(grad: &Tensor, input: &Tensor, dim: i64) -> Result<Tensor> {
    let n = input.try_size(dim)? / 2;
    let a = ops::narrow::call(input, dim, 0, n)?;
    let ones = ops::ones_like::call(&a, None, None, None, None, None)?;
    let product = grad.try_mul(&ops::glu_backward::call(&ones, input, dim)?)?;
    ops::narrow::call(&product, dim, 0, n)?.try_add(&ops::narrow::call(&product, dim, n, n)?)
}
