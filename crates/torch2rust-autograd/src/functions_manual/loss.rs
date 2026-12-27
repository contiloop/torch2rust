// SPDX-License-Identifier: BSD-3-Clause

fn scale_loss_gradient(mut dx: Tensor, x: &Tensor, w: Option<&Tensor>, r: i64) -> Result<Tensor> {
    if let Some(w) = w {
        dx = dx.try_mul(w)?;
    }
    if Reduction::try_from(r)? == Reduction::Mean {
        dx = dx.try_div_scalar(x.numel())?;
    }
    Ok(dx)
}

pub fn binary_cross_entropy_target_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    w: Option<&Tensor>,
    r: i64,
) -> Result<Tensor> {
    scale_loss_gradient(ops::logit::call(x, None)?.try_neg()?.try_mul(g)?, y, w, r)
}

pub fn binary_cross_entropy_double_backward_target(
    g: &Tensor,
    go: &Tensor,
    x: &Tensor,
    y: &Tensor,
    w: Option<&Tensor>,
    r: i64,
) -> Result<Tensor> {
    let d = x.try_neg()?.try_add_scalar(1)?.try_mul(x)?;
    {
        let _guard = crate::no_grad();
        ops::clamp_min_::call(&d, 1e-12.into())?;
    }
    scale_loss_gradient(g.try_neg()?.try_mul(go)?.try_div(&d)?, y, w, r)
}

pub fn binary_cross_entropy_double_backward(
    go: &Tensor,
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    w: Option<&Tensor>,
    r: i64,
) -> Result<Tensor> {
    let a = x.try_add_scalar(1e-12)?;
    let b = x.try_neg()?.try_add_scalar(1)?.try_add_scalar(1e-12)?;
    let num = x.try_mul(x)?.try_sub(&x.try_mul_scalar(2)?.try_mul(y)?)?.try_add(y)?;
    let d = a.try_pow(2)?.try_mul(&b.try_pow(2)?)?;
    scale_loss_gradient(num.try_div(&d)?.try_mul(&g.try_mul(go)?)?, x, w, r)
}

pub fn binary_cross_entropy_double_backward_grad_output(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    w: Option<&Tensor>,
    r: i64,
) -> Result<Tensor> {
    let a = x.try_add_scalar(1e-12)?;
    let b = x.try_neg()?.try_add_scalar(1)?.try_add_scalar(1e-12)?;
    scale_loss_gradient(x.try_sub(y)?.try_div(&a.try_mul(&b)?)?.try_mul(g)?, x, w, r)
}

pub fn smooth_l1_loss_double_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    beta: f64,
) -> Result<Tensor> {
    if beta == 0. {
        return ops::zeros_like::call(g, None, None, None, None, None);
    }
    let mask = ops::lt_scalar::call(&x.try_sub(y)?.try_abs()?, beta.into())?;
    scale_loss_gradient(g.try_mul(&mask)?.try_div_scalar(beta)?, x, None, r)
}

pub fn huber_loss_double_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    delta: f64,
) -> Result<Tensor> {
    let mask = ops::lt_scalar::call(&x.try_sub(y)?.try_abs()?, delta.into())?;
    scale_loss_gradient(g.try_mul(&mask)?, x, None, r)
}

pub fn soft_margin_loss_double_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
) -> Result<Tensor> {
    let z = x.try_mul(&y.try_neg()?)?.try_exp()?;
    let d = z.try_add_scalar(1)?;
    let dx = g.try_mul(&y.try_mul(y)?)?.try_mul(&z)?.try_div(&d.try_mul(&d)?)?;
    scale_loss_gradient(dx, x, None, r)
}

fn loss_grad_output(
    g: &Tensor,
    go: &Tensor,
    r: i64,
    backward: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    if Reduction::try_from(r)? == Reduction::None {
        return backward(g);
    }
    let ones = ops::ones_like::call(go, None, None, None, None, None)?;
    backward(&ones)?.try_mul(g)?.try_sum()
}

pub fn huber_loss_double_backward_grad_output(
    g: &Tensor,
    go: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    delta: f64,
) -> Result<Tensor> {
    loss_grad_output(g, go, r, |v| ops::huber_loss_backward::call(v, x, y, r, delta))
}

pub fn soft_margin_loss_double_backward_grad_output(
    g: &Tensor,
    go: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
) -> Result<Tensor> {
    loss_grad_output(g, go, r, |v| ops::soft_margin_loss_backward::call(v, x, y, r))
}

/// The CUDA CTC operator has already computed the gradient for each batch item.
pub fn _cudnn_ctc_loss_backward(
    grad: &Tensor,
    loss: &Tensor,
    raw: &Tensor,
    zero_infinity: bool,
) -> Result<Tensor> {
    let column = |t: &Tensor| ops::unsqueeze::call(&ops::unsqueeze::call(t, 0)?, 2);
    let scaled = raw.try_mul(&column(grad)?)?;
    if zero_infinity {
        ops::where_scalarself::call(&column(loss)?.try_eq_scalar(0)?, 0.into(), &scaled)
    } else {
        Ok(scaled)
    }
}
