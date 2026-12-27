// SPDX-License-Identifier: BSD-3-Clause
//! Elementwise losses from Loss.cpp using the existing device operators.

use crate::{Reduction, StructuredOutputs, Tensor, TensorIterator, ops};
use torch2rust_c10::{Result, torch_check};

pub(super) fn write(out: &Tensor, value: Tensor) -> Result<Tensor> {
    torch_check!(
        out.device() == value.device() && out.dtype() == value.dtype(),
        "loss output has incompatible device or dtype"
    );
    super::resize::resize_output(out, &value.sizes())?;
    ops::copy_::call(out, &value, false)
}

fn reduce(x: Tensor, r: i64) -> Result<Tensor> {
    super::loss::apply_loss_reduction(&x, Reduction::try_from(r)?)
}

fn scale(x: Tensor, input: &Tensor, r: i64) -> Result<Tensor> {
    if Reduction::try_from(r)? == Reduction::Mean { x.try_div_scalar(input.numel()) } else { Ok(x) }
}

fn weighted(x: Tensor, w: Option<&Tensor>) -> Result<Tensor> {
    if let Some(w) = w {
        let w = ops::expand::call(w, &x.sizes(), false)?;
        x.try_mul(&w)?.try_to(x.dtype())
    } else {
        Ok(x)
    }
}

pub fn binary_cross_entropy(x: &Tensor, y: &Tensor, w: Option<&Tensor>, r: i64) -> Result<Tensor> {
    torch_check!(x.dtype() == y.dtype(), "Found dtype {} but expected {}", y.dtype(), x.dtype());
    torch_check!(
        x.is_same_size(y) && x.dtype().is_floating_type(),
        "binary_cross_entropy expects matching floating point inputs"
    );
    if !x.is_meta() {
        for (name, t) in [("input", x), ("target", y)] {
            let valid = ops::logical_and::call(&t.try_ge_scalar(0)?, &t.try_le_scalar(1)?)?;
            torch_check!(
                ops::all::call(&valid)?.try_item()?.to::<bool>()?,
                "all elements of {name} should be between 0 and 1"
            );
        }
    }
    let a = ops::clamp_min::call(&x.try_log()?, (-100).into())?;
    let b = ops::clamp_min::call(&ops::log1p::call(&x.try_neg()?)?, (-100).into())?;
    let loss = y.try_sub_scalar(1)?.try_mul(&b)?.try_sub(&y.try_mul(&a)?)?;
    reduce(weighted(loss, w)?, r)
}

// Loss.cpp resizes a squeezed view, then applies weights and reduction
// through the original output shape. Reproduce the visible elements without
// resizing a view into the caller's storage or writing into its gaps.
fn bce_output_view(out: &Tensor, values: Tensor) -> Result<Tensor> {
    torch_check!(
        out.dtype() == values.dtype() && out.device() == values.device(),
        "loss output has incompatible device or dtype"
    );
    if out.is_same_size(&values) {
        return Ok(values);
    }
    if out.numel() == 0 {
        return Ok(out.shallow_clone());
    }
    let squeezed = ops::squeeze::call(&values)?;
    if ops::squeeze::call(out)?.is_same_size(&squeezed) {
        return ops::reshape::call(&values, &out.sizes());
    }
    if out.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) && out.numel() <= values.numel()
    {
        let flat = ops::reshape::call(&values, &[-1])?;
        let visible = ops::narrow::call(&flat, 0, 0, out.numel())?;
        return ops::reshape::call(&visible, &out.sizes());
    }
    // The contiguous write can cover just part of a strided destination.
    // Preserve every logical element outside that span.
    let scratch = ops::empty_strided::call(
        &out.sizes(),
        &out.strides(),
        Some(out.dtype()),
        None,
        Some(out.device()),
        None,
    )?;
    ops::copy_::call(&scratch, out, false)?;
    let view = ops::alias::call(&scratch)?;
    ops::resize_::call(&view, &squeezed.sizes(), None)?;
    ops::copy_::call(&view, &squeezed, false)?;
    Ok(scratch)
}

pub fn binary_cross_entropy_out(
    x: &Tensor,
    y: &Tensor,
    w: Option<&Tensor>,
    r: i64,
    out: &Tensor,
) -> Result<Tensor> {
    if !x.device().is_cpu() && !x.device().is_cuda() {
        return write(out, binary_cross_entropy(x, y, w, r)?);
    }
    let values = binary_cross_entropy(x, y, None, Reduction::None.into())?;
    let visible = bce_output_view(out, values)?;
    let result = reduce(weighted(visible, w)?, r)?;
    write(out, result)
}

pub fn binary_cross_entropy_backward_grad_input(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    w: Option<&Tensor>,
    r: i64,
    out: &Tensor,
) -> Result<Tensor> {
    if !x.device().is_cpu() {
        return write(out, binary_cross_entropy_backward(g, x, y, w, r)?);
    }
    let values = binary_cross_entropy_backward(g, x, y, None, Reduction::None.into())?;
    let visible = bce_output_view(out, values)?;
    write(out, scale(weighted(visible, w)?, x, r)?)
}

pub fn binary_cross_entropy_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    w: Option<&Tensor>,
    r: i64,
) -> Result<Tensor> {
    torch_check!(
        x.dtype() == y.dtype() && g.dtype() == x.dtype() && x.is_same_size(y),
        "incompatible binary_cross_entropy gradients"
    );
    let denom = x.try_neg()?.try_add_scalar(1)?.try_mul(x)?;
    let denom = ops::clamp_min::call(&denom, (1e-12_f32 as f64).into())?;
    let dx = g.try_mul(&x.try_sub(y)?)?.try_div(&denom)?;
    scale(weighted(dx, w)?, x, r)
}

pub fn smooth_shape(
    outputs: &mut StructuredOutputs,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    beta: f64,
) -> Result<TensorIterator> {
    torch_check!(beta >= 0., "smooth_l1_loss does not support negative values for beta.");
    super::loss::mse_loss_shape(outputs, x, y, r)
}

fn piecewise(x: &Tensor, y: &Tensor, r: i64, k: f64, smooth: bool) -> Result<Tensor> {
    let d = x.try_sub(y)?.try_abs()?;
    torch_check!(d.dtype().is_floating_type(), "expected a floating point tensor");
    if k == 0.0 {
        return reduce(d, r);
    }
    let square = d.try_mul_scalar(0.5)?.try_mul(&d)?;
    let tail = d.try_sub_scalar(0.5 * k)?;
    let (low, high) =
        if smooth { (square.try_div_scalar(k)?, tail) } else { (square, tail.try_mul_scalar(k)?) };
    reduce(ops::where_self::call(&ops::lt_scalar::call(&d, k.into())?, &low, &high)?, r)
}

pub fn smooth_l1_loss_out(
    iter: &mut TensorIterator,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    beta: f64,
    out: &Tensor,
) -> Result<()> {
    iter.abandon();
    write(out, piecewise(x, y, r, beta, true)?)?;
    Ok(())
}

pub fn huber_loss(x: &Tensor, y: &Tensor, r: i64, delta: f64) -> Result<Tensor> {
    torch_check!(delta > 0., "huber_loss does not support non-positive values for delta.");
    piecewise(x, y, r, delta, false)
}

pub fn smooth_l1_loss_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    beta: f64,
) -> Result<Tensor> {
    let d = x.try_sub(y)?;
    let slope = if beta == 0. {
        // PointwiseOpsKernel.cpp checks d <= -beta before d >= beta.
        // CUDA uses strict comparisons and MPS divides by abs(d), so both
        // encounter 0/0 at a tie. F.smooth_l1_loss uses L1 for beta == 0.
        let at_zero = if d.device().is_cpu() { -1.0 } else { f64::NAN };
        let sign = ops::sign::call(&d)?;
        ops::where_scalarself::call(&d.try_eq_scalar(0)?, at_zero.into(), &sign)?
    } else {
        ops::clamp::call(&d.try_div_scalar(beta)?, Some((-1).into()), Some(1.into()))?
    };
    scale(slope.try_mul(g)?, x, r)
}

pub fn huber_loss_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    delta: f64,
) -> Result<Tensor> {
    let slope = ops::clamp::call(&x.try_sub(y)?, Some((-delta).into()), Some(delta.into()))?;
    scale(slope.try_mul(g)?, x, r)
}

pub fn soft_margin_loss(x: &Tensor, y: &Tensor, r: i64) -> Result<Tensor> {
    let y = ops::expand::call(y, &x.sizes(), false)?;
    let z = x.try_neg()?.try_mul(&y)?.try_to(x.dtype())?.try_exp()?;
    reduce(ops::log1p::call(&z)?, r)
}

pub fn soft_margin_loss_backward(g: &Tensor, x: &Tensor, y: &Tensor, r: i64) -> Result<Tensor> {
    let z = y.try_neg()?.try_mul(x)?.try_exp()?;
    let slope = scale(y.try_mul(&z)?.try_neg()?, x, r)?.try_div(&z.try_add_scalar(1)?)?;
    slope.try_mul(g)
}

macro_rules! outputs {
    ($($out:ident => $f:ident($($arg:ident:$ty:ty),+);)*) => {$(
        pub fn $out($($arg:$ty,)+ out:&Tensor)->Result<Tensor>{
            write(out,$f($($arg),+)?)
        }
    )*};
}
outputs! {
    smooth_l1_loss_backward_grad_input => smooth_l1_loss_backward(g:&Tensor,x:&Tensor,y:&Tensor,r:i64,beta:f64);
    huber_loss_out => huber_loss(x:&Tensor,y:&Tensor,r:i64,delta:f64);
    huber_loss_backward_out => huber_loss_backward(g:&Tensor,x:&Tensor,y:&Tensor,r:i64,delta:f64);
    soft_margin_loss_out => soft_margin_loss(x:&Tensor,y:&Tensor,r:i64);
    soft_margin_loss_backward_grad_input => soft_margin_loss_backward(g:&Tensor,x:&Tensor,y:&Tensor,r:i64);
}
