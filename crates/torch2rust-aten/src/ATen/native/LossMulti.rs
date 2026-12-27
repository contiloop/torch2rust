// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/LossMulti.h
//   merged  aten/src/ATen/native/LossMultiMargin.cpp
//   merged  aten/src/ATen/native/LossMultiLabelMargin.cpp

//! Multiclass and multilabel hinge penalties. All indexing and reductions
//! stay on the input device, including construction of the target mask.
#![allow(clippy::too_many_arguments)]

use super::{loss::apply_loss_reduction, loss_pointwise::write};
use crate::{Reduction, Tensor, ops};
use torch2rust_c10::{Result, Scalar, ScalarType, torch_check};

struct Layout {
    batch: i64,
    classes: i64,
    vector: bool,
    reduction: Reduction,
}

impl Layout {
    fn check(x: &Tensor, y: &Tensor, r: i64, multiple: bool) -> Result<Self> {
        let classes = x.sizes().last().copied().unwrap_or(1);
        torch_check!(
            x.dim() <= 2 && classes > 0,
            "Expected non-empty vector or matrix with optional 0-dim batch size, but got: {:?}",
            x.sizes()
        );
        torch_check!(
            matches!(x.dtype(), ScalarType::Float | ScalarType::Double),
            "expected Float or Double scores"
        );
        torch_check!(
            x.device() == y.device() && y.dtype() == ScalarType::Long,
            "expected Long target on the input device"
        );
        let batch = x.numel() / classes;
        let valid = if multiple {
            if x.dim() < 2 { y.dim() < 2 && y.numel() == classes } else { x.is_same_size(y) }
        } else {
            y.dim() <= 1 && y.numel() == batch
        };
        torch_check!(
            valid,
            "inconsistent target size: {:?} for input of size: {:?}",
            y.sizes(),
            x.sizes()
        );
        if y.numel() > 0 && !y.is_meta() {
            let lo = ops::min::call(y)?.try_item()?.to::<i64>()?;
            let hi = ops::max::call(y)?.try_item()?.to::<i64>()?;
            torch_check!(
                lo >= if multiple { -1 } else { 0 } && hi < classes,
                "target out of range"
            );
        }
        let reduction = Reduction::try_from(r)?;
        let vector = reduction == Reduction::None && y.dim() > i64::from(multiple);
        Ok(Self { batch, classes, vector, reduction })
    }
    fn finish(&self, values: &Tensor) -> Result<Tensor> {
        let loss = values.try_div_scalar(self.classes)?;
        if self.reduction == Reduction::None && !self.vector {
            return ops::reshape::call(&loss, &[]);
        }
        apply_loss_reduction(&loss, self.reduction)
    }
    fn gradient(&self, g: &Tensor, x: &Tensor) -> Result<Tensor> {
        // Both upstream backward kernels assume that the scalar or all batch
        // elements exist. Validate the entire gradient before any indexing.
        let valid = if self.vector { g.sizes()[..] == [self.batch] } else { g.dim() == 0 };
        torch_check!(
            valid && g.dtype() == x.dtype() && g.device() == x.device(),
            "invalid grad_output for margin loss"
        );
        let divisor = if self.reduction == Reduction::Mean { x.numel() } else { self.classes };
        let g = if self.vector { ops::unsqueeze::call(g, 1)? } else { g.shallow_clone() };
        g.try_div_scalar(divisor)
    }
}

fn sum_rows(x: &Tensor) -> Result<Tensor> {
    ops::sum_dim_intlist::call(x, Some(&[1]), false, None)
}

// Every positive gap contributes its slope to the competing class and
// subtracts the same amount from the selected class.
fn slopes(positive: &Tensor, labels: &Tensor) -> Result<Tensor> {
    let negative = ops::unsqueeze::call(&sum_rows(positive)?.try_neg()?, 1)?;
    ops::scatter_add::call(positive, 1, labels, &negative)
}

fn single(
    input: &Tensor,
    target: &Tensor,
    p: Scalar,
    margin: Scalar,
    weight: Option<&Tensor>,
    r: i64,
    grad: Option<&Tensor>,
) -> Result<Tensor> {
    let layout = Layout::check(input, target, r, false)?;
    let Layout { batch, classes, .. } = layout;
    let grad = grad.map(|g| layout.gradient(g, input)).transpose()?;
    let p = p.to::<i64>()?;
    torch_check!(p == 1 || p == 2, "only p == 1 and p == 2 supported");
    if let Some(w) = weight {
        torch_check!(
            w.dim() <= 1
                && w.numel() == classes
                && w.dtype() == input.dtype()
                && w.device() == input.device(),
            "invalid weight for multi_margin_loss"
        );
    }
    let x = ops::reshape::call(input, &[batch, classes])?;
    let labels = ops::reshape::call(target, &[batch, 1])?;
    let correct = ops::gather::call(&x, 1, &labels, false)?;
    let gap = correct.try_neg()?.try_add_scalar(margin)?.try_add(&x)?;
    let indices = ops::arange::call(
        classes.into(),
        Some(ScalarType::Long),
        None,
        Some(input.device()),
        None,
    )?;
    let mask = ops::logical_and::call(&ops::ne::call(&indices, &labels)?, &gap.try_gt_scalar(0)?)?;
    let values = match (grad.is_some(), p) {
        (true, 1) => mask.try_to(x.dtype())?,
        (true, _) => gap.try_mul_scalar(2)?,
        (false, 1) => gap,
        (false, _) => gap.try_mul(&gap)?,
    };
    let values = if let Some(w) = weight {
        let w = ops::reshape::call(w, &[classes])?;
        let w = ops::index_select::call(&w, 0, &ops::reshape::call(target, &[batch])?)?;
        values.try_mul(&ops::unsqueeze::call(&w, 1)?)?
    } else {
        values
    };
    let values = ops::where_scalarother::call(&mask, &values, 0.into())?;
    if let Some(g) = grad {
        let dx = slopes(&values, &labels)?.try_mul(&g)?;
        ops::reshape::call(&dx, &input.sizes())
    } else {
        layout.finish(&sum_rows(&values)?)
    }
}

pub fn multi_margin_loss(
    x: &Tensor,
    y: &Tensor,
    p: Scalar,
    m: Scalar,
    w: Option<&Tensor>,
    r: i64,
) -> Result<Tensor> {
    single(x, y, p, m, w, r, None)
}
pub fn multi_margin_loss_out(
    x: &Tensor,
    y: &Tensor,
    p: Scalar,
    m: Scalar,
    w: Option<&Tensor>,
    r: i64,
    out: &Tensor,
) -> Result<Tensor> {
    write(out, multi_margin_loss(x, y, p, m, w, r)?)
}
pub fn multi_margin_loss_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    p: Scalar,
    m: Scalar,
    w: Option<&Tensor>,
    r: i64,
) -> Result<Tensor> {
    single(x, y, p, m, w, r, Some(g))
}
pub fn multi_margin_loss_backward_grad_input(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    p: Scalar,
    m: Scalar,
    w: Option<&Tensor>,
    r: i64,
    out: &Tensor,
) -> Result<Tensor> {
    write(out, multi_margin_loss_backward(g, x, y, p, m, w, r)?)
}

fn multiple(
    input: &Tensor,
    target: &Tensor,
    r: i64,
    backward: Option<(&Tensor, &Tensor)>,
) -> Result<(Tensor, Tensor)> {
    let layout = Layout::check(input, target, r, true)?;
    let Layout { batch, classes, .. } = layout;
    let grad = backward.map(|(g, _)| layout.gradient(g, input)).transpose()?;
    let x = ops::reshape::call(input, &[batch, classes])?;
    let labels = ops::reshape::call(target, &[batch, classes])?;
    let stops = ops::cumsum::call(&labels.try_eq_scalar(-1)?, 1, Some(ScalarType::Long))?;
    let active = stops.try_eq_scalar(0)?;
    let safe = ops::where_scalarother::call(&active, &labels, 0.into())?;
    let indicator = if let Some((_, mask)) = backward {
        torch_check!(
            mask.is_same_size(target)
                && mask.dtype() == input.dtype()
                && mask.device() == input.device(),
            "invalid is_target for multilabel_margin_loss"
        );
        if mask.numel() > 0 && !mask.is_meta() {
            let valid = ops::logical_and::call(&mask.try_ge_scalar(0)?, &mask.try_le_scalar(1)?)?;
            torch_check!(
                ops::all::call(&valid)?.try_item()?.to::<bool>()?,
                "is_target is out of range"
            );
        }
        ops::reshape::call(mask, &[batch, classes])?
    } else {
        let zeros = ops::zeros_like::call(&labels, None, None, None, None, None)?;
        let counts = ops::scatter_add::call(&zeros, 1, &safe, &active.try_to(ScalarType::Long)?)?;
        counts.try_gt_scalar(0)?.try_to(input.dtype())?
    };
    let excluded = indicator.try_eq_scalar(0)?;
    let scores = ops::gather::call(&x, 1, &safe, false)?;
    // Stop at the first -1 in each row. Repeated labels count repeatedly.
    let width = if batch == 0 || input.is_meta() {
        0
    } else {
        ops::max::call(&sum_rows(&active)?)?.try_item()?.to::<i64>()?
    };
    let mut total = ops::zeros_like::call(&x, None, None, None, None, None)?;
    for i in 0..width {
        let score = ops::narrow::call(&scores, 1, i, 1)?;
        let gap = score.try_neg()?.try_add_scalar(1)?.try_add(&x)?;
        let mask = ops::logical_and::call(&excluded, &ops::narrow::call(&active, 1, i, 1)?)?;
        let mask = ops::logical_and::call(&mask, &gap.try_gt_scalar(0)?)?;
        let term = if grad.is_some() {
            slopes(&mask.try_to(input.dtype())?, &ops::narrow::call(&safe, 1, i, 1)?)?
        } else {
            ops::where_scalarother::call(&mask, &gap, 0.into())?
        };
        total = total.try_add(&term)?;
    }
    let output = if let Some(g) = grad {
        ops::reshape::call(&total.try_mul(&g)?, &input.sizes())?
    } else {
        layout.finish(&sum_rows(&total)?)?
    };
    Ok((output, ops::reshape::call(&indicator, &target.sizes())?))
}

pub fn multilabel_margin_loss_forward(x: &Tensor, y: &Tensor, r: i64) -> Result<(Tensor, Tensor)> {
    multiple(x, y, r, None)
}
pub fn multilabel_margin_loss_forward_output(
    x: &Tensor,
    y: &Tensor,
    r: i64,
    out: &Tensor,
    mask: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (result, indicator) = multilabel_margin_loss_forward(x, y, r)?;
    Ok((write(out, result)?, write(mask, indicator)?))
}
pub fn multilabel_margin_loss(x: &Tensor, y: &Tensor, r: i64) -> Result<Tensor> {
    Ok(ops::multilabel_margin_loss_forward::call(x, y, r)?.0)
}
pub fn multilabel_margin_loss_out(x: &Tensor, y: &Tensor, r: i64, out: &Tensor) -> Result<Tensor> {
    write(out, multilabel_margin_loss(x, y, r)?)
}
pub fn multilabel_margin_loss_backward(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    mask: &Tensor,
) -> Result<Tensor> {
    Ok(multiple(x, y, r, Some((g, mask)))?.0)
}
pub fn multilabel_margin_loss_backward_grad_input(
    g: &Tensor,
    x: &Tensor,
    y: &Tensor,
    r: i64,
    mask: &Tensor,
    out: &Tensor,
) -> Result<Tensor> {
    write(out, multilabel_margin_loss_backward(g, x, y, r, mask)?)
}
