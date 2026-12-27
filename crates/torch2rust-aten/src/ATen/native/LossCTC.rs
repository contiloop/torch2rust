// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/LossCTC.cpp (missing: cuDNN and MIOpen)

//! Batched forward-backward recurrence from ATen/native/LossCTC.cpp.
//! Only validation results and the maximum target width synchronize with the host.

#![allow(clippy::too_many_arguments)]
use crate::{Reduction, Tensor, ops};
use torch2rust_c10::{Result, Scalar, ScalarType, torch_check, torch_error};

const NEG: f64 = f64::NEG_INFINITY;

fn range(x: &Tensor, n: i64) -> Result<Tensor> {
    ops::arange::call(n.into(), Some(ScalarType::Long), None, Some(x.device()), None)
}

fn lengths(x: &Tensor, t: &Tensor, name: &str, max: i64) -> Result<Tensor> {
    let batch = x.try_size(1)?;
    torch_check!(t.dtype().is_integral_type(false), "{name} must be integral");
    torch_check!(t.dim() <= 1 && t.numel() == batch, "{name} must be of size batch_size");
    let t = ops::reshape::call(&t.try_to(ScalarType::Long)?.try_to(x.device())?, &[batch, 1])?;
    let lo = ops::min::call(&t)?.try_item()?.to::<i64>()?;
    let hi = ops::max::call(&t)?.try_item()?.to::<i64>()?;
    torch_check!(lo >= 0, "Expected {name} to have value at least 0, but got value {lo}");
    torch_check!(hi <= max, "Expected {name} to have value at most {max}, but got value {hi}");
    Ok(t)
}

// Build [blank, label, blank, ...] for every sample. LossCTC.cpp indexes
// log_probs without checking get_target_prime. Check active labels here and
// replace every unused slot before any class-indexed read or scatter.
fn states(x: &Tensor, target: &Tensor, sizes: &Tensor, blank: i64) -> Result<Tensor> {
    let batch = x.try_size(1)?;
    let width = ops::max::call(sizes)?.try_item()?.to::<i64>()?;
    let count = width
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| torch_error!(Runtime, "CTC target width overflow"))?;
    torch_check!(
        batch.checked_mul(count).and_then(|n| n.checked_mul(x.sizes()[0])).is_some(),
        "CTC state size overflow"
    );
    let packed = target.dim() == 1;
    if packed {
        let total = ops::sum::call(sizes, None)?.try_item()?.to::<i64>()?;
        torch_check!(
            total == target.numel(),
            "Expected tensor to have size {total} at dimension 0, but got size {} for targets",
            target.numel()
        );
    }
    let blanks = ops::full::call(
        &[batch, 1],
        blank.into(),
        Some(ScalarType::Long),
        None,
        Some(x.device()),
        None,
    )?;
    if width == 0 {
        return Ok(blanks);
    }
    let pos = range(x, width)?;
    let active = ops::lt::call(&pos, sizes)?;
    let target = target.try_to(ScalarType::Long)?.try_to(x.device())?;
    let padded = if packed {
        let offsets = ops::cumsum::call(sizes, 0, None)?.try_sub(sizes)?;
        let indices = ops::where_scalarother::call(&active, &offsets.try_add(&pos)?, 0.into())?;
        let flat = ops::reshape::call(&indices, &[-1])?;
        ops::reshape::call(&ops::index_select::call(&target, 0, &flat)?, &[batch, width])?
    } else {
        ops::narrow::call(&target, 1, 0, width)?
    };
    let labels = ops::where_self::call(&active, &padded, &blanks)?;
    let lo = ops::min::call(&labels)?.try_item()?.to::<i64>()?;
    let hi = ops::max::call(&labels)?.try_item()?.to::<i64>()?;
    torch_check!(lo >= 0 && hi < x.try_size(2)?, "CTC target class out of range");
    let pairs =
        ops::stack::call(&[ops::expand::call(&blanks, &[batch, width], false)?, labels], 2)?;
    ops::cat::call(&[ops::reshape::call(&pairs, &[batch, count - 1])?, blanks], 1)
}

// Shift by one or two states without wrapping, including the single-state case.
fn shift(t: &Tensor, by: i64, fill: Scalar) -> Result<Tensor> {
    let left = by.max(0);
    let right = (-by).max(0);
    let padded = ops::constant_pad_nd::call(t, &[left, right], fill)?;
    ops::narrow::call(&padded, 1, right, t.try_size(1)?)
}

fn transition(row: &Tensor, skip: &Tensor, direction: i64) -> Result<Tensor> {
    let adjacent = shift(row, direction, NEG.into())?;
    let jump = shift(row, 2 * direction, NEG.into())?;
    let jump = ops::where_scalarother::call(skip, &jump, NEG.into())?;
    ops::logaddexp::call(&ops::logaddexp::call(row, &adjacent)?, &jump)
}

fn filled(mask: &Tensor, x: &Tensor) -> Result<Tensor> {
    let zeros = ops::zeros::call(&mask.sizes(), Some(x.dtype()), None, Some(x.device()), None)?;
    ops::where_scalarother::call(mask, &zeros, NEG.into())
}

struct Alignment {
    labels: Tensor,
    times: Tensor,
    terminal: Tensor,
    skip: Tensor,
}

fn alignment(
    x: &Tensor,
    targets: &Tensor,
    input_lengths: &Tensor,
    target_lengths: &Tensor,
    blank: i64,
) -> Result<Alignment> {
    torch_check!(x.dim() == 3 && x.numel() > 0, "log_probs must be a nonempty 3D tensor");
    torch_check!(
        matches!(x.dtype(), ScalarType::Float | ScalarType::Double),
        "CTC requires Float or Double log probabilities"
    );
    torch_check!((0..x.try_size(2)?).contains(&blank), "blank must be in label range");
    torch_check!(targets.dtype().is_integral_type(false), "targets must be integral");
    torch_check!(
        targets.dim() == 1 || (targets.dim() == 2 && targets.try_size(0)? == x.try_size(1)?),
        "targets must be concatenated or have one row per batch item"
    );
    let times = lengths(x, input_lengths, "input_lengths", x.try_size(0)?)?;
    let sizes = lengths(x, target_lengths, "target_lengths", targets.try_size(-1)?)?;
    let labels = states(x, targets, &sizes, blank)?;
    let positions = range(x, labels.try_size(1)?)?;
    let end = sizes.try_mul_scalar(2)?;
    let last = ops::eq::call(&positions, &end)?;
    let previous = ops::eq::call(&positions, &end.try_sub_scalar(1)?)?;
    let terminal = filled(&ops::logical_or::call(&last, &previous)?, x)?;
    let skip = ops::ne::call(&labels, &shift(&labels, 2, blank.into())?)?;
    Ok(Alignment { labels, times, terminal, skip })
}

pub fn forward_tensor(
    x: &Tensor,
    targets: &Tensor,
    input_lengths: &Tensor,
    target_lengths: &Tensor,
    blank: i64,
    _zero: bool,
) -> Result<(Tensor, Tensor)> {
    let Alignment { ref labels, ref times, terminal, skip } =
        alignment(x, targets, input_lengths, target_lengths, blank)?;
    let positions = range(x, labels.try_size(1)?)?;
    let start = ops::expand::call(&positions.try_eq_scalar(0)?, &labels.sizes(), false)?;
    let mut row = filled(&start, x)?;
    let mut history = Vec::new();
    for t in 0..x.try_size(0)? {
        let frame = ops::select::call(x, 0, t)?;
        let emission = ops::gather::call(&frame, 1, labels, false)?;
        let next = transition(&row, &skip, 1)?.try_add(&emission)?;
        row = ops::where_self::call(&times.try_gt_scalar(t)?, &next, &row)?;
        history.push(row.shallow_clone());
    }
    let loss = ops::logsumexp::call(&row.try_add(&terminal)?, &[1], false)?.try_neg()?;

    Ok((loss, ops::stack::call(&history, 1)?))
}

pub fn backward_tensor(
    grad: &Tensor,
    x: &Tensor,
    targets: &Tensor,
    input_lengths: &Tensor,
    target_lengths: &Tensor,
    loss: &Tensor,
    alpha: &Tensor,
    blank: i64,
    zero: bool,
) -> Result<Tensor> {
    let Alignment { ref labels, ref times, terminal, skip } =
        alignment(x, targets, input_lengths, target_lengths, blank)?;
    let batch = x.try_size(1)?;
    for t in [grad, loss, alpha] {
        torch_check!(
            t.device() == x.device() && t.dtype() == x.dtype(),
            "CTC gradient tensors must match log_probs dtype and device"
        );
    }
    torch_check!(
        grad.sizes()[..] == [batch] && loss.sizes()[..] == [batch],
        "invalid CTC gradient or likelihood size"
    );
    torch_check!(
        alpha.sizes()[..] == [batch, x.try_size(0)?, labels.try_size(1)?],
        "invalid CTC log_alpha size"
    );
    let mut beta = terminal;
    let skip = shift(&skip, -2, false.into())?;
    let loss = ops::unsqueeze::call(loss, 1)?;
    let grad = ops::unsqueeze::call(grad, 1)?;
    let impossible = loss.try_eq_scalar(f64::INFINITY)?;
    let mut rows = Vec::new();
    for t in (0..x.try_size(0)?).rev() {
        let active = times.try_gt_scalar(t)?;
        let frame = ops::select::call(x, 0, t)?;
        // beta excludes this frame. Sum posteriors for repeated labels and blanks.
        let posterior =
            ops::select::call(alpha, 1, t)?.try_add(&beta)?.try_add(&loss)?.try_exp()?;
        let zeros = ops::zeros_like::call(&frame, None, None, None, None, None)?;
        let mass = ops::scatter_add::call(&zeros, 1, labels, &posterior)?;
        let dx = frame.try_exp()?.try_sub(&mass)?.try_mul(&grad)?;
        let dx = ops::where_scalarself::call(&frame.try_eq_scalar(NEG)?, f64::NAN.into(), &dx)?;
        let invalid = if zero { 0.0 } else { f64::NAN };
        let dx = ops::where_scalarself::call(&impossible, invalid.into(), &dx)?;
        rows.push(ops::where_self::call(&active, &dx, &zeros)?);
        if t > 0 {
            let emission = ops::gather::call(&frame, 1, labels, false)?;
            let prev = transition(&beta.try_add(&emission)?, &skip, -1)?;
            beta = ops::where_self::call(&active, &prev, &beta)?;
        }
    }
    rows.reverse();

    ops::stack::call(&rows, 0)
}

fn vector(lengths: &[i64]) -> Result<Tensor> {
    Tensor::try_from_slice(lengths, [lengths.len() as i64])
}

pub fn forward(
    x: &Tensor,
    targets: &Tensor,
    times: &[i64],
    sizes: &[i64],
    blank: i64,
    zero: bool,
) -> Result<(Tensor, Tensor)> {
    if x.is_meta() {
        torch_check!(
            x.dim() == 3 && x.numel() > 0 && (0..x.try_size(2)?).contains(&blank),
            "invalid CTC input"
        );
        let batch = x.try_size(1)?;
        torch_check!(
            times.len() == batch as usize && sizes.len() == times.len(),
            "invalid CTC lengths"
        );
        let width = sizes.iter().copied().max().unwrap_or(0);
        let states = width
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| torch_error!(Runtime, "CTC state size overflow"))?;
        let empty = |shape: &[i64]| {
            ops::empty::call(shape, Some(x.dtype()), None, Some(x.device()), None, None)
        };
        return Ok((empty(&[batch])?, empty(&[batch, x.try_size(0)?, states])?));
    }
    forward_tensor(x, targets, &vector(times)?, &vector(sizes)?, blank, zero)
}

pub fn backward(
    grad: &Tensor,
    x: &Tensor,
    targets: &Tensor,
    times: &[i64],
    sizes: &[i64],
    loss: &Tensor,
    alpha: &Tensor,
    blank: i64,
    zero: bool,
) -> Result<Tensor> {
    backward_tensor(grad, x, targets, &vector(times)?, &vector(sizes)?, loss, alpha, blank, zero)
}

fn public(
    x: &Tensor,
    sizes: &Tensor,
    reduction: i64,
    zero: bool,
    call: impl FnOnce(&Tensor) -> Result<(Tensor, Tensor)>,
) -> Result<Tensor> {
    let single = x.dim() == 2;
    let x = if single { ops::unsqueeze::call(x, 1)? } else { x.shallow_clone() };
    let (mut loss, _) = call(&x)?;
    if zero {
        loss = ops::where_scalarself::call(&loss.try_eq_scalar(f64::INFINITY)?, 0.into(), &loss)?;
    }
    match Reduction::try_from(reduction)? {
        Reduction::None if single => ops::squeeze_dim::call(&loss, 0),
        Reduction::None => Ok(loss),
        Reduction::Sum => ops::sum::call(&loss, None),
        Reduction::Mean => {
            let sizes = sizes.try_to(x.device())?.try_to(ScalarType::Long)?;
            let denom = ops::clamp_min::call(&sizes, 1.into())?;
            ops::mean::call(&loss.try_div(&denom)?, None)
        }
    }
}

pub fn ctc_loss(
    x: &Tensor,
    targets: &Tensor,
    times: &Tensor,
    sizes: &Tensor,
    blank: i64,
    reduction: i64,
    zero: bool,
) -> Result<Tensor> {
    public(x, sizes, reduction, zero, |x| {
        ops::_ctc_loss_tensor::call(x, targets, times, sizes, blank, zero)
    })
}

pub fn ctc_loss_intlist(
    x: &Tensor,
    targets: &Tensor,
    times: &[i64],
    sizes: &[i64],
    blank: i64,
    reduction: i64,
    zero: bool,
) -> Result<Tensor> {
    public(x, &vector(sizes)?, reduction, zero, |x| {
        ops::_ctc_loss::call(x, targets, times, sizes, blank, zero)
    })
}
