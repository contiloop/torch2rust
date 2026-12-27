// SPDX-License-Identifier: BSD-3-Clause

//! Batched forward-backward recurrence from ATen/native/LossCTC.cpp.
//! Only validation results and the maximum target width synchronize with the host.

use super::*;
pub use crate::CTCLossOpts;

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
    blank: i64,
    zero_infinity: bool,
}

impl Function for Alignment {
    fn forward(&self, ctx: &mut FunctionCtx, inputs: &VariableList) -> Result<VariableList> {
        let x = inputs[0].as_ref().unwrap();
        let labels = inputs[1].as_ref().unwrap();
        let times = inputs[2].as_ref().unwrap();
        let sizes = inputs[3].as_ref().unwrap();
        let positions = range(x, labels.try_size(1)?)?;
        let end = sizes.try_mul_scalar(2)?;
        let last = ops::eq::call(&positions, &end)?;
        let previous = ops::eq::call(&positions, &end.try_sub_scalar(1)?)?;
        let terminal = filled(&ops::logical_or::call(&last, &previous)?, x)?;
        let skip = ops::ne::call(labels, &shift(labels, 2, self.blank.into())?)?;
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
        let mut saved = inputs[..3].to_vec();
        saved.extend([
            Some(terminal),
            Some(skip),
            Some(loss.shallow_clone()),
            Some(ops::stack::call(&history, 0)?),
        ]);
        ctx.save_for_backward(saved);
        let value = if self.zero_infinity {
            ops::where_scalarself::call(&loss.try_eq_scalar(f64::INFINITY)?, 0.into(), &loss)?
        } else {
            loss
        };
        Ok(vec![Some(value)])
    }

    fn backward(&self, ctx: &FunctionCtx, grads: VariableList) -> Result<VariableList> {
        let saved = ctx.saved_tensors();
        let x = saved[0].as_ref().unwrap();
        let labels = saved[1].as_ref().unwrap();
        let times = saved[2].as_ref().unwrap();
        let mut beta = saved[3].as_ref().unwrap().shallow_clone();
        let skip = shift(saved[4].as_ref().unwrap(), -2, false.into())?;
        let loss = ops::unsqueeze::call(saved[5].as_ref().unwrap(), 1)?;
        let alpha = saved[6].as_ref().unwrap();
        let grad = ops::unsqueeze::call(grads[0].as_ref().unwrap(), 1)?;
        let impossible = loss.try_eq_scalar(f64::INFINITY)?;
        let mut rows = Vec::new();
        for t in (0..x.try_size(0)?).rev() {
            let active = times.try_gt_scalar(t)?;
            let frame = ops::select::call(x, 0, t)?;
            // beta excludes this frame. Sum posteriors for repeated labels and blanks.
            let posterior =
                ops::select::call(alpha, 0, t)?.try_add(&beta)?.try_add(&loss)?.try_exp()?;
            let zeros = ops::zeros_like::call(&frame, None, None, None, None, None)?;
            let mass = ops::scatter_add::call(&zeros, 1, labels, &posterior)?;
            let dx = frame.try_exp()?.try_sub(&mass)?.try_mul(&grad)?;
            let dx = ops::where_scalarself::call(&frame.try_eq_scalar(NEG)?, f64::NAN.into(), &dx)?;
            let invalid = if self.zero_infinity { 0.0 } else { f64::NAN };
            let dx = ops::where_scalarself::call(&impossible, invalid.into(), &dx)?;
            rows.push(ops::where_self::call(&active, &dx, &zeros)?);
            if t > 0 {
                let emission = ops::gather::call(&frame, 1, labels, false)?;
                let prev = transition(&beta.try_add(&emission)?, &skip, -1)?;
                beta = ops::where_self::call(&active, &prev, &beta)?;
            }
        }
        rows.reverse();
        Ok(vec![Some(ops::stack::call(&rows, 0)?), None, None, None])
    }
}

functions! {
    /// Connectionist temporal classification for time-major log probabilities.
    fn ctc_loss, try_ctc_loss, ctc_loss_opts, try_ctc_loss_opts(
        log_probs: &Tensor, targets: &Tensor, input_lengths: &Tensor, target_lengths: &Tensor;
        opts: CTCLossOpts
    ) {
        torch_check!(log_probs.numel() > 0, "log_probs tensor must not be empty");
        torch_check!(matches!(log_probs.dim(), 2 | 3), "log_probs must be 2D or 3D");
        torch_check!(matches!(log_probs.dtype(), ScalarType::Float | ScalarType::Double),
            "CTC requires floating point log probabilities of type Float or Double");
        let single = log_probs.dim() == 2;
        let x = if single { ops::unsqueeze::call(log_probs, 1)? } else { log_probs.shallow_clone() };
        let blank = opts.blank;
        torch_check!((0..x.try_size(2)?).contains(&blank), "blank must be in label range");
        torch_check!(targets.dtype().is_integral_type(false), "targets must be integral");
        torch_check!(targets.dim() == 1 || (targets.dim() == 2 && targets.try_size(0)? == x.try_size(1)?),
            "targets must be concatenated or have one row per batch item");
        let times = lengths(&x, input_lengths, "input_lengths", x.try_size(0)?)?;
        let sizes = lengths(&x, target_lengths, "target_lengths", targets.try_size(-1)?)?;
        let labels = states(&x, targets, &sizes, blank)?;
        let alignment = Alignment { blank, zero_infinity: opts.zero_infinity };
        let inputs = vec![Some(x), Some(labels), Some(times), Some(sizes.shallow_clone())];
        let loss = try_apply(std::sync::Arc::new(alignment), inputs)?.remove(0).unwrap();
        match opts.reduction {
            Reduction::None if single => ops::squeeze_dim::call(&loss, 0),
            Reduction::None => Ok(loss),
            Reduction::Sum => ops::sum::call(&loss, None),
            Reduction::Mean => {
                let denom = ops::clamp_min::call(&ops::squeeze_dim::call(&sizes, 1)?, 1.into())?;
                ops::mean::call(&loss.try_div(&denom)?, None)
            }
        }
    }
}
