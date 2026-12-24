// SPDX-License-Identifier: BSD-3-Clause

//! # Losses as modules
//!
//! The losses also exist as operators, such as t2r_cross_entropy_loss(). A module keeps the settings, and
//! t2r_module_to() moves its weights. t2r_module_free() frees them.

use crate::error::{returning, t2r_status};
use crate::get;
use crate::module::t2r_module;
use crate::tensor::t2r_tensor;
use crate::types::t2r_reduction;
use torch2rust::nn::{
    BCEWithLogitsLoss, BCEWithLogitsLossOpts, CrossEntropyLoss, CrossEntropyLossOpts, L1Loss,
    L1LossOpts, MSELoss, MSELossOpts, NLLLoss, NLLLossOpts, Reduction,
};

/// The loss of an output for a target.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_loss_forward(
    loss: *mut t2r_module,
    input: *const t2r_tensor,
    target: *const t2r_tensor,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let loss = get::required(loss, "loss")?.as_loss()?;
            let input = get::tensor(input, "input")?;
            loss.try_forward((input, get::tensor(target, "target")?))
        })
    }
}

/// The cross entropy between the classes that the input predicts and the target, which has the numbers of the
/// right classes or a probability for each class. `weight` says how much each class counts and can be NULL.
/// Python has -100 for `ignore_index`, a target that does not count, and 0 for `label_smoothing`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_cross_entropy_loss_new(
    weight: *const t2r_tensor,
    ignore_index: i64,
    reduction: t2r_reduction,
    label_smoothing: f64,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = CrossEntropyLossOpts {
                weight: get::optional_tensor(weight, "weight")?.cloned(),
                ignore_index,
                reduction: Reduction::try_from(reduction)?,
                label_smoothing,
            };
            Ok(t2r_module::loss(CrossEntropyLoss::new_opts(opts)))
        })
    }
}

/// The negative logarithm of the probability of the right class, for an input from t2r_log_softmax_new().
/// `weight` and `ignore_index` are those of t2r_cross_entropy_loss_new().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_nll_loss_new(
    weight: *const t2r_tensor,
    ignore_index: i64,
    reduction: t2r_reduction,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = NLLLossOpts {
                weight: get::optional_tensor(weight, "weight")?.cloned(),
                ignore_index,
                reduction: Reduction::try_from(reduction)?,
            };
            Ok(t2r_module::loss(NLLLoss::new_opts(opts)))
        })
    }
}

/// The square of the difference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_mse_loss_new(
    reduction: t2r_reduction,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = MSELossOpts { reduction: Reduction::try_from(reduction)? };
            Ok(t2r_module::loss(MSELoss::new_opts(opts)))
        })
    }
}

/// The absolute value of the difference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_l1_loss_new(
    reduction: t2r_reduction,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = L1LossOpts { reduction: Reduction::try_from(reduction)? };
            Ok(t2r_module::loss(L1Loss::new_opts(opts)))
        })
    }
}

/// The cross entropy of decisions between two classes. The target is the probability of the first one, and
/// the sigmoid of the input is what the model gives it. `weight` says how much each element counts, and
/// `pos_weight` how much more a target of 1 counts than one of 0. Both can be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_bce_with_logits_loss_new(
    weight: *const t2r_tensor,
    pos_weight: *const t2r_tensor,
    reduction: t2r_reduction,
    result: *mut *mut t2r_module,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let opts = BCEWithLogitsLossOpts {
                weight: get::optional_tensor(weight, "weight")?.cloned(),
                pos_weight: get::optional_tensor(pos_weight, "pos_weight")?.cloned(),
                reduction: Reduction::try_from(reduction)?,
            };
            Ok(t2r_module::loss(BCEWithLogitsLoss::new_opts(opts)))
        })
    }
}
