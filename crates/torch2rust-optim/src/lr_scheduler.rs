// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  torch/optim/lr_scheduler.py

//! Learning rate schedulers.
//!
//! Corresponds to `torch.optim.lr_scheduler` in PyTorch. In Rust, each scheduler keeps its own
//! state and takes `&mut optimizer` in [`LRScheduler::step`] (or [`ReduceLROnPlateau::step`]) so
//! that programs can call `optimizer.step()` and `scheduler.step(&mut optimizer)` without borrow
//! conflicts.

use crate::optimizer::OptimAccess;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use torch2rust_aten::{Dict, IValue};
use torch2rust_c10::{Result, torch_check_value, torch_error, torch_warn};

/// Explanation shared by the native scheduler and the Python KeyError.
pub fn missing_initial_lr(i: usize) -> String {
    format!(
        "param 'initial_lr' is not specified in param_groups[{i}] when resuming \
         scheduler with last_epoch >= 0.\n\
         This typically happens when:\n\
         1. You're trying to resume training from a checkpoint but haven't properly loaded the optimizer state\n\
         2. You're using last_epoch >= 0 for a fresh training run (not recommended)"
    )
}

/// Deprecation warning emitted when `epoch` is passed to `scheduler.step(epoch)`.
pub const EPOCH_DEPRECATION_WARNING: &str = "The epoch parameter in `scheduler.step()` was not necessary and is being \
     deprecated where possible. Please use `scheduler.step()` to step the \
     scheduler. During the deprecation, if epoch is different from None, the \
     closed form is used instead of the new chainable form, where available. \
     Please open an issue if you are unable to replicate your use case: \
     https://github.com/pytorch/pytorch/issues/new/choose.";

/// Emits PyTorch's warning when `lr_scheduler.step()` is called before `optimizer.step()`.
pub fn warn_step_before_opt() {
    torch_warn!(
        "Detected call of `lr_scheduler.step()` before `optimizer.step()`. \
         In PyTorch 1.1.0 and later, you should call them in the opposite order: \
         `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this \
         will result in PyTorch skipping the first value of the learning rate schedule. \
         See more details at \
         https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate"
    );
}

/// Emits PyTorch's warning when `optimizer.step()` was overridden after scheduler initialization.
pub fn warn_overridden_step() {
    torch_warn!(
        "Seems like `optimizer.step()` has been overridden after learning rate scheduler \
         initialization. Please, make sure to call `optimizer.step()` before \
         `lr_scheduler.step()`. See more details at \
         https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate"
    );
}

/// Emits PyTorch's warning when `epoch` is passed to `scheduler.step(epoch)`.
pub fn warn_epoch_deprecation() {
    torch_warn!("{EPOCH_DEPRECATION_WARNING}");
}

/// Emits PyTorch's warning when `get_lr()` is called outside of `step()`.
pub fn warn_get_lr_called_within_step() {
    torch_warn!(
        "To get the last learning rate computed by the scheduler, \
         please use `get_last_lr()`."
    );
}

/// Pure learning-rate formulas and validations shared with the Python bindings.
pub mod formulas {
    use super::*;

    pub fn validate_constant_factor(factor: f64) -> Result<()> {
        torch_check_value!(
            (0.0..=1.0).contains(&factor),
            "Constant multiplicative factor expected to be between 0 and 1."
        );
        Ok(())
    }

    pub fn validate_linear_factors(start_factor: f64, end_factor: f64) -> Result<()> {
        torch_check_value!(
            start_factor > 0.0 && start_factor <= 1.0,
            "Starting multiplicative factor expected to be greater than 0 and less or equal to 1."
        );
        torch_check_value!(
            (0.0..=1.0).contains(&end_factor),
            "Ending multiplicative factor expected to be between 0 and 1."
        );
        Ok(())
    }

    pub fn validate_warm_restarts(t_0: i64, t_mult: i64) -> Result<()> {
        torch_check_value!(t_0 > 0, "Expected positive integer T_0, but got {t_0}");
        torch_check_value!(t_mult >= 1, "Expected integer T_mult >= 1, but got {t_mult}");
        Ok(())
    }

    pub fn validate_plateau(factor: f64, mode: &str, threshold_mode: &str) -> Result<()> {
        torch_check_value!(factor < 1.0, "Factor should be < 1.0.");
        torch_check_value!(mode == "min" || mode == "max", "mode {mode} is unknown!");
        torch_check_value!(
            threshold_mode == "rel" || threshold_mode == "abs",
            "threshold mode {threshold_mode} is unknown!"
        );
        Ok(())
    }

    pub fn step_lr_get_lr(lrs: &[f64], last_epoch: i64, step_size: i64, gamma: f64) -> Vec<f64> {
        if last_epoch == 0 || last_epoch.rem_euclid(step_size) != 0 {
            lrs.to_vec()
        } else {
            lrs.iter().map(|&lr| lr * gamma).collect()
        }
    }

    pub fn step_lr_closed_form(
        base_lrs: &[f64],
        last_epoch: i64,
        step_size: i64,
        gamma: f64,
    ) -> Vec<f64> {
        let exp = last_epoch.div_euclid(step_size) as f64;
        let factor = gamma.powf(exp);
        base_lrs.iter().map(|&lr| lr * factor).collect()
    }

    pub fn multi_step_lr_get_lr(
        lrs: &[f64],
        last_epoch: i64,
        milestones: &BTreeMap<i64, i64>,
        gamma: f64,
    ) -> Vec<f64> {
        match milestones.get(&last_epoch) {
            Some(&count) => {
                let factor = gamma.powf(count as f64);
                lrs.iter().map(|&lr| lr * factor).collect()
            }
            None => lrs.to_vec(),
        }
    }

    pub fn multi_step_lr_closed_form(
        base_lrs: &[f64],
        last_epoch: i64,
        milestones: &BTreeMap<i64, i64>,
        gamma: f64,
    ) -> Vec<f64> {
        let count: i64 = milestones.range(..=last_epoch).map(|(_, &c)| c).sum();
        let factor = gamma.powf(count as f64);
        base_lrs.iter().map(|&lr| lr * factor).collect()
    }

    pub fn constant_lr_get_lr(
        lrs: &[f64],
        last_epoch: i64,
        factor: f64,
        total_iters: i64,
    ) -> Vec<f64> {
        if last_epoch == 0 {
            lrs.iter().map(|&lr| lr * factor).collect()
        } else if last_epoch != total_iters {
            lrs.to_vec()
        } else {
            lrs.iter().map(|&lr| lr * (1.0 / factor)).collect()
        }
    }

    pub fn constant_lr_closed_form(
        base_lrs: &[f64],
        last_epoch: i64,
        factor: f64,
        total_iters: i64,
    ) -> Vec<f64> {
        let scale = factor + if last_epoch >= total_iters { 1.0 - factor } else { 0.0 };
        base_lrs.iter().map(|&lr| lr * scale).collect()
    }

    pub fn linear_lr_get_lr(
        lrs: &[f64],
        last_epoch: i64,
        is_initial: bool,
        start_factor: f64,
        end_factor: f64,
        total_iters: i64,
    ) -> Vec<f64> {
        if last_epoch == 0 {
            return lrs.iter().map(|&lr| lr * start_factor).collect();
        }
        if is_initial || last_epoch > total_iters {
            return lrs.to_vec();
        }
        let mult = 1.0
            + (end_factor - start_factor)
                / (total_iters as f64 * start_factor
                    + (last_epoch - 1) as f64 * (end_factor - start_factor));
        lrs.iter().map(|&lr| lr * mult).collect()
    }

    pub fn linear_lr_closed_form(
        base_lrs: &[f64],
        last_epoch: i64,
        start_factor: f64,
        end_factor: f64,
        total_iters: i64,
    ) -> Vec<f64> {
        let scale = start_factor
            + (end_factor - start_factor) * (last_epoch.min(total_iters) as f64)
                / total_iters as f64;
        base_lrs.iter().map(|&lr| lr * scale).collect()
    }

    pub fn exponential_lr_get_lr(lrs: &[f64], is_initial: bool, gamma: f64) -> Vec<f64> {
        if is_initial { lrs.to_vec() } else { lrs.iter().map(|&lr| lr * gamma).collect() }
    }

    pub fn exponential_lr_closed_form(base_lrs: &[f64], last_epoch: i64, gamma: f64) -> Vec<f64> {
        let scale = gamma.powf(last_epoch as f64);
        base_lrs.iter().map(|&lr| lr * scale).collect()
    }

    pub fn polynomial_lr_get_lr(
        lrs: &[f64],
        last_epoch: i64,
        is_initial: bool,
        total_iters: i64,
        power: f64,
    ) -> Vec<f64> {
        if is_initial || last_epoch > total_iters {
            return lrs.to_vec();
        }
        let decay_factor = ((1.0 - last_epoch as f64 / total_iters as f64)
            / (1.0 - (last_epoch - 1) as f64 / total_iters as f64))
            .powf(power);
        lrs.iter().map(|&lr| lr * decay_factor).collect()
    }

    pub fn polynomial_lr_closed_form(
        base_lrs: &[f64],
        last_epoch: i64,
        total_iters: i64,
        power: f64,
    ) -> Vec<f64> {
        let scale = (1.0 - (last_epoch.min(total_iters) as f64) / total_iters as f64).powf(power);
        base_lrs.iter().map(|&lr| lr * scale).collect()
    }

    pub fn cosine_annealing_lr_get_lr(
        base_lrs: &[f64],
        lrs: &[f64],
        last_epoch: i64,
        step_count: i64,
        is_initial: bool,
        t_max: i64,
        eta_min: f64,
    ) -> Vec<f64> {
        if is_initial {
            return lrs.to_vec();
        }
        if step_count == 1 && last_epoch > 0 {
            let factor = (1.0 + (last_epoch as f64 * PI / t_max as f64).cos()) / 2.0;
            return base_lrs.iter().map(|&b| eta_min + (b - eta_min) * factor).collect();
        }
        if (last_epoch - 1 - t_max).rem_euclid(2 * t_max) == 0 {
            let factor = (1.0 - (PI / t_max as f64).cos()) / 2.0;
            return base_lrs.iter().zip(lrs).map(|(&b, &lr)| lr + (b - eta_min) * factor).collect();
        }
        let ratio = (1.0 + (PI * last_epoch as f64 / t_max as f64).cos())
            / (1.0 + (PI * (last_epoch - 1) as f64 / t_max as f64).cos());
        lrs.iter().map(|&lr| ratio * (lr - eta_min) + eta_min).collect()
    }

    pub fn cosine_annealing_lr_closed_form(
        base_lrs: &[f64],
        last_epoch: i64,
        t_max: i64,
        eta_min: f64,
    ) -> Vec<f64> {
        let factor = (1.0 + (PI * last_epoch as f64 / t_max as f64).cos()) / 2.0;
        base_lrs.iter().map(|&b| eta_min + (b - eta_min) * factor).collect()
    }

    pub fn cosine_warm_restarts_get_lr(
        base_lrs: &[f64],
        t_cur: f64,
        t_i: i64,
        eta_min: f64,
    ) -> Vec<f64> {
        let factor = (1.0 + (PI * t_cur / t_i as f64).cos()) / 2.0;
        base_lrs.iter().map(|&b| eta_min + (b - eta_min) * factor).collect()
    }

    pub fn cosine_warm_restarts_advance(
        epoch: Option<f64>,
        last_epoch: &mut i64,
        t_0: i64,
        t_mult: i64,
        t_i: &mut i64,
        t_cur: &mut f64,
    ) -> Result<()> {
        let epoch = if epoch.is_none() && *last_epoch < 0 { Some(0.0) } else { epoch };
        let new_epoch = match epoch {
            None => {
                let next = (*last_epoch + 1) as f64;
                *t_cur += 1.0;
                if *t_cur >= *t_i as f64 {
                    *t_cur %= *t_i as f64;
                    *t_i *= t_mult;
                }
                next
            }
            Some(e) => {
                torch_check_value!(e >= 0.0, "Expected non-negative epoch, but got {e}");
                if e >= t_0 as f64 {
                    if t_mult == 1 {
                        *t_cur = e % t_0 as f64;
                    } else {
                        let n = ((e / t_0 as f64 * (t_mult - 1) as f64 + 1.0).log(t_mult as f64))
                            as i64;
                        *t_cur = e - t_0 as f64 * ((t_mult as f64).powi(n as i32) - 1.0)
                            / (t_mult - 1) as f64;
                        *t_i = t_0 * t_mult.pow(n as u32);
                    }
                } else {
                    *t_i = t_0;
                    *t_cur = e;
                }
                e
            }
        };
        *last_epoch = new_epoch.floor() as i64;
        Ok(())
    }

    pub fn cyclic_lr_scale_factor(last_epoch: i64, total_size: f64, step_ratio: f64) -> (f64, f64) {
        let cycle = (1.0 + last_epoch as f64 / total_size).floor();
        let x = 1.0 + last_epoch as f64 / total_size - cycle;
        let scale_factor =
            if x <= step_ratio { x / step_ratio } else { (x - 1.0) / (step_ratio - 1.0) };
        (cycle, scale_factor)
    }

    pub fn annealing_cos(start: f64, end: f64, pct: f64) -> f64 {
        let cos_out = (PI * pct).cos() + 1.0;
        end + (start - end) / 2.0 * cos_out
    }

    pub fn annealing_linear(start: f64, end: f64, pct: f64) -> f64 {
        (end - start) * pct + start
    }

    pub fn plateau_is_better(
        a: f64,
        best: f64,
        mode: &str,
        threshold: f64,
        threshold_mode: &str,
    ) -> bool {
        match (mode, threshold_mode) {
            ("min", "rel") => a < best * (1.0 - threshold),
            ("min", "abs") => a < best - threshold,
            ("max", "rel") => a > best * (1.0 + threshold),
            _ => a > best + threshold,
        }
    }
}

/// Scalar or per-group parameter value (for `base_lr`, `max_lr`, `min_lr`, `swa_lr`, etc.).
#[derive(Debug, Clone)]
pub enum PerGroup {
    Scalar(f64),
    List(Vec<f64>),
}

impl From<f64> for PerGroup {
    fn from(v: f64) -> Self {
        PerGroup::Scalar(v)
    }
}

impl From<Vec<f64>> for PerGroup {
    fn from(v: Vec<f64>) -> Self {
        PerGroup::List(v)
    }
}

impl<const N: usize> From<[f64; N]> for PerGroup {
    fn from(v: [f64; N]) -> Self {
        PerGroup::List(v.into())
    }
}

pub(crate) fn format_param(name: &str, num_groups: usize, param: PerGroup) -> Result<Vec<f64>> {
    match param {
        PerGroup::Scalar(v) => Ok(vec![v; num_groups]),
        PerGroup::List(vs) => {
            torch_check_value!(
                vs.len() == num_groups,
                "{name} must have the same length as optimizer.param_groups. \
                 {name} has {} values, param_groups has {num_groups}.",
                vs.len()
            );
            Ok(vs)
        }
    }
}

/// Common interface for learning rate schedulers.
pub trait LRScheduler: Send + Sync {
    /// Steps the scheduler and updates `optimizer`'s learning rates (and momentum where applicable).
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()>;

    /// Like [`LRScheduler::try_step`], panicking on error.
    #[track_caller]
    fn step(&mut self, optimizer: &mut dyn OptimAccess) {
        self.try_step(optimizer).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Steps with an explicit epoch (deprecated in PyTorch, uses closed-form where available).
    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        match epoch {
            None => self.try_step(optimizer),
            Some(_) => {
                warn_epoch_deprecation();
                self.try_step(optimizer)
            }
        }
    }

    /// Updates learning rates directly for `epoch` without emitting the deprecation warning
    /// (used internally by [`SequentialLR`]).
    #[doc(hidden)]
    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        self.try_step_epoch(optimizer, epoch)
    }

    /// Undoes the initial step (used internally by [`SequentialLR`]).
    #[doc(hidden)]
    fn undo_initial_step(&mut self);

    /// Performs the initial step (used internally by [`SequentialLR`]).
    #[doc(hidden)]
    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()>;

    /// The most recent learning rates computed by this scheduler.
    fn get_last_lr(&self) -> &[f64];

    /// The index of the last epoch.
    fn last_epoch(&self) -> i64;

    /// Returns the state of the scheduler as a [`Dict`].
    fn state_dict(&self) -> Dict;

    /// Loads the state of the scheduler from a [`Dict`].
    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()>;

    /// Like [`LRScheduler::try_load_state_dict`], panicking on error.
    #[track_caller]
    fn load_state_dict(&mut self, state_dict: &Dict) {
        self.try_load_state_dict(state_dict).unwrap_or_else(|e| panic!("{e}"));
    }
}

/// Shared bookkeeping for standard `LRScheduler` subclasses.
#[derive(Debug, Clone)]
pub(crate) struct BaseScheduler {
    pub base_lrs: Vec<f64>,
    pub last_epoch: i64,
    pub step_count: i64,
    pub last_lr: Vec<f64>,
    pub is_initial: bool,
}

impl BaseScheduler {
    pub fn init(optimizer: &mut dyn OptimAccess, last_epoch: i64) -> Result<Self> {
        let n = optimizer.num_groups();
        let lrs = optimizer.lrs();
        if last_epoch == -1 {
            for (i, &lr) in lrs.iter().enumerate() {
                if optimizer.group_extra(i, "initial_lr").is_none() {
                    optimizer.set_group_extra(i, "initial_lr", lr.into());
                }
            }
        } else {
            for i in 0..n {
                if optimizer.group_extra(i, "initial_lr").is_none() {
                    return Err(torch_error!(Key, "{}", missing_initial_lr(i)));
                }
            }
        }
        let mut base_lrs = Vec::with_capacity(n);
        for i in 0..n {
            base_lrs.push(optimizer.group_extra(i, "initial_lr").unwrap().try_to_double()?);
        }
        optimizer.reset_opt_called();
        Ok(BaseScheduler { base_lrs, last_epoch, step_count: 0, last_lr: lrs, is_initial: false })
    }

    pub fn run_initial_step(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        compute: impl FnMut(&mut Self, &mut dyn OptimAccess, bool) -> Result<Vec<f64>>,
    ) -> Result<()> {
        self.step_count = 0;
        self.is_initial = true;
        let res = self.run_step(optimizer, None, compute);
        self.is_initial = false;
        res
    }

    pub fn run_step(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
        compute: impl FnMut(&mut Self, &mut dyn OptimAccess, bool) -> Result<Vec<f64>>,
    ) -> Result<()> {
        if self.step_count == 1 && !optimizer.opt_called() {
            warn_step_before_opt();
        }
        self.step_count += 1;
        if epoch.is_some() {
            warn_epoch_deprecation();
        }
        self.run_update_lr(optimizer, epoch, compute)
    }

    pub fn run_update_lr(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
        mut compute: impl FnMut(&mut Self, &mut dyn OptimAccess, bool) -> Result<Vec<f64>>,
    ) -> Result<()> {
        let closed_form = match epoch {
            None => {
                self.last_epoch += 1;
                false
            }
            Some(e) => {
                self.last_epoch = e;
                true
            }
        };
        let values = compute(self, optimizer, closed_form)?;
        optimizer.set_lrs(&values)?;
        self.last_lr = optimizer.lrs();
        Ok(())
    }

    pub fn to_dict(&self) -> Dict {
        Dict::from([
            ("base_lrs", IValue::List(self.base_lrs.iter().copied().map(IValue::from).collect())),
            ("last_epoch", IValue::Int(self.last_epoch)),
            ("_step_count", IValue::Int(self.step_count)),
            ("_last_lr", IValue::List(self.last_lr.iter().copied().map(IValue::from).collect())),
        ])
    }

    pub fn load_from_dict(&mut self, state_dict: &Dict) -> Result<()> {
        if let Some(v) = state_dict.get("base_lrs") {
            self.base_lrs =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        if let Some(v) = state_dict.get("last_epoch") {
            self.last_epoch = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("_step_count") {
            self.step_count = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("_last_lr") {
            self.last_lr =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// LambdaLR
// ---------------------------------------------------------------------------

type LrLambda = Box<dyn Fn(i64) -> f64 + Send + Sync>;

/// Sets the learning rate of each parameter group to `initial_lr * lr_lambda(epoch)`.
pub struct LambdaLR {
    base: BaseScheduler,
    lr_lambdas: Vec<LrLambda>,
}

impl LambdaLR {
    #[track_caller]
    pub fn new(
        optimizer: &mut dyn OptimAccess,
        lr_lambda: impl Fn(i64) -> f64 + Send + Sync + Clone + 'static,
    ) -> Self {
        Self::try_new(optimizer, lr_lambda, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        lr_lambda: impl Fn(i64) -> f64 + Send + Sync + Clone + 'static,
        last_epoch: i64,
    ) -> Result<Self> {
        let lambdas: Vec<LrLambda> =
            (0..optimizer.num_groups()).map(|_| Box::new(lr_lambda.clone()) as LrLambda).collect();
        Self::try_new_per_group(optimizer, lambdas, last_epoch)
    }

    pub fn try_new_per_group(
        optimizer: &mut dyn OptimAccess,
        lr_lambdas: Vec<LrLambda>,
        last_epoch: i64,
    ) -> Result<Self> {
        torch_check_value!(
            lr_lambdas.len() == optimizer.num_groups(),
            "Expected {} lr_lambdas, but got {}",
            optimizer.num_groups(),
            lr_lambdas.len()
        );
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = LambdaLR { base, lr_lambdas };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }

    fn compute(&self, base: &BaseScheduler) -> Vec<f64> {
        self.lr_lambdas
            .iter()
            .zip(&base.base_lrs)
            .map(|(f, &base_lr)| base_lr * f(base.last_epoch))
            .collect()
    }
}

impl LRScheduler for LambdaLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let lr_lambdas = &self.lr_lambdas;
        self.base.run_step(optimizer, None, |b, _, _| {
            Ok(lr_lambdas.iter().zip(&b.base_lrs).map(|(f, &lr)| lr * f(b.last_epoch)).collect())
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let lr_lambdas = &self.lr_lambdas;
        self.base.run_step(optimizer, epoch, |b, _, _| {
            Ok(lr_lambdas.iter().zip(&b.base_lrs).map(|(f, &lr)| lr * f(b.last_epoch)).collect())
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let lr_lambdas = &self.lr_lambdas;
        self.base.run_update_lr(optimizer, epoch, |b, _, _| {
            Ok(lr_lambdas.iter().zip(&b.base_lrs).map(|(f, &lr)| lr * f(b.last_epoch)).collect())
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let mut base = self.base.clone();
        base.run_initial_step(optimizer, |b, _, _| Ok(self.compute(b)))?;
        self.base = base;
        Ok(())
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("lr_lambdas", IValue::List(vec![IValue::None; self.lr_lambdas.len()]));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)
    }
}

// ---------------------------------------------------------------------------
// MultiplicativeLR
// ---------------------------------------------------------------------------

/// Multiplies the learning rate of each parameter group by `lr_lambda(epoch)` at each step.
pub struct MultiplicativeLR {
    base: BaseScheduler,
    lr_lambdas: Vec<LrLambda>,
}

impl MultiplicativeLR {
    #[track_caller]
    pub fn new(
        optimizer: &mut dyn OptimAccess,
        lr_lambda: impl Fn(i64) -> f64 + Send + Sync + Clone + 'static,
    ) -> Self {
        Self::try_new(optimizer, lr_lambda, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        lr_lambda: impl Fn(i64) -> f64 + Send + Sync + Clone + 'static,
        last_epoch: i64,
    ) -> Result<Self> {
        let lambdas: Vec<LrLambda> =
            (0..optimizer.num_groups()).map(|_| Box::new(lr_lambda.clone()) as LrLambda).collect();
        Self::try_new_per_group(optimizer, lambdas, last_epoch)
    }

    pub fn try_new_per_group(
        optimizer: &mut dyn OptimAccess,
        lr_lambdas: Vec<LrLambda>,
        last_epoch: i64,
    ) -> Result<Self> {
        torch_check_value!(
            lr_lambdas.len() == optimizer.num_groups(),
            "Expected {} lr_lambdas, but got {}",
            optimizer.num_groups(),
            lr_lambdas.len()
        );
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = MultiplicativeLR { base, lr_lambdas };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }
}

impl LRScheduler for MultiplicativeLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let lr_lambdas = &self.lr_lambdas;
        self.base.run_step(optimizer, None, |b, opt, _| {
            if b.is_initial {
                Ok(opt.lrs())
            } else {
                Ok(lr_lambdas.iter().zip(opt.lrs()).map(|(f, lr)| lr * f(b.last_epoch)).collect())
            }
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let lr_lambdas = &self.lr_lambdas;
        self.base.run_step(optimizer, epoch, |b, opt, _| {
            if b.is_initial {
                Ok(opt.lrs())
            } else {
                Ok(lr_lambdas.iter().zip(opt.lrs()).map(|(f, lr)| lr * f(b.last_epoch)).collect())
            }
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let lr_lambdas = &self.lr_lambdas;
        self.base.run_update_lr(optimizer, epoch, |b, opt, _| {
            if b.is_initial {
                Ok(opt.lrs())
            } else {
                Ok(lr_lambdas.iter().zip(opt.lrs()).map(|(f, lr)| lr * f(b.last_epoch)).collect())
            }
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let lr_lambdas = &self.lr_lambdas;
        self.base.run_initial_step(optimizer, |b, opt, _| {
            if b.is_initial {
                Ok(opt.lrs())
            } else {
                Ok(lr_lambdas.iter().zip(opt.lrs()).map(|(f, lr)| lr * f(b.last_epoch)).collect())
            }
        })
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("lr_lambdas", IValue::List(vec![IValue::None; self.lr_lambdas.len()]));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)
    }
}

// ---------------------------------------------------------------------------
// StepLR
// ---------------------------------------------------------------------------

/// Decays the learning rate of each parameter group by `gamma` every `step_size` epochs.
#[derive(Debug, Clone)]
pub struct StepLR {
    base: BaseScheduler,
    pub step_size: i64,
    pub gamma: f64,
}

impl StepLR {
    #[track_caller]
    pub fn new(optimizer: &mut dyn OptimAccess, step_size: i64, gamma: f64) -> Self {
        Self::try_new(optimizer, step_size, gamma, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        step_size: i64,
        gamma: f64,
        last_epoch: i64,
    ) -> Result<Self> {
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = StepLR { base, step_size, gamma };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }
}

impl LRScheduler for StepLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (step_size, gamma) = (self.step_size, self.gamma);
        self.base.run_step(optimizer, None, |b, opt, closed| {
            torch_check_value!(
                step_size != 0 || (b.last_epoch == 0 && !closed),
                "division by zero"
            );
            Ok(if closed {
                formulas::step_lr_closed_form(&b.base_lrs, b.last_epoch, step_size, gamma)
            } else {
                formulas::step_lr_get_lr(&opt.lrs(), b.last_epoch, step_size, gamma)
            })
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let (step_size, gamma) = (self.step_size, self.gamma);
        self.base.run_step(optimizer, epoch, |b, opt, closed| {
            torch_check_value!(
                step_size != 0 || (b.last_epoch == 0 && !closed),
                "division by zero"
            );
            Ok(if closed {
                formulas::step_lr_closed_form(&b.base_lrs, b.last_epoch, step_size, gamma)
            } else {
                formulas::step_lr_get_lr(&opt.lrs(), b.last_epoch, step_size, gamma)
            })
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let (step_size, gamma) = (self.step_size, self.gamma);
        self.base.run_update_lr(optimizer, epoch, |b, opt, closed| {
            torch_check_value!(
                step_size != 0 || (b.last_epoch == 0 && !closed),
                "division by zero"
            );
            Ok(if closed {
                formulas::step_lr_closed_form(&b.base_lrs, b.last_epoch, step_size, gamma)
            } else {
                formulas::step_lr_get_lr(&opt.lrs(), b.last_epoch, step_size, gamma)
            })
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (step_size, gamma) = (self.step_size, self.gamma);
        self.base.run_initial_step(optimizer, |b, opt, _| {
            torch_check_value!(step_size != 0 || b.last_epoch == 0, "division by zero");
            Ok(formulas::step_lr_get_lr(&opt.lrs(), b.last_epoch, step_size, gamma))
        })
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("step_size", IValue::Int(self.step_size));
        d.insert("gamma", IValue::Double(self.gamma));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("step_size") {
            self.step_size = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("gamma") {
            self.gamma = v.try_to_double()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// MultiStepLR
// ---------------------------------------------------------------------------

/// Decays the learning rate by `gamma` once the epoch reaches one of `milestones`.
#[derive(Debug, Clone)]
pub struct MultiStepLR {
    base: BaseScheduler,
    pub milestones: BTreeMap<i64, i64>,
    pub gamma: f64,
}

impl MultiStepLR {
    #[track_caller]
    pub fn new(
        optimizer: &mut dyn OptimAccess,
        milestones: impl IntoIterator<Item = i64>,
        gamma: f64,
    ) -> Self {
        Self::try_new(optimizer, milestones, gamma, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        milestones: impl IntoIterator<Item = i64>,
        gamma: f64,
        last_epoch: i64,
    ) -> Result<Self> {
        let mut counts = BTreeMap::new();
        for m in milestones {
            *counts.entry(m).or_insert(0) += 1;
        }
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = MultiStepLR { base, milestones: counts, gamma };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }
}

impl LRScheduler for MultiStepLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let milestones = &self.milestones;
        let gamma = self.gamma;
        self.base.run_step(optimizer, None, |b, opt, closed| {
            Ok(if closed {
                formulas::multi_step_lr_closed_form(&b.base_lrs, b.last_epoch, milestones, gamma)
            } else {
                formulas::multi_step_lr_get_lr(&opt.lrs(), b.last_epoch, milestones, gamma)
            })
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let milestones = &self.milestones;
        let gamma = self.gamma;
        self.base.run_step(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::multi_step_lr_closed_form(&b.base_lrs, b.last_epoch, milestones, gamma)
            } else {
                formulas::multi_step_lr_get_lr(&opt.lrs(), b.last_epoch, milestones, gamma)
            })
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let milestones = &self.milestones;
        let gamma = self.gamma;
        self.base.run_update_lr(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::multi_step_lr_closed_form(&b.base_lrs, b.last_epoch, milestones, gamma)
            } else {
                formulas::multi_step_lr_get_lr(&opt.lrs(), b.last_epoch, milestones, gamma)
            })
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let milestones = &self.milestones;
        let gamma = self.gamma;
        self.base.run_initial_step(optimizer, |b, opt, _| {
            Ok(formulas::multi_step_lr_get_lr(&opt.lrs(), b.last_epoch, milestones, gamma))
        })
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        let mut m = Dict::new();
        for (&k, &v) in &self.milestones {
            m.insert(k, IValue::Int(v));
        }
        m.set_counter(true);
        d.insert("milestones", IValue::from(m));
        d.insert("gamma", IValue::Double(self.gamma));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("milestones") {
            let dict = v.try_to_dict()?;
            let mut counts = BTreeMap::new();
            for (k, val) in dict.iter() {
                let milestone = match k {
                    torch2rust_aten::DictKey::Int(i) => *i,
                    other => {
                        return Err(torch_error!(
                            Type,
                            "expected integer milestone, got {other:?}"
                        ));
                    }
                };
                counts.insert(milestone, val.try_to_int()?);
            }
            self.milestones = counts;
        }
        if let Some(v) = state_dict.get("gamma") {
            self.gamma = v.try_to_double()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ConstantLR
// ---------------------------------------------------------------------------

/// Multiplies the learning rate by `factor` for the first `total_iters` steps.
#[derive(Debug, Clone)]
pub struct ConstantLR {
    base: BaseScheduler,
    pub factor: f64,
    pub total_iters: i64,
}

impl ConstantLR {
    #[track_caller]
    pub fn new(optimizer: &mut dyn OptimAccess, factor: f64, total_iters: i64) -> Self {
        Self::try_new(optimizer, factor, total_iters, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        factor: f64,
        total_iters: i64,
        last_epoch: i64,
    ) -> Result<Self> {
        formulas::validate_constant_factor(factor)?;
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = ConstantLR { base, factor, total_iters };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }
}

impl LRScheduler for ConstantLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (factor, total_iters) = (self.factor, self.total_iters);
        self.base.run_step(optimizer, None, |b, opt, closed| {
            Ok(if closed {
                formulas::constant_lr_closed_form(&b.base_lrs, b.last_epoch, factor, total_iters)
            } else {
                formulas::constant_lr_get_lr(&opt.lrs(), b.last_epoch, factor, total_iters)
            })
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let (factor, total_iters) = (self.factor, self.total_iters);
        self.base.run_step(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::constant_lr_closed_form(&b.base_lrs, b.last_epoch, factor, total_iters)
            } else {
                formulas::constant_lr_get_lr(&opt.lrs(), b.last_epoch, factor, total_iters)
            })
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let (factor, total_iters) = (self.factor, self.total_iters);
        self.base.run_update_lr(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::constant_lr_closed_form(&b.base_lrs, b.last_epoch, factor, total_iters)
            } else {
                formulas::constant_lr_get_lr(&opt.lrs(), b.last_epoch, factor, total_iters)
            })
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (factor, total_iters) = (self.factor, self.total_iters);
        self.base.run_initial_step(optimizer, |b, opt, _| {
            Ok(formulas::constant_lr_get_lr(&opt.lrs(), b.last_epoch, factor, total_iters))
        })
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("factor", IValue::Double(self.factor));
        d.insert("total_iters", IValue::Int(self.total_iters));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("factor") {
            self.factor = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("total_iters") {
            self.total_iters = v.try_to_int()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// LinearLR
// ---------------------------------------------------------------------------

/// Linearly interpolates a multiplicative factor from `start_factor` to `end_factor` over `total_iters`.
#[derive(Debug, Clone)]
pub struct LinearLR {
    base: BaseScheduler,
    pub start_factor: f64,
    pub end_factor: f64,
    pub total_iters: i64,
}

impl LinearLR {
    #[track_caller]
    pub fn new(
        optimizer: &mut dyn OptimAccess,
        start_factor: f64,
        end_factor: f64,
        total_iters: i64,
    ) -> Self {
        Self::try_new(optimizer, start_factor, end_factor, total_iters, -1)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        start_factor: f64,
        end_factor: f64,
        total_iters: i64,
        last_epoch: i64,
    ) -> Result<Self> {
        formulas::validate_linear_factors(start_factor, end_factor)?;
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = LinearLR { base, start_factor, end_factor, total_iters };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }
}

impl LRScheduler for LinearLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (sf, ef, ti) = (self.start_factor, self.end_factor, self.total_iters);
        self.base.run_step(optimizer, None, |b, opt, closed| {
            Ok(if closed {
                formulas::linear_lr_closed_form(&b.base_lrs, b.last_epoch, sf, ef, ti)
            } else {
                formulas::linear_lr_get_lr(&opt.lrs(), b.last_epoch, b.is_initial, sf, ef, ti)
            })
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let (sf, ef, ti) = (self.start_factor, self.end_factor, self.total_iters);
        self.base.run_step(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::linear_lr_closed_form(&b.base_lrs, b.last_epoch, sf, ef, ti)
            } else {
                formulas::linear_lr_get_lr(&opt.lrs(), b.last_epoch, b.is_initial, sf, ef, ti)
            })
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let (sf, ef, ti) = (self.start_factor, self.end_factor, self.total_iters);
        self.base.run_update_lr(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::linear_lr_closed_form(&b.base_lrs, b.last_epoch, sf, ef, ti)
            } else {
                formulas::linear_lr_get_lr(&opt.lrs(), b.last_epoch, b.is_initial, sf, ef, ti)
            })
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (sf, ef, ti) = (self.start_factor, self.end_factor, self.total_iters);
        self.base.run_initial_step(optimizer, |b, opt, _| {
            Ok(formulas::linear_lr_get_lr(&opt.lrs(), b.last_epoch, b.is_initial, sf, ef, ti))
        })
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("start_factor", IValue::Double(self.start_factor));
        d.insert("end_factor", IValue::Double(self.end_factor));
        d.insert("total_iters", IValue::Int(self.total_iters));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("start_factor") {
            self.start_factor = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("end_factor") {
            self.end_factor = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("total_iters") {
            self.total_iters = v.try_to_int()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ExponentialLR
// ---------------------------------------------------------------------------

/// Decays the learning rate of each parameter group by `gamma` every epoch.
#[derive(Debug, Clone)]
pub struct ExponentialLR {
    base: BaseScheduler,
    pub gamma: f64,
}

impl ExponentialLR {
    #[track_caller]
    pub fn new(optimizer: &mut dyn OptimAccess, gamma: f64) -> Self {
        Self::try_new(optimizer, gamma, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(optimizer: &mut dyn OptimAccess, gamma: f64, last_epoch: i64) -> Result<Self> {
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = ExponentialLR { base, gamma };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }
}

impl LRScheduler for ExponentialLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let gamma = self.gamma;
        self.base.run_step(optimizer, None, |b, opt, closed| {
            Ok(if closed {
                formulas::exponential_lr_closed_form(&b.base_lrs, b.last_epoch, gamma)
            } else {
                formulas::exponential_lr_get_lr(&opt.lrs(), b.is_initial, gamma)
            })
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let gamma = self.gamma;
        self.base.run_step(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::exponential_lr_closed_form(&b.base_lrs, b.last_epoch, gamma)
            } else {
                formulas::exponential_lr_get_lr(&opt.lrs(), b.is_initial, gamma)
            })
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let gamma = self.gamma;
        self.base.run_update_lr(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::exponential_lr_closed_form(&b.base_lrs, b.last_epoch, gamma)
            } else {
                formulas::exponential_lr_get_lr(&opt.lrs(), b.is_initial, gamma)
            })
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let gamma = self.gamma;
        self.base.run_initial_step(optimizer, |b, opt, _| {
            Ok(formulas::exponential_lr_get_lr(&opt.lrs(), b.is_initial, gamma))
        })
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("gamma", IValue::Double(self.gamma));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("gamma") {
            self.gamma = v.try_to_double()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// PolynomialLR
// ---------------------------------------------------------------------------

/// Decays the learning rate using a polynomial function over `total_iters`.
#[derive(Debug, Clone)]
pub struct PolynomialLR {
    base: BaseScheduler,
    pub total_iters: i64,
    pub power: f64,
}

impl PolynomialLR {
    #[track_caller]
    pub fn new(optimizer: &mut dyn OptimAccess, total_iters: i64, power: f64) -> Self {
        Self::try_new(optimizer, total_iters, power, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        total_iters: i64,
        power: f64,
        last_epoch: i64,
    ) -> Result<Self> {
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = PolynomialLR { base, total_iters, power };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }
}

impl LRScheduler for PolynomialLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (ti, power) = (self.total_iters, self.power);
        self.base.run_step(optimizer, None, |b, opt, closed| {
            Ok(if closed {
                formulas::polynomial_lr_closed_form(&b.base_lrs, b.last_epoch, ti, power)
            } else {
                formulas::polynomial_lr_get_lr(&opt.lrs(), b.last_epoch, b.is_initial, ti, power)
            })
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let (ti, power) = (self.total_iters, self.power);
        self.base.run_step(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::polynomial_lr_closed_form(&b.base_lrs, b.last_epoch, ti, power)
            } else {
                formulas::polynomial_lr_get_lr(&opt.lrs(), b.last_epoch, b.is_initial, ti, power)
            })
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let (ti, power) = (self.total_iters, self.power);
        self.base.run_update_lr(optimizer, epoch, |b, opt, closed| {
            Ok(if closed {
                formulas::polynomial_lr_closed_form(&b.base_lrs, b.last_epoch, ti, power)
            } else {
                formulas::polynomial_lr_get_lr(&opt.lrs(), b.last_epoch, b.is_initial, ti, power)
            })
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (ti, power) = (self.total_iters, self.power);
        self.base.run_initial_step(optimizer, |b, opt, _| {
            Ok(formulas::polynomial_lr_get_lr(&opt.lrs(), b.last_epoch, b.is_initial, ti, power))
        })
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("total_iters", IValue::Int(self.total_iters));
        d.insert("power", IValue::Double(self.power));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("total_iters") {
            self.total_iters = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("power") {
            self.power = v.try_to_double()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// CosineAnnealingLR
// ---------------------------------------------------------------------------

/// Cosine annealing learning rate schedule.
#[derive(Debug, Clone)]
pub struct CosineAnnealingLR {
    base: BaseScheduler,
    pub t_max: i64,
    pub eta_min: f64,
}

impl CosineAnnealingLR {
    #[track_caller]
    pub fn new(optimizer: &mut dyn OptimAccess, t_max: i64, eta_min: f64) -> Self {
        Self::try_new(optimizer, t_max, eta_min, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        t_max: i64,
        eta_min: f64,
        last_epoch: i64,
    ) -> Result<Self> {
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = CosineAnnealingLR { base, t_max, eta_min };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }
}

impl LRScheduler for CosineAnnealingLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (t_max, eta_min) = (self.t_max, self.eta_min);
        self.base.run_step(optimizer, None, |b, opt, closed| {
            torch_check_value!(t_max != 0 || (b.is_initial && !closed), "division by zero");
            Ok(if closed {
                formulas::cosine_annealing_lr_closed_form(&b.base_lrs, b.last_epoch, t_max, eta_min)
            } else {
                formulas::cosine_annealing_lr_get_lr(
                    &b.base_lrs,
                    &opt.lrs(),
                    b.last_epoch,
                    b.step_count,
                    b.is_initial,
                    t_max,
                    eta_min,
                )
            })
        })
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let (t_max, eta_min) = (self.t_max, self.eta_min);
        self.base.run_step(optimizer, epoch, |b, opt, closed| {
            torch_check_value!(t_max != 0 || (b.is_initial && !closed), "division by zero");
            Ok(if closed {
                formulas::cosine_annealing_lr_closed_form(&b.base_lrs, b.last_epoch, t_max, eta_min)
            } else {
                formulas::cosine_annealing_lr_get_lr(
                    &b.base_lrs,
                    &opt.lrs(),
                    b.last_epoch,
                    b.step_count,
                    b.is_initial,
                    t_max,
                    eta_min,
                )
            })
        })
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let (t_max, eta_min) = (self.t_max, self.eta_min);
        self.base.run_update_lr(optimizer, epoch, |b, opt, closed| {
            torch_check_value!(t_max != 0 || (b.is_initial && !closed), "division by zero");
            Ok(if closed {
                formulas::cosine_annealing_lr_closed_form(&b.base_lrs, b.last_epoch, t_max, eta_min)
            } else {
                formulas::cosine_annealing_lr_get_lr(
                    &b.base_lrs,
                    &opt.lrs(),
                    b.last_epoch,
                    b.step_count,
                    b.is_initial,
                    t_max,
                    eta_min,
                )
            })
        })
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let (t_max, eta_min) = (self.t_max, self.eta_min);
        self.base.run_initial_step(optimizer, |b, opt, _| {
            Ok(formulas::cosine_annealing_lr_get_lr(
                &b.base_lrs,
                &opt.lrs(),
                b.last_epoch,
                b.step_count,
                b.is_initial,
                t_max,
                eta_min,
            ))
        })
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("T_max", IValue::Int(self.t_max));
        d.insert("eta_min", IValue::Double(self.eta_min));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("T_max") {
            self.t_max = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("eta_min") {
            self.eta_min = v.try_to_double()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// CosineAnnealingWarmRestarts
// ---------------------------------------------------------------------------

/// Cosine annealing with warm restarts (SGDR).
#[derive(Debug, Clone)]
pub struct CosineAnnealingWarmRestarts {
    base: BaseScheduler,
    pub t_0: i64,
    pub t_i: i64,
    pub t_mult: i64,
    pub eta_min: f64,
    pub t_cur: f64,
}

impl CosineAnnealingWarmRestarts {
    #[track_caller]
    pub fn new(optimizer: &mut dyn OptimAccess, t_0: i64, t_mult: i64, eta_min: f64) -> Self {
        Self::try_new(optimizer, t_0, t_mult, eta_min, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        t_0: i64,
        t_mult: i64,
        eta_min: f64,
        last_epoch: i64,
    ) -> Result<Self> {
        formulas::validate_warm_restarts(t_0, t_mult)?;
        let base = BaseScheduler::init(optimizer, last_epoch)?;
        let mut sched = CosineAnnealingWarmRestarts {
            base,
            t_0,
            t_i: t_0,
            t_mult,
            eta_min,
            t_cur: last_epoch as f64,
        };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }

    /// Steps with an optional fractional epoch (for per-batch updates).
    pub fn try_step_float(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<f64>,
    ) -> Result<()> {
        formulas::cosine_warm_restarts_advance(
            epoch,
            &mut self.base.last_epoch,
            self.t_0,
            self.t_mult,
            &mut self.t_i,
            &mut self.t_cur,
        )?;
        let lrs = formulas::cosine_warm_restarts_get_lr(
            &self.base.base_lrs,
            self.t_cur,
            self.t_i,
            self.eta_min,
        );
        optimizer.set_lrs(&lrs)?;
        self.base.last_lr = optimizer.lrs();
        Ok(())
    }
}

impl LRScheduler for CosineAnnealingWarmRestarts {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        self.try_step_float(optimizer, None)
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        self.try_step_float(optimizer, epoch.map(|e| e as f64))
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        self.try_step_float(optimizer, epoch.map(|e| e as f64))
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        self.base.step_count = 0;
        self.base.is_initial = true;
        let res = self.try_step_float(optimizer, None);
        self.base.is_initial = false;
        res
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("T_0", IValue::Int(self.t_0));
        d.insert("T_i", IValue::Int(self.t_i));
        d.insert("T_mult", IValue::Int(self.t_mult));
        d.insert("eta_min", IValue::Double(self.eta_min));
        d.insert("T_cur", IValue::Double(self.t_cur));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("T_0") {
            self.t_0 = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("T_i") {
            self.t_i = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("T_mult") {
            self.t_mult = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("eta_min") {
            self.eta_min = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("T_cur") {
            self.t_cur = v.try_to_double()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// CyclicLR
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CyclicLRMode {
    Triangular,
    Triangular2,
    ExpRange,
}

impl CyclicLRMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            CyclicLRMode::Triangular => "triangular",
            CyclicLRMode::Triangular2 => "triangular2",
            CyclicLRMode::ExpRange => "exp_range",
        }
    }
}

impl std::str::FromStr for CyclicLRMode {
    type Err = torch2rust_c10::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "triangular" => Ok(CyclicLRMode::Triangular),
            "triangular2" => Ok(CyclicLRMode::Triangular2),
            "exp_range" => Ok(CyclicLRMode::ExpRange),
            _ => Err(torch_error!(Value, "mode is invalid and scale_fn is None")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CyclicLRScaleMode {
    Cycle,
    Iterations,
}

impl CyclicLRScaleMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            CyclicLRScaleMode::Cycle => "cycle",
            CyclicLRScaleMode::Iterations => "iterations",
        }
    }
}

type ScaleFn = Box<dyn Fn(f64) -> f64 + Send + Sync>;

/// Options for [`CyclicLR`].
pub struct CyclicLROpts {
    pub step_size_up: i64,
    pub step_size_down: Option<i64>,
    pub mode: CyclicLRMode,
    pub gamma: f64,
    pub scale_fn: Option<ScaleFn>,
    pub scale_mode: CyclicLRScaleMode,
    pub cycle_momentum: bool,
    pub base_momentum: PerGroup,
    pub max_momentum: PerGroup,
    pub last_epoch: i64,
}

impl Default for CyclicLROpts {
    fn default() -> Self {
        CyclicLROpts {
            step_size_up: 2000,
            step_size_down: None,
            mode: CyclicLRMode::Triangular,
            gamma: 1.0,
            scale_fn: None,
            scale_mode: CyclicLRScaleMode::Cycle,
            cycle_momentum: true,
            base_momentum: PerGroup::Scalar(0.8),
            max_momentum: PerGroup::Scalar(0.9),
            last_epoch: -1,
        }
    }
}

/// Cyclical learning rate policy.
pub struct CyclicLR {
    base: BaseScheduler,
    max_lrs: Vec<f64>,
    total_size: f64,
    step_ratio: f64,
    mode: CyclicLRMode,
    gamma: f64,
    scale_fn_custom: Option<ScaleFn>,
    scale_mode: CyclicLRScaleMode,
    cycle_momentum: bool,
    use_beta1: bool,
    base_momentums: Vec<f64>,
    max_momentums: Vec<f64>,
}

impl CyclicLR {
    #[track_caller]
    pub fn new(
        optimizer: &mut dyn OptimAccess,
        base_lr: impl Into<PerGroup>,
        max_lr: impl Into<PerGroup>,
        opts: CyclicLROpts,
    ) -> Self {
        Self::try_new(optimizer, base_lr, max_lr, opts).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        base_lr: impl Into<PerGroup>,
        max_lr: impl Into<PerGroup>,
        opts: CyclicLROpts,
    ) -> Result<Self> {
        let n = optimizer.num_groups();
        let base_lrs = format_param("base_lr", n, base_lr.into())?;
        if opts.last_epoch == -1 {
            optimizer.set_lrs(&base_lrs)?;
        }
        let max_lrs = format_param("max_lr", n, max_lr.into())?;
        let up = opts.step_size_up as f64;
        let down = opts.step_size_down.map(|d| d as f64).unwrap_or(up);
        let total_size = up + down;
        let step_ratio = up / total_size;

        let scale_mode = if opts.scale_fn.is_some() {
            opts.scale_mode
        } else {
            match opts.mode {
                CyclicLRMode::Triangular | CyclicLRMode::Triangular2 => CyclicLRScaleMode::Cycle,
                CyclicLRMode::ExpRange => CyclicLRScaleMode::Iterations,
            }
        };

        let mut use_beta1 = false;
        let mut base_momentums = Vec::new();
        let mut max_momentums = Vec::new();
        if opts.cycle_momentum {
            torch_check_value!(
                optimizer.supports_momentum(),
                "optimizer must support momentum or beta1 with `cycle_momentum` option enabled"
            );
            use_beta1 = optimizer.uses_beta1();
            base_momentums = format_param("base_momentum", n, opts.base_momentum)?;
            max_momentums = format_param("max_momentum", n, opts.max_momentum)?;
            if opts.last_epoch == -1 {
                optimizer.set_momentums(&max_momentums)?;
                for i in 0..n {
                    optimizer.set_group_extra(i, "max_momentum", max_momentums[i].into());
                    optimizer.set_group_extra(i, "base_momentum", base_momentums[i].into());
                }
            }
        }

        let base = BaseScheduler::init(optimizer, opts.last_epoch)?;
        let mut sched = CyclicLR {
            base,
            max_lrs,
            total_size,
            step_ratio,
            mode: opts.mode,
            gamma: opts.gamma,
            scale_fn_custom: opts.scale_fn,
            scale_mode,
            cycle_momentum: opts.cycle_momentum,
            use_beta1,
            base_momentums,
            max_momentums,
        };
        sched.base.base_lrs = base_lrs;
        sched.initial_step(optimizer)?;
        Ok(sched)
    }

    pub fn scale_fn(&self, x: f64) -> f64 {
        if let Some(ref f) = self.scale_fn_custom {
            f(x)
        } else {
            match self.mode {
                CyclicLRMode::Triangular => 1.0,
                CyclicLRMode::Triangular2 => 1.0 / 2.0f64.powf(x - 1.0),
                CyclicLRMode::ExpRange => self.gamma.powf(x),
            }
        }
    }

    fn compute(&self, base: &BaseScheduler, optimizer: &mut dyn OptimAccess) -> Result<Vec<f64>> {
        let (cycle, scale_factor) =
            formulas::cyclic_lr_scale_factor(base.last_epoch, self.total_size, self.step_ratio);
        let arg = match self.scale_mode {
            CyclicLRScaleMode::Cycle => cycle,
            CyclicLRScaleMode::Iterations => base.last_epoch as f64,
        };
        let scale = self.scale_fn(arg);
        let lrs: Vec<f64> = base
            .base_lrs
            .iter()
            .zip(&self.max_lrs)
            .map(|(&b, &m)| b + (m - b) * scale_factor * scale)
            .collect();
        if self.cycle_momentum {
            let momentums: Vec<f64> = self
                .base_momentums
                .iter()
                .zip(&self.max_momentums)
                .map(|(&b, &m)| m - (m - b) * scale_factor * scale)
                .collect();
            optimizer.set_momentums(&momentums)?;
        }
        Ok(lrs)
    }
}

impl LRScheduler for CyclicLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let mut base = self.base.clone();
        base.run_step(optimizer, None, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let mut base = self.base.clone();
        base.run_step(optimizer, epoch, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let mut base = self.base.clone();
        base.run_update_lr(optimizer, epoch, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let mut base = self.base.clone();
        base.run_initial_step(optimizer, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("max_lrs", IValue::List(self.max_lrs.iter().copied().map(IValue::from).collect()));
        d.insert("total_size", IValue::Double(self.total_size));
        d.insert("step_ratio", IValue::Double(self.step_ratio));
        d.insert("mode", IValue::from(self.mode.as_str()));
        d.insert("gamma", IValue::Double(self.gamma));
        d.insert("scale_mode", IValue::from(self.scale_mode.as_str()));
        d.insert("cycle_momentum", IValue::Bool(self.cycle_momentum));
        if self.cycle_momentum {
            d.insert("use_beta1", IValue::Bool(self.use_beta1));
            d.insert(
                "base_momentums",
                IValue::List(self.base_momentums.iter().copied().map(IValue::from).collect()),
            );
            d.insert(
                "max_momentums",
                IValue::List(self.max_momentums.iter().copied().map(IValue::from).collect()),
            );
        }
        d.insert("_scale_fn_custom", IValue::None);
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("max_lrs") {
            self.max_lrs =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        if let Some(v) = state_dict.get("total_size") {
            self.total_size = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("step_ratio") {
            self.step_ratio = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("mode") {
            self.mode = v.try_to_str()?.parse()?;
        }
        if let Some(v) = state_dict.get("gamma") {
            self.gamma = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("scale_mode") {
            self.scale_mode = match v.try_to_str()? {
                "iterations" => CyclicLRScaleMode::Iterations,
                _ => CyclicLRScaleMode::Cycle,
            };
        }
        if let Some(v) = state_dict.get("cycle_momentum") {
            self.cycle_momentum = v.try_to_bool()?;
        }
        if let Some(v) = state_dict.get("use_beta1") {
            self.use_beta1 = v.try_to_bool()?;
        }
        if let Some(v) = state_dict.get("base_momentums") {
            self.base_momentums =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        if let Some(v) = state_dict.get("max_momentums") {
            self.max_momentums =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// OneCycleLR
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnnealStrategy {
    Cos,
    Linear,
}

impl AnnealStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            AnnealStrategy::Cos => "cos",
            AnnealStrategy::Linear => "linear",
        }
    }

    pub fn anneal(&self, start: f64, end: f64, pct: f64) -> f64 {
        match self {
            AnnealStrategy::Cos => formulas::annealing_cos(start, end, pct),
            AnnealStrategy::Linear => formulas::annealing_linear(start, end, pct),
        }
    }
}

impl std::str::FromStr for AnnealStrategy {
    type Err = torch2rust_c10::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "cos" => Ok(AnnealStrategy::Cos),
            "linear" => Ok(AnnealStrategy::Linear),
            _ => Err(torch_error!(
                Value,
                "anneal_strategy must be one of 'cos' or 'linear', instead got {s}"
            )),
        }
    }
}

/// Options for [`OneCycleLR`].
#[derive(Debug, Clone)]
pub struct OneCycleLROpts {
    pub total_steps: Option<i64>,
    pub epochs: Option<i64>,
    pub steps_per_epoch: Option<i64>,
    pub pct_start: f64,
    pub anneal_strategy: AnnealStrategy,
    pub cycle_momentum: bool,
    pub base_momentum: PerGroup,
    pub max_momentum: PerGroup,
    pub div_factor: f64,
    pub final_div_factor: f64,
    pub three_phase: bool,
    pub last_epoch: i64,
}

impl Default for OneCycleLROpts {
    fn default() -> Self {
        OneCycleLROpts {
            total_steps: None,
            epochs: None,
            steps_per_epoch: None,
            pct_start: 0.3,
            anneal_strategy: AnnealStrategy::Cos,
            cycle_momentum: true,
            base_momentum: PerGroup::Scalar(0.85),
            max_momentum: PerGroup::Scalar(0.95),
            div_factor: 25.0,
            final_div_factor: 1e4,
            three_phase: false,
            last_epoch: -1,
        }
    }
}

#[derive(Debug, Clone)]
struct SchedulePhase {
    end_step: f64,
    start_lr: &'static str,
    end_lr: &'static str,
    start_momentum: &'static str,
    end_momentum: &'static str,
}

/// 1cycle learning rate policy.
#[derive(Debug, Clone)]
pub struct OneCycleLR {
    base: BaseScheduler,
    pub total_steps: i64,
    phases: Vec<SchedulePhase>,
    anneal_strategy: AnnealStrategy,
    cycle_momentum: bool,
    use_beta1: bool,
}

impl OneCycleLR {
    #[track_caller]
    pub fn new(
        optimizer: &mut dyn OptimAccess,
        max_lr: impl Into<PerGroup>,
        opts: OneCycleLROpts,
    ) -> Self {
        Self::try_new(optimizer, max_lr, opts).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        max_lr: impl Into<PerGroup>,
        opts: OneCycleLROpts,
    ) -> Result<Self> {
        let total_steps = if let Some(ts) = opts.total_steps {
            torch_check_value!(ts > 0, "Expected positive integer total_steps, but got {ts}");
            ts
        } else if let (Some(epochs), Some(spe)) = (opts.epochs, opts.steps_per_epoch) {
            torch_check_value!(epochs > 0, "Expected positive integer epochs, but got {epochs}");
            torch_check_value!(spe > 0, "Expected positive integer steps_per_epoch, but got {spe}");
            epochs * spe
        } else {
            return Err(torch_error!(
                Value,
                "You must define either total_steps OR (epochs AND steps_per_epoch)"
            ));
        };

        torch_check_value!(
            (0.0..=1.0).contains(&opts.pct_start),
            "Expected float between 0 and 1 pct_start, but got {}",
            opts.pct_start
        );

        let phases = if opts.three_phase {
            vec![
                SchedulePhase {
                    end_step: opts.pct_start * total_steps as f64 - 1.0,
                    start_lr: "initial_lr",
                    end_lr: "max_lr",
                    start_momentum: "max_momentum",
                    end_momentum: "base_momentum",
                },
                SchedulePhase {
                    end_step: 2.0 * opts.pct_start * total_steps as f64 - 2.0,
                    start_lr: "max_lr",
                    end_lr: "initial_lr",
                    start_momentum: "base_momentum",
                    end_momentum: "max_momentum",
                },
                SchedulePhase {
                    end_step: (total_steps - 1) as f64,
                    start_lr: "initial_lr",
                    end_lr: "min_lr",
                    start_momentum: "max_momentum",
                    end_momentum: "max_momentum",
                },
            ]
        } else {
            vec![
                SchedulePhase {
                    end_step: opts.pct_start * total_steps as f64 - 1.0,
                    start_lr: "initial_lr",
                    end_lr: "max_lr",
                    start_momentum: "max_momentum",
                    end_momentum: "base_momentum",
                },
                SchedulePhase {
                    end_step: (total_steps - 1) as f64,
                    start_lr: "max_lr",
                    end_lr: "min_lr",
                    start_momentum: "base_momentum",
                    end_momentum: "max_momentum",
                },
            ]
        };

        let n = optimizer.num_groups();
        let max_lrs = format_param("max_lr", n, max_lr.into())?;
        if opts.last_epoch == -1 {
            for (i, &mlr) in max_lrs.iter().enumerate() {
                let initial_lr = mlr / opts.div_factor;
                optimizer.set_group_extra(i, "initial_lr", initial_lr.into());
                optimizer.set_group_extra(i, "max_lr", mlr.into());
                optimizer.set_group_extra(i, "min_lr", (initial_lr / opts.final_div_factor).into());
            }
        }

        let mut use_beta1 = false;
        if opts.cycle_momentum {
            torch_check_value!(
                optimizer.supports_momentum(),
                "optimizer must support momentum or beta1 with `cycle_momentum` option enabled"
            );
            use_beta1 = optimizer.uses_beta1();
            let max_m = format_param("max_momentum", n, opts.max_momentum)?;
            let base_m = format_param("base_momentum", n, opts.base_momentum)?;
            if opts.last_epoch == -1 {
                optimizer.set_momentums(&max_m)?;
                for i in 0..n {
                    optimizer.set_group_extra(i, "max_momentum", max_m[i].into());
                    optimizer.set_group_extra(i, "base_momentum", base_m[i].into());
                }
            }
        }

        let base = BaseScheduler::init(optimizer, opts.last_epoch)?;
        let mut sched = OneCycleLR {
            base,
            total_steps,
            phases,
            anneal_strategy: opts.anneal_strategy,
            cycle_momentum: opts.cycle_momentum,
            use_beta1,
        };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }

    fn compute(&self, base: &BaseScheduler, optimizer: &mut dyn OptimAccess) -> Result<Vec<f64>> {
        let step_num = base.last_epoch;
        torch_check_value!(
            step_num <= self.total_steps,
            "Tried to step {step_num} times. The specified number of total steps is {}",
            self.total_steps
        );
        let n = optimizer.num_groups();
        let mut lrs = Vec::with_capacity(n);
        let mut momentums = Vec::with_capacity(n);
        for g in 0..n {
            let mut start_step = 0.0;
            let mut computed_lr = 0.0;
            let mut computed_momentum = 0.0;
            for (i, phase) in self.phases.iter().enumerate() {
                let end_step = phase.end_step;
                if (step_num as f64) <= end_step || i == self.phases.len() - 1 {
                    let pct = (step_num as f64 - start_step) / (end_step - start_step);
                    let s_lr = optimizer
                        .group_extra(g, phase.start_lr)
                        .ok_or_else(|| torch_error!(Key, "'{}'", phase.start_lr))?
                        .try_to_double()?;
                    let e_lr = optimizer
                        .group_extra(g, phase.end_lr)
                        .ok_or_else(|| torch_error!(Key, "'{}'", phase.end_lr))?
                        .try_to_double()?;
                    computed_lr = self.anneal_strategy.anneal(s_lr, e_lr, pct);
                    if self.cycle_momentum {
                        let s_m = optimizer
                            .group_extra(g, phase.start_momentum)
                            .ok_or_else(|| torch_error!(Key, "'{}'", phase.start_momentum))?
                            .try_to_double()?;
                        let e_m = optimizer
                            .group_extra(g, phase.end_momentum)
                            .ok_or_else(|| torch_error!(Key, "'{}'", phase.end_momentum))?
                            .try_to_double()?;
                        computed_momentum = self.anneal_strategy.anneal(s_m, e_m, pct);
                    }
                    break;
                }
                start_step = end_step;
            }
            lrs.push(computed_lr);
            if self.cycle_momentum {
                momentums.push(computed_momentum);
            }
        }
        if self.cycle_momentum {
            optimizer.set_momentums(&momentums)?;
        }
        Ok(lrs)
    }
}

impl LRScheduler for OneCycleLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let mut base = self.base.clone();
        base.run_step(optimizer, None, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn try_step_epoch(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        epoch: Option<i64>,
    ) -> Result<()> {
        let mut base = self.base.clone();
        base.run_step(optimizer, epoch, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn try_update_lr(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
        let mut base = self.base.clone();
        base.run_update_lr(optimizer, epoch, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn undo_initial_step(&mut self) {
        self.base.last_epoch -= 1;
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let mut base = self.base.clone();
        base.run_initial_step(optimizer, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.base.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.base.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let mut d = self.base.to_dict();
        d.insert("total_steps", IValue::Int(self.total_steps));
        d.insert("_anneal_func_type", IValue::from(self.anneal_strategy.as_str()));
        d.insert("cycle_momentum", IValue::Bool(self.cycle_momentum));
        if self.cycle_momentum {
            d.insert("use_beta1", IValue::Bool(self.use_beta1));
        }
        let phases: Vec<IValue> = self
            .phases
            .iter()
            .map(|p| {
                IValue::from(Dict::from([
                    ("end_step", IValue::Double(p.end_step)),
                    ("start_lr", IValue::from(p.start_lr)),
                    ("end_lr", IValue::from(p.end_lr)),
                    ("start_momentum", IValue::from(p.start_momentum)),
                    ("end_momentum", IValue::from(p.end_momentum)),
                ]))
            })
            .collect();
        d.insert("_schedule_phases", IValue::List(phases));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("total_steps") {
            self.total_steps = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("_anneal_func_type") {
            self.anneal_strategy = v.try_to_str()?.parse()?;
        }
        if let Some(v) = state_dict.get("cycle_momentum") {
            self.cycle_momentum = v.try_to_bool()?;
        }
        if let Some(v) = state_dict.get("use_beta1") {
            self.use_beta1 = v.try_to_bool()?;
        }
        if let Some(v) = state_dict.get("_schedule_phases") {
            let list = v.try_to_list()?;
            if list.len() == self.phases.len() {
                for (phase, item) in self.phases.iter_mut().zip(list) {
                    let dict = item.try_to_dict()?;
                    if let Some(es) = dict.get("end_step") {
                        phase.end_step = es.try_to_double()?;
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// SequentialLR
// ---------------------------------------------------------------------------

/// Runs a list of schedulers sequentially, switching at `milestones`.
pub struct SequentialLR {
    schedulers: Vec<Box<dyn LRScheduler>>,
    milestones: Vec<i64>,
    last_epoch: i64,
    last_lr: Vec<f64>,
}

impl SequentialLR {
    #[track_caller]
    pub fn new(
        optimizer: &mut dyn OptimAccess,
        schedulers: Vec<Box<dyn LRScheduler>>,
        milestones: Vec<i64>,
    ) -> Self {
        Self::try_new(optimizer, schedulers, milestones, -1).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        mut schedulers: Vec<Box<dyn LRScheduler>>,
        milestones: Vec<i64>,
        last_epoch: i64,
    ) -> Result<Self> {
        torch_check_value!(
            !schedulers.is_empty(),
            "SequentialLR expects at least one scheduler, but got no scheduler."
        );
        torch_check_value!(
            milestones.len() == schedulers.len() - 1,
            "Sequential Schedulers expects number of schedulers provided to be one more \
             than the number of milestone points, but got number of schedulers {} and the \
             number of milestones to be equal to {}",
            schedulers.len(),
            milestones.len()
        );

        let n = optimizer.num_groups();
        let mut initial_lrs = Vec::with_capacity(n);
        for i in 0..n {
            initial_lrs.push(
                optimizer
                    .group_extra(i, "initial_lr")
                    .ok_or_else(|| torch_error!(Key, "'initial_lr'"))?
                    .try_to_double()?,
            );
        }
        optimizer.set_lrs(&initial_lrs)?;

        for s in &mut schedulers {
            s.undo_initial_step();
        }
        schedulers[0].initial_step(optimizer)?;
        let last_lr = schedulers[0].get_last_lr().to_vec();

        Ok(SequentialLR { schedulers, milestones, last_epoch: last_epoch + 1, last_lr })
    }
}

impl LRScheduler for SequentialLR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        self.last_epoch += 1;
        let idx = self.milestones.partition_point(|&m| m <= self.last_epoch);
        let scheduler = &mut self.schedulers[idx];
        if idx > 0 && self.milestones[idx - 1] == self.last_epoch {
            scheduler.try_update_lr(optimizer, Some(0))?;
        } else {
            scheduler.try_step(optimizer)?;
        }
        self.last_lr = scheduler.get_last_lr().to_vec();
        Ok(())
    }

    fn undo_initial_step(&mut self) {
        for s in &mut self.schedulers {
            s.undo_initial_step();
        }
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        self.schedulers[0].initial_step(optimizer)?;
        self.last_lr = self.schedulers[0].get_last_lr().to_vec();
        Ok(())
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.last_epoch
    }

    fn state_dict(&self) -> Dict {
        let subs: Vec<IValue> =
            self.schedulers.iter().map(|s| IValue::from(s.state_dict())).collect();
        Dict::from([
            (
                "_milestones",
                IValue::List(self.milestones.iter().copied().map(IValue::from).collect()),
            ),
            ("last_epoch", IValue::Int(self.last_epoch)),
            ("_last_lr", IValue::List(self.last_lr.iter().copied().map(IValue::from).collect())),
            ("_schedulers", IValue::List(subs)),
        ])
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        if let Some(v) = state_dict.get("_milestones") {
            self.milestones =
                v.try_to_list()?.iter().map(IValue::try_to_int).collect::<Result<Vec<_>>>()?;
        }
        if let Some(v) = state_dict.get("last_epoch") {
            self.last_epoch = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("_last_lr") {
            self.last_lr =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        if let Some(v) = state_dict.get("_schedulers") {
            let subs = v.try_to_list()?;
            for (sched, sub) in self.schedulers.iter_mut().zip(subs) {
                sched.try_load_state_dict(sub.try_to_dict()?)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ChainedScheduler
// ---------------------------------------------------------------------------

/// Chains a sequence of schedulers and calls `step()` on each one consecutively.
pub struct ChainedScheduler {
    schedulers: Vec<Box<dyn LRScheduler>>,
    last_lr: Vec<f64>,
}

impl ChainedScheduler {
    #[track_caller]
    pub fn new(optimizer: &dyn OptimAccess, schedulers: Vec<Box<dyn LRScheduler>>) -> Self {
        Self::try_new(optimizer, schedulers).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &dyn OptimAccess,
        schedulers: Vec<Box<dyn LRScheduler>>,
    ) -> Result<Self> {
        torch_check_value!(
            !schedulers.is_empty(),
            "ChainedScheduler expects at least one scheduler to be chained, but got no scheduler."
        );
        let last_lr = optimizer.lrs();
        Ok(ChainedScheduler { schedulers, last_lr })
    }
}

impl LRScheduler for ChainedScheduler {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        for s in &mut self.schedulers {
            s.try_step(optimizer)?;
        }
        self.last_lr = optimizer.lrs();
        Ok(())
    }

    fn undo_initial_step(&mut self) {
        for s in &mut self.schedulers {
            s.undo_initial_step();
        }
    }

    fn initial_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        for s in &mut self.schedulers {
            s.initial_step(optimizer)?;
        }
        self.last_lr = optimizer.lrs();
        Ok(())
    }

    fn get_last_lr(&self) -> &[f64] {
        &self.last_lr
    }

    fn last_epoch(&self) -> i64 {
        self.schedulers.last().map_or(0, |s| s.last_epoch())
    }

    fn state_dict(&self) -> Dict {
        let subs: Vec<IValue> =
            self.schedulers.iter().map(|s| IValue::from(s.state_dict())).collect();
        Dict::from([
            ("_last_lr", IValue::List(self.last_lr.iter().copied().map(IValue::from).collect())),
            ("_schedulers", IValue::List(subs)),
        ])
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        if let Some(v) = state_dict.get("_last_lr") {
            self.last_lr =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        if let Some(v) = state_dict.get("_schedulers") {
            let subs = v.try_to_list()?;
            for (sched, sub) in self.schedulers.iter_mut().zip(subs) {
                sched.try_load_state_dict(sub.try_to_dict()?)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ReduceLROnPlateau
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlateauMode {
    Min,
    Max,
}

impl PlateauMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            PlateauMode::Min => "min",
            PlateauMode::Max => "max",
        }
    }
}

impl std::str::FromStr for PlateauMode {
    type Err = torch2rust_c10::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "min" => Ok(PlateauMode::Min),
            "max" => Ok(PlateauMode::Max),
            _ => Err(torch_error!(Value, "mode {s} is unknown!")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdMode {
    Rel,
    Abs,
}

impl ThresholdMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ThresholdMode::Rel => "rel",
            ThresholdMode::Abs => "abs",
        }
    }
}

impl std::str::FromStr for ThresholdMode {
    type Err = torch2rust_c10::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "rel" => Ok(ThresholdMode::Rel),
            "abs" => Ok(ThresholdMode::Abs),
            _ => Err(torch_error!(Value, "threshold mode {s} is unknown!")),
        }
    }
}

/// Options for [`ReduceLROnPlateau`].
#[derive(Debug, Clone)]
pub struct ReduceLROnPlateauOpts {
    pub mode: PlateauMode,
    pub factor: f64,
    pub patience: i64,
    pub threshold: f64,
    pub threshold_mode: ThresholdMode,
    pub cooldown: i64,
    pub min_lr: PerGroup,
    pub eps: f64,
}

impl Default for ReduceLROnPlateauOpts {
    fn default() -> Self {
        ReduceLROnPlateauOpts {
            mode: PlateauMode::Min,
            factor: 0.1,
            patience: 10,
            threshold: 1e-4,
            threshold_mode: ThresholdMode::Rel,
            cooldown: 0,
            min_lr: PerGroup::Scalar(0.0),
            eps: 1e-8,
        }
    }
}

/// Reduces learning rate when a metric has stopped improving.
#[derive(Debug, Clone)]
pub struct ReduceLROnPlateau {
    pub factor: f64,
    pub min_lrs: Vec<f64>,
    default_min_lr: Option<f64>,
    pub patience: i64,
    pub cooldown: i64,
    pub cooldown_counter: i64,
    pub mode: PlateauMode,
    pub threshold: f64,
    pub threshold_mode: ThresholdMode,
    pub best: f64,
    pub num_bad_epochs: i64,
    pub mode_worse: f64,
    pub eps: f64,
    pub last_epoch: i64,
    last_lr: Vec<f64>,
}

impl ReduceLROnPlateau {
    #[track_caller]
    pub fn new(optimizer: &dyn OptimAccess, opts: ReduceLROnPlateauOpts) -> Self {
        Self::try_new(optimizer, opts).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(optimizer: &dyn OptimAccess, opts: ReduceLROnPlateauOpts) -> Result<Self> {
        formulas::validate_plateau(opts.factor, opts.mode.as_str(), opts.threshold_mode.as_str())?;
        let n = optimizer.num_groups();
        let (default_min_lr, min_lrs) = match opts.min_lr {
            PerGroup::Scalar(v) => (Some(v), vec![v; n]),
            PerGroup::List(vs) => {
                torch_check_value!(vs.len() == n, "expected {n} min_lrs, got {}", vs.len());
                (None, vs)
            }
        };
        let mode_worse = match opts.mode {
            PlateauMode::Min => f64::INFINITY,
            PlateauMode::Max => f64::NEG_INFINITY,
        };
        Ok(ReduceLROnPlateau {
            factor: opts.factor,
            min_lrs,
            default_min_lr,
            patience: opts.patience,
            cooldown: opts.cooldown,
            cooldown_counter: 0,
            mode: opts.mode,
            threshold: opts.threshold,
            threshold_mode: opts.threshold_mode,
            best: mode_worse,
            num_bad_epochs: 0,
            mode_worse,
            eps: opts.eps,
            last_epoch: 0,
            last_lr: optimizer.lrs(),
        })
    }

    pub fn in_cooldown(&self) -> bool {
        self.cooldown_counter > 0
    }

    pub fn get_last_lr(&self) -> &[f64] {
        &self.last_lr
    }

    #[track_caller]
    pub fn step(&mut self, optimizer: &mut dyn OptimAccess, metrics: f64) {
        self.try_step(optimizer, metrics, None).unwrap_or_else(|e| panic!("{e}"));
    }

    pub fn try_step(
        &mut self,
        optimizer: &mut dyn OptimAccess,
        metrics: f64,
        epoch: Option<i64>,
    ) -> Result<()> {
        let epoch = match epoch {
            None => self.last_epoch + 1,
            Some(e) => {
                warn_epoch_deprecation();
                e
            }
        };
        self.last_epoch = epoch;

        if formulas::plateau_is_better(
            metrics,
            self.best,
            self.mode.as_str(),
            self.threshold,
            self.threshold_mode.as_str(),
        ) {
            self.best = metrics;
            self.num_bad_epochs = 0;
        } else {
            self.num_bad_epochs += 1;
        }

        if self.in_cooldown() {
            self.cooldown_counter -= 1;
            self.num_bad_epochs = 0;
        }

        if self.num_bad_epochs > self.patience {
            self.reduce_lr(optimizer)?;
            self.cooldown_counter = self.cooldown;
            self.num_bad_epochs = 0;
        }

        self.last_lr = optimizer.lrs();
        Ok(())
    }

    fn reduce_lr(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let n = optimizer.num_groups();
        if n != self.min_lrs.len() {
            match self.default_min_lr {
                None => {
                    return Err(torch_error!(
                        Runtime,
                        "The number of param groups in the `optimizer` ({n}) differs from when \
                         `ReduceLROnPlateau` was initialized ({}), usually due to a new param \
                         group being added to the optimizer.",
                        self.min_lrs.len()
                    ));
                }
                Some(v) => self.min_lrs = vec![v; n],
            }
        }
        let mut lrs = optimizer.lrs();
        for (i, lr) in lrs.iter_mut().enumerate() {
            let old_lr = *lr;
            let new_lr = (old_lr * self.factor).max(self.min_lrs[i]);
            if old_lr - new_lr > self.eps {
                *lr = new_lr;
            }
        }
        optimizer.set_lrs(&lrs)
    }

    pub fn state_dict(&self) -> Dict {
        Dict::from([
            ("factor", IValue::Double(self.factor)),
            ("min_lrs", IValue::List(self.min_lrs.iter().copied().map(IValue::from).collect())),
            ("default_min_lr", self.default_min_lr.into()),
            ("patience", IValue::Int(self.patience)),
            ("cooldown", IValue::Int(self.cooldown)),
            ("cooldown_counter", IValue::Int(self.cooldown_counter)),
            ("mode", IValue::from(self.mode.as_str())),
            ("threshold", IValue::Double(self.threshold)),
            ("threshold_mode", IValue::from(self.threshold_mode.as_str())),
            ("best", IValue::Double(self.best)),
            ("num_bad_epochs", IValue::Int(self.num_bad_epochs)),
            ("mode_worse", IValue::Double(self.mode_worse)),
            ("eps", IValue::Double(self.eps)),
            ("last_epoch", IValue::Int(self.last_epoch)),
            ("_last_lr", IValue::List(self.last_lr.iter().copied().map(IValue::from).collect())),
        ])
    }

    #[track_caller]
    pub fn load_state_dict(&mut self, state_dict: &Dict) {
        self.try_load_state_dict(state_dict).unwrap_or_else(|e| panic!("{e}"));
    }

    pub fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        if let Some(v) = state_dict.get("factor") {
            self.factor = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("min_lrs") {
            self.min_lrs =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        if let Some(v) = state_dict.get("default_min_lr") {
            self.default_min_lr = if v.is_none() { None } else { Some(v.try_to_double()?) };
        }
        if let Some(v) = state_dict.get("patience") {
            self.patience = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("cooldown") {
            self.cooldown = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("cooldown_counter") {
            self.cooldown_counter = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("mode") {
            self.mode = v.try_to_str()?.parse()?;
        }
        if let Some(v) = state_dict.get("threshold") {
            self.threshold = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("threshold_mode") {
            self.threshold_mode = v.try_to_str()?.parse()?;
        }
        if let Some(v) = state_dict.get("best") {
            self.best = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("num_bad_epochs") {
            self.num_bad_epochs = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("eps") {
            self.eps = v.try_to_double()?;
        }
        if let Some(v) = state_dict.get("last_epoch") {
            self.last_epoch = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("_last_lr") {
            self.last_lr =
                v.try_to_list()?.iter().map(IValue::try_to_double).collect::<Result<Vec<_>>>()?;
        }
        self.mode_worse = match self.mode {
            PlateauMode::Min => f64::INFINITY,
            PlateauMode::Max => f64::NEG_INFINITY,
        };
        Ok(())
    }
}
