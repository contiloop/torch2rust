// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/swa_utils.py (missing: AveragedModel, update_bn)

//! Stochastic Weight Averaging (SWA) utilities.

use crate::lr_scheduler::{AnnealStrategy, BaseScheduler, LRScheduler, PerGroup, format_param};
use crate::optimizer::OptimAccess;
use std::f64::consts::PI;
use torch2rust_aten::{Dict, IValue};
use torch2rust_c10::{Result, torch_check_value, torch_error};

/// Pure SWALR formulas shared with the Python bindings.
pub mod formulas {
    use super::*;

    pub fn linear_anneal(t: f64) -> f64 {
        t
    }

    pub fn cosine_anneal(t: f64) -> f64 {
        (1.0 - (PI * t).cos()) / 2.0
    }

    pub fn get_initial_lr(lr: f64, swa_lr: f64, alpha: f64) -> f64 {
        if alpha == 1.0 { swa_lr } else { (lr - alpha * swa_lr) / (1.0 - alpha) }
    }

    pub fn swa_lr_get_lr(
        lrs: &[f64],
        swa_lrs: &[f64],
        step_count: i64,
        anneal_epochs: i64,
        strategy: AnnealStrategy,
    ) -> Vec<f64> {
        let mut step = step_count - 1;
        if anneal_epochs == 0 {
            step = step.max(1);
        }
        let denom = anneal_epochs.max(1) as f64;
        let prev_t = ((step - 1) as f64 / denom).clamp(0.0, 1.0);
        let t = (step as f64 / denom).clamp(0.0, 1.0);
        let (prev_alpha, alpha) = match strategy {
            AnnealStrategy::Cos => (cosine_anneal(prev_t), cosine_anneal(t)),
            AnnealStrategy::Linear => (linear_anneal(prev_t), linear_anneal(t)),
        };
        lrs.iter()
            .zip(swa_lrs)
            .map(|(&lr, &swa_lr)| {
                let prev_lr = get_initial_lr(lr, swa_lr, prev_alpha);
                swa_lr * alpha + prev_lr * (1.0 - alpha)
            })
            .collect()
    }
}

/// Options for [`SWALR`].
#[derive(Debug, Clone)]
pub struct SWALROpts {
    pub anneal_epochs: i64,
    pub anneal_strategy: AnnealStrategy,
    pub last_epoch: i64,
}

impl Default for SWALROpts {
    fn default() -> Self {
        SWALROpts {
            anneal_epochs: 10,
            anneal_strategy: AnnealStrategy::Cos,
            last_epoch: -1,
        }
    }
}

/// Anneals the learning rate in each parameter group to a fixed SWA value.
#[derive(Debug, Clone)]
pub struct SWALR {
    base: BaseScheduler,
    pub anneal_epochs: i64,
    pub anneal_strategy: AnnealStrategy,
}

impl SWALR {
    #[track_caller]
    pub fn new(
        optimizer: &mut dyn OptimAccess,
        swa_lr: impl Into<PerGroup>,
        opts: SWALROpts,
    ) -> Self {
        Self::try_new(optimizer, swa_lr, opts).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(
        optimizer: &mut dyn OptimAccess,
        swa_lr: impl Into<PerGroup>,
        opts: SWALROpts,
    ) -> Result<Self> {
        let n = optimizer.num_groups();
        let swa_lrs = format_param("swa_lr", n, swa_lr.into())?;
        for (i, &v) in swa_lrs.iter().enumerate() {
            optimizer.set_group_extra(i, "swa_lr", v.into());
        }
        torch_check_value!(
            opts.anneal_epochs >= 0,
            "anneal_epochs must be equal or greater than 0, got {}",
            opts.anneal_epochs
        );
        let base = BaseScheduler::init(optimizer, opts.last_epoch)?;
        let mut sched = SWALR {
            base,
            anneal_epochs: opts.anneal_epochs,
            anneal_strategy: opts.anneal_strategy,
        };
        sched.initial_step(optimizer)?;
        Ok(sched)
    }

    fn compute(&self, base: &BaseScheduler, optimizer: &dyn OptimAccess) -> Result<Vec<f64>> {
        let n = optimizer.num_groups();
        let mut swa_lrs = Vec::with_capacity(n);
        for i in 0..n {
            swa_lrs.push(
                optimizer
                    .group_extra(i, "swa_lr")
                    .ok_or_else(|| torch_error!(Key, "'swa_lr'"))?
                    .try_to_double()?,
            );
        }
        Ok(formulas::swa_lr_get_lr(
            &optimizer.lrs(),
            &swa_lrs,
            base.step_count,
            self.anneal_epochs,
            self.anneal_strategy,
        ))
    }
}

impl LRScheduler for SWALR {
    fn try_step(&mut self, optimizer: &mut dyn OptimAccess) -> Result<()> {
        let mut base = self.base.clone();
        base.run_step(optimizer, None, |b, opt, _| self.compute(b, opt))?;
        self.base = base;
        Ok(())
    }

    fn try_step_epoch(&mut self, optimizer: &mut dyn OptimAccess, epoch: Option<i64>) -> Result<()> {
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
        d.insert("anneal_epochs", IValue::Int(self.anneal_epochs));
        d.insert("_anneal_strategy", IValue::from(self.anneal_strategy.as_str()));
        d
    }

    fn try_load_state_dict(&mut self, state_dict: &Dict) -> Result<()> {
        self.base.load_from_dict(state_dict)?;
        if let Some(v) = state_dict.get("anneal_epochs") {
            self.anneal_epochs = v.try_to_int()?;
        }
        if let Some(v) = state_dict.get("_anneal_strategy") {
            self.anneal_strategy = AnnealStrategy::from_str(v.try_to_str()?)?;
        }
        Ok(())
    }
}
