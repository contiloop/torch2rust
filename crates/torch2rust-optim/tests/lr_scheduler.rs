// SPDX-License-Identifier: BSD-3-Clause

//! Learning rate schedulers over 200 steps, with a break in the middle, chained and in sequence.

#[path = "../../torch2rust-nn/tests/support/mod.rs"]
mod support;

use serde_json::Value;
use std::str::FromStr;
use support::turn;
use torch2rust_aten::Tensor;
use torch2rust_c10::warnings;
use torch2rust_optim::lr_scheduler::{
    AnnealStrategy, ChainedScheduler, ConstantLR, CosineAnnealingLR, CosineAnnealingWarmRestarts,
    CyclicLR, CyclicLRMode, CyclicLROpts, CyclicLRScaleMode, ExponentialLR, LRScheduler, LambdaLR,
    LinearLR, MultiStepLR, MultiplicativeLR, OneCycleLR, OneCycleLROpts, PerGroup, PlateauMode,
    PolynomialLR, ReduceLROnPlateau, ReduceLROnPlateauOpts, SequentialLR, StepLR, ThresholdMode,
};
use torch2rust_optim::swa_utils::{SWALR, SWALROpts};
use torch2rust_optim::{Adam, AdamOpts, OptimAccess, ParamGroup, SGD, SGDOpts};
use torch2rust_parity::tensors::assert_close;
use torch2rust_parity::{Suite, Tolerance};

enum AnyOpt {
    Sgd(SGD),
    Adam(Adam),
}

impl AnyOpt {
    fn new(name: &str) -> Self {
        let p0 = Tensor::from_slice(&[0f32, 0.0], [2]).requires_grad_();
        let p1 = Tensor::from_slice(&[0f32, 0.0], [2]).requires_grad_();
        match name {
            "SGD" => {
                let g0 = ParamGroup::new(
                    [&p0],
                    SGDOpts { lr: 0.1, momentum: 0.9, ..Default::default() },
                );
                let g1 = ParamGroup::new(
                    [&p1],
                    SGDOpts { lr: 0.05, momentum: 0.9, ..Default::default() },
                );
                AnyOpt::Sgd(SGD::new([g0, g1], SGDOpts { momentum: 0.9, ..Default::default() }))
            }
            "Adam" => {
                let g0 = ParamGroup::new([&p0], AdamOpts { lr: 0.1, ..Default::default() });
                let g1 = ParamGroup::new([&p1], AdamOpts { lr: 0.05, ..Default::default() });
                AnyOpt::Adam(Adam::new([g0, g1], AdamOpts::default()))
            }
            other => panic!("unknown optimizer {other}"),
        }
    }

    fn access(&mut self) -> &mut dyn OptimAccess {
        match self {
            AnyOpt::Sgd(o) => o,
            AnyOpt::Adam(o) => o,
        }
    }

    fn step(&mut self) {
        match self {
            AnyOpt::Sgd(o) => o.step(),
            AnyOpt::Adam(o) => o.step(),
        }
    }

    fn lrs(&self) -> Vec<f64> {
        match self {
            AnyOpt::Sgd(o) => o.lrs(),
            AnyOpt::Adam(o) => o.lrs(),
        }
    }

    fn momentums(&self) -> Vec<f64> {
        match self {
            AnyOpt::Sgd(o) => o.param_groups().iter().map(|g| g.opts.momentum).collect(),
            AnyOpt::Adam(o) => o.param_groups().iter().map(|g| g.opts.betas.0).collect(),
        }
    }

    fn state_dict(&self) -> torch2rust_aten::Dict {
        match self {
            AnyOpt::Sgd(o) => o.state_dict(),
            AnyOpt::Adam(o) => o.state_dict(),
        }
    }

    fn load_state_dict(&mut self, d: &torch2rust_aten::Dict) {
        match self {
            AnyOpt::Sgd(o) => o.load_state_dict(d),
            AnyOpt::Adam(o) => o.load_state_dict(d),
        }
    }
}

fn per_group(v: &Value) -> PerGroup {
    if let Some(arr) = v.as_array() {
        PerGroup::List(arr.iter().map(|x| x.as_f64().unwrap()).collect())
    } else {
        PerGroup::Scalar(v.as_f64().unwrap())
    }
}

fn build_lr_scheduler(opt: &mut dyn OptimAccess, kind: &str, cfg: &Value) -> Box<dyn LRScheduler> {
    match kind {
        "LambdaLR" => {
            if cfg["mode"].as_str().unwrap() == "single" {
                Box::new(LambdaLR::new(opt, |e| 0.95f64.powi(e as i32)))
            } else {
                Box::new(
                    LambdaLR::try_new_per_group(
                        opt,
                        vec![
                            Box::new(|e| 0.95f64.powi(e as i32)),
                            Box::new(|e| 1.0 / (1.0 + 0.1 * e as f64)),
                        ],
                        -1,
                    )
                    .unwrap(),
                )
            }
        }
        "MultiplicativeLR" => {
            if cfg["mode"].as_str().unwrap() == "single" {
                Box::new(MultiplicativeLR::new(opt, |_| 0.98))
            } else {
                Box::new(
                    MultiplicativeLR::try_new_per_group(
                        opt,
                        vec![Box::new(|_| 0.98), Box::new(|_| 0.95)],
                        -1,
                    )
                    .unwrap(),
                )
            }
        }
        "StepLR" => Box::new(StepLR::new(
            opt,
            cfg["step_size"].as_i64().unwrap(),
            cfg["gamma"].as_f64().unwrap(),
        )),
        "MultiStepLR" => {
            let ms: Vec<i64> =
                cfg["milestones"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            Box::new(MultiStepLR::new(opt, ms, cfg["gamma"].as_f64().unwrap()))
        }
        "ConstantLR" => Box::new(ConstantLR::new(
            opt,
            cfg["factor"].as_f64().unwrap(),
            cfg["total_iters"].as_i64().unwrap(),
        )),
        "LinearLR" => Box::new(LinearLR::new(
            opt,
            cfg["start_factor"].as_f64().unwrap(),
            cfg["end_factor"].as_f64().unwrap(),
            cfg["total_iters"].as_i64().unwrap(),
        )),
        "ExponentialLR" => Box::new(ExponentialLR::new(opt, cfg["gamma"].as_f64().unwrap())),
        "PolynomialLR" => Box::new(PolynomialLR::new(
            opt,
            cfg["total_iters"].as_i64().unwrap(),
            cfg["power"].as_f64().unwrap(),
        )),
        "CosineAnnealingLR" => Box::new(CosineAnnealingLR::new(
            opt,
            cfg["T_max"].as_i64().unwrap(),
            cfg["eta_min"].as_f64().unwrap(),
        )),
        "CosineAnnealingWarmRestarts" => Box::new(CosineAnnealingWarmRestarts::new(
            opt,
            cfg["T_0"].as_i64().unwrap(),
            cfg["T_mult"].as_i64().unwrap(),
            cfg["eta_min"].as_f64().unwrap(),
        )),
        "CyclicLR" => {
            let mut opts = CyclicLROpts {
                step_size_up: cfg["step_size_up"].as_i64().unwrap(),
                step_size_down: cfg.get("step_size_down").and_then(|v| v.as_i64()),
                mode: CyclicLRMode::from_str(
                    cfg.get("mode").and_then(|v| v.as_str()).unwrap_or("triangular"),
                )
                .unwrap(),
                gamma: cfg.get("gamma").and_then(|v| v.as_f64()).unwrap_or(1.0),
                scale_mode: match cfg.get("scale_mode").and_then(|v| v.as_str()).unwrap_or("cycle")
                {
                    "iterations" => CyclicLRScaleMode::Iterations,
                    _ => CyclicLRScaleMode::Cycle,
                },
                cycle_momentum: cfg.get("cycle_momentum").and_then(|v| v.as_bool()).unwrap_or(true),
                base_momentum: cfg
                    .get("base_momentum")
                    .map(per_group)
                    .unwrap_or(PerGroup::Scalar(0.8)),
                max_momentum: cfg
                    .get("max_momentum")
                    .map(per_group)
                    .unwrap_or(PerGroup::Scalar(0.9)),
                ..Default::default()
            };
            if cfg.get("custom_scale").and_then(|v| v.as_bool()).unwrap_or(false) {
                opts.scale_fn = Some(Box::new(|x| 1.0 / (1.0 + 0.25 * x)));
            }
            Box::new(CyclicLR::new(
                opt,
                per_group(&cfg["base_lr"]),
                per_group(&cfg["max_lr"]),
                opts,
            ))
        }
        "OneCycleLR" => {
            let opts = OneCycleLROpts {
                total_steps: cfg.get("total_steps").and_then(|v| v.as_i64()),
                epochs: cfg.get("epochs").and_then(|v| v.as_i64()),
                steps_per_epoch: cfg.get("steps_per_epoch").and_then(|v| v.as_i64()),
                pct_start: cfg.get("pct_start").and_then(|v| v.as_f64()).unwrap_or(0.3),
                anneal_strategy: AnnealStrategy::from_str(
                    cfg.get("anneal_strategy").and_then(|v| v.as_str()).unwrap_or("cos"),
                )
                .unwrap(),
                cycle_momentum: cfg.get("cycle_momentum").and_then(|v| v.as_bool()).unwrap_or(true),
                base_momentum: cfg
                    .get("base_momentum")
                    .map(per_group)
                    .unwrap_or(PerGroup::Scalar(0.85)),
                max_momentum: cfg
                    .get("max_momentum")
                    .map(per_group)
                    .unwrap_or(PerGroup::Scalar(0.95)),
                div_factor: cfg.get("div_factor").and_then(|v| v.as_f64()).unwrap_or(25.0),
                final_div_factor: cfg
                    .get("final_div_factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1e4),
                three_phase: cfg.get("three_phase").and_then(|v| v.as_bool()).unwrap_or(false),
                last_epoch: -1,
            };
            Box::new(OneCycleLR::new(opt, per_group(&cfg["max_lr"]), opts))
        }
        "SequentialLR" => {
            let sub: Vec<Box<dyn LRScheduler>> = cfg["schedulers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| build_lr_scheduler(opt, s["kind"].as_str().unwrap(), &s["cfg"]))
                .collect();
            let ms: Vec<i64> =
                cfg["milestones"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            Box::new(SequentialLR::new(opt, sub, ms))
        }
        "ChainedScheduler" => {
            let sub: Vec<Box<dyn LRScheduler>> = cfg["schedulers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| build_lr_scheduler(opt, s["kind"].as_str().unwrap(), &s["cfg"]))
                .collect();
            Box::new(ChainedScheduler::new(opt, sub))
        }
        "SWALR" => {
            let opts = SWALROpts {
                anneal_epochs: cfg.get("anneal_epochs").and_then(|v| v.as_i64()).unwrap_or(10),
                anneal_strategy: AnnealStrategy::from_str(
                    cfg.get("anneal_strategy").and_then(|v| v.as_str()).unwrap_or("cos"),
                )
                .unwrap(),
                last_epoch: -1,
            };
            Box::new(SWALR::new(opt, per_group(&cfg["swa_lr"]), opts))
        }
        other => panic!("unknown scheduler {other}"),
    }
}

fn build_plateau(opt: &dyn OptimAccess, cfg: &Value) -> ReduceLROnPlateau {
    let opts = ReduceLROnPlateauOpts {
        mode: PlateauMode::from_str(cfg.get("mode").and_then(|v| v.as_str()).unwrap_or("min"))
            .unwrap(),
        factor: cfg.get("factor").and_then(|v| v.as_f64()).unwrap_or(0.1),
        patience: cfg.get("patience").and_then(|v| v.as_i64()).unwrap_or(10),
        threshold: cfg.get("threshold").and_then(|v| v.as_f64()).unwrap_or(1e-4),
        threshold_mode: ThresholdMode::from_str(
            cfg.get("threshold_mode").and_then(|v| v.as_str()).unwrap_or("rel"),
        )
        .unwrap(),
        cooldown: cfg.get("cooldown").and_then(|v| v.as_i64()).unwrap_or(0),
        min_lr: cfg.get("min_lr").map(per_group).unwrap_or(PerGroup::Scalar(0.0)),
        eps: cfg.get("eps").and_then(|v| v.as_f64()).unwrap_or(1e-8),
    };
    ReduceLROnPlateau::new(opt, opts)
}

fn metrics_series(steps: usize) -> Vec<f64> {
    (0..steps)
        .map(|i| {
            if i < 20 {
                10.0 - 0.1 * i as f64
            } else if i < 60 {
                8.1 + 0.00001 * (i % 3) as f64
            } else if i < 100 {
                8.0 - 0.05 * (i - 60) as f64
            } else if i < 150 {
                6.05 + 0.01 * (i as f64).sin()
            } else {
                6.05
            }
        })
        .collect()
}

#[test]
fn schedulers_match_pytorch_over_200_steps_and_restore() {
    let _turn = turn();
    let suite = Suite::load("optim_lr_scheduler");
    assert_eq!(suite.cases.len(), 27);
    let tol = Tolerance::cpu("float64");

    for case in &suite.cases {
        let kind = case.args["kind"].as_str().unwrap();
        let cfg = &case.args["cfg"];
        let opt_name = case.args["optimizer"].as_str().unwrap();
        let track_momentum = case.args["track_momentum"].as_bool().unwrap();
        let steps = case.args["steps"].as_u64().unwrap() as usize;
        let mid = steps / 2;

        let mut opt = AnyOpt::new(opt_name);
        let mut lrs = Vec::with_capacity((steps + 1) * 2);
        let mut moms = Vec::with_capacity((steps + 1) * 2);

        if kind == "ReduceLROnPlateau" {
            let metrics = metrics_series(steps);
            let mut sched = build_plateau(opt.access(), cfg);
            lrs.extend(opt.lrs());
            for &m in &metrics[..mid] {
                opt.step();
                sched.step(opt.access(), m);
                lrs.extend(opt.lrs());
            }
            // Save and restore in the middle!
            let opt_state = opt.state_dict();
            let sched_state = sched.state_dict();
            let mut opt2 = AnyOpt::new(opt_name);
            let mut sched2 = build_plateau(opt2.access(), cfg);
            opt2.load_state_dict(&opt_state);
            sched2.load_state_dict(&sched_state);
            for &m in &metrics[mid..] {
                opt2.step();
                sched2.step(opt2.access(), m);
                lrs.extend(opt2.lrs());
            }
        } else {
            let mut sched = build_lr_scheduler(opt.access(), kind, cfg);
            lrs.extend(opt.lrs());
            if track_momentum {
                moms.extend(opt.momentums());
            }
            for _ in 0..mid {
                opt.step();
                sched.step(opt.access());
                lrs.extend(opt.lrs());
                if track_momentum {
                    moms.extend(opt.momentums());
                }
            }
            // Save and restore in the middle!
            let opt_state = opt.state_dict();
            let sched_state = sched.state_dict();
            let mut opt2 = AnyOpt::new(opt_name);
            let mut sched2 = build_lr_scheduler(opt2.access(), kind, cfg);
            opt2.load_state_dict(&opt_state);
            sched2.load_state_dict(&sched_state);
            for _ in mid..steps {
                opt2.step();
                sched2.step(opt2.access());
                lrs.extend(opt2.lrs());
                if track_momentum {
                    moms.extend(opt2.momentums());
                }
            }
        }

        let got_lrs = Tensor::from_slice(&lrs, [(steps + 1) as i64, 2]);
        assert_close(&case.name, &got_lrs, &case.outputs[0], tol);
        if track_momentum {
            let got_moms = Tensor::from_slice(&moms, [(steps + 1) as i64, 2]);
            assert_close(&format!("{} momentum", case.name), &got_moms, &case.outputs[1], tol);
        }
    }
}

#[test]
fn warns_when_scheduler_step_precedes_optimizer_step() {
    let _turn = turn();
    let ((), pending) = warnings::collect(|| {
        let p = Tensor::from_slice(&[1f32, 2.0], [2]).requires_grad_();
        let mut opt = SGD::new([&p], SGDOpts { lr: 0.1, ..Default::default() });
        let mut sched = StepLR::new(&mut opt, 10, 0.1);
        // Call scheduler.step() before optimizer.step(): must emit PyTorch's warning.
        sched.step(&mut opt);
    });
    let ws: Vec<_> = pending.into_iter().filter_map(warnings::Pending::commit).collect();
    assert_eq!(ws.len(), 1);
    assert!(
        ws[0].message.contains("Detected call of `lr_scheduler.step()` before `optimizer.step()`"),
        "unexpected warning: {}",
        ws[0].message
    );
}

#[test]
fn zero_period_fails_on_the_first_update() {
    let _turn = turn();
    let mut opt = AnyOpt::new("SGD");
    let mut step = StepLR::new(opt.access(), 0, 0.1);
    let mut cosine = CosineAnnealingLR::new(opt.access(), 0, 0.0);
    opt.step();
    for scheduler in [&mut step as &mut dyn LRScheduler, &mut cosine] {
        assert!(scheduler.try_step(opt.access()).is_err());
        assert!(scheduler.try_step_epoch(opt.access(), Some(3)).is_err());
    }
}

#[test]
fn zero_divisors_fail_only_when_the_scheduler_uses_them() {
    let _turn = turn();
    let mut opt = AnyOpt::new("SGD");
    let mut constant = ConstantLR::new(opt.access(), 0.0, 2);
    opt.step();
    constant.step(opt.access());
    assert!(constant.try_step(opt.access()).is_err());
    constant.try_step_epoch(opt.access(), Some(2)).unwrap();
    assert!(ConstantLR::try_new(opt.access(), 0.0, 2, 1).is_err());

    let mut linear = LinearLR::new(opt.access(), 0.5, 1.0, 0);
    let mut polynomial = PolynomialLR::new(opt.access(), 0, 1.0);
    opt.step();
    for scheduler in [&mut linear as &mut dyn LRScheduler, &mut polynomial] {
        scheduler.step(opt.access());
        assert!(scheduler.try_step_epoch(opt.access(), Some(2)).is_err());
        assert!(scheduler.try_update_lr(opt.access(), Some(0)).is_err());
    }
}

#[test]
fn composite_schedulers_restore_before_the_first_milestone() {
    let _turn = turn();
    let suite = Suite::load("optim_lr_scheduler");
    for case in &suite.cases {
        let kind = case.args["kind"].as_str().unwrap();
        if !matches!(kind, "SequentialLR" | "ChainedScheduler") {
            continue;
        }
        let cfg = &case.args["cfg"];
        let mut opt = AnyOpt::new("SGD");
        let mut sched = build_lr_scheduler(opt.access(), kind, cfg);
        let mut rates = opt.lrs();
        let steps = case.args["steps"].as_u64().unwrap();
        for step in 0..steps {
            if step == 2 {
                let opt_state = opt.state_dict();
                let sched_state = sched.state_dict();
                opt = AnyOpt::new("SGD");
                sched = build_lr_scheduler(opt.access(), kind, cfg);
                opt.load_state_dict(&opt_state);
                sched.load_state_dict(&sched_state);
            }
            opt.step();
            sched.step(opt.access());
            rates.extend(opt.lrs());
        }
        let got = Tensor::from_slice(&rates, [(steps + 1) as i64, 2]);
        assert_close(&case.name, &got, &case.outputs[0], Tolerance::cpu("float64"));
    }
}
