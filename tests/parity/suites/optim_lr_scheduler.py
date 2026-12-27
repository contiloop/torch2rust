# SPDX-License-Identifier: BSD-3-Clause
"""Learning rate schedulers over 200 steps, with a break in the middle, chained and in sequence.

Each ``schedule`` case runs ``STEPS`` (200) steps of a scheduler on an optimizer with two parameter groups
(initial lrs ``[0.1, 0.05]``). At ``MID`` (100), it saves ``state_dict()`` and continues on a fresh
optimizer + scheduler to verify that restoring in the middle produces identical rates.
Outputs are:
  - ``lrs``: float64 tensor of shape ``(STEPS + 1, num_groups)`` (initial lr at index 0, then after each step)
  - ``momentums`` (optional, when ``track_momentum`` is true): float64 tensor of shape ``(STEPS + 1, num_groups)``
"""

import math

import torch
from parity import Case

STEPS = 200
MID = 100
BASE_LRS = [0.1, 0.05]


def make_optimizer(opt_name="SGD"):
    p0 = torch.nn.Parameter(torch.zeros(2))
    p1 = torch.nn.Parameter(torch.zeros(2))
    groups = [{"params": [p0], "lr": BASE_LRS[0]}, {"params": [p1], "lr": BASE_LRS[1]}]
    if opt_name == "SGD":
        opt = torch.optim.SGD(groups, momentum=0.9)
    elif opt_name == "Adam":
        opt = torch.optim.Adam(groups)
    else:
        raise ValueError(opt_name)
    # Mark optimizer as stepped once so scheduler.step() does not warn in normal schedule tests.
    for p in (p0, p1):
        p.grad = torch.zeros_like(p)
    opt.step()
    return opt


def get_momentums(opt, opt_name):
    if opt_name == "Adam":
        return [float(g["betas"][0]) for g in opt.param_groups]
    return [float(g["momentum"]) for g in opt.param_groups]


def build_scheduler(opt, kind, cfg):
    lr_sched = torch.optim.lr_scheduler
    if kind == "LambdaLR":
        mode = cfg["mode"]
        if mode == "single":
            return lr_sched.LambdaLR(opt, lr_lambda=lambda e: 0.95**e)
        return lr_sched.LambdaLR(opt, lr_lambda=[lambda e: 0.95**e, lambda e: 1.0 / (1.0 + 0.1 * e)])
    if kind == "MultiplicativeLR":
        mode = cfg["mode"]
        if mode == "single":
            return lr_sched.MultiplicativeLR(opt, lr_lambda=lambda e: 0.98)
        return lr_sched.MultiplicativeLR(opt, lr_lambda=[lambda e: 0.98, lambda e: 0.95])
    if kind == "StepLR":
        return lr_sched.StepLR(opt, step_size=cfg["step_size"], gamma=cfg["gamma"])
    if kind == "MultiStepLR":
        return lr_sched.MultiStepLR(opt, milestones=cfg["milestones"], gamma=cfg["gamma"])
    if kind == "ConstantLR":
        return lr_sched.ConstantLR(opt, factor=cfg["factor"], total_iters=cfg["total_iters"])
    if kind == "LinearLR":
        return lr_sched.LinearLR(
            opt,
            start_factor=cfg["start_factor"],
            end_factor=cfg["end_factor"],
            total_iters=cfg["total_iters"],
        )
    if kind == "ExponentialLR":
        return lr_sched.ExponentialLR(opt, gamma=cfg["gamma"])
    if kind == "PolynomialLR":
        return lr_sched.PolynomialLR(opt, total_iters=cfg["total_iters"], power=cfg["power"])
    if kind == "CosineAnnealingLR":
        return lr_sched.CosineAnnealingLR(opt, T_max=cfg["T_max"], eta_min=cfg["eta_min"])
    if kind == "CosineAnnealingWarmRestarts":
        return lr_sched.CosineAnnealingWarmRestarts(
            opt, T_0=cfg["T_0"], T_mult=cfg["T_mult"], eta_min=cfg["eta_min"]
        )
    if kind == "CyclicLR":
        kwargs = {
            "base_lr": cfg["base_lr"],
            "max_lr": cfg["max_lr"],
            "step_size_up": cfg["step_size_up"],
            "step_size_down": cfg.get("step_size_down"),
            "mode": cfg.get("mode", "triangular"),
            "gamma": cfg.get("gamma", 1.0),
            "scale_mode": cfg.get("scale_mode", "cycle"),
            "cycle_momentum": cfg.get("cycle_momentum", True),
            "base_momentum": cfg.get("base_momentum", 0.8),
            "max_momentum": cfg.get("max_momentum", 0.9),
        }
        if cfg.get("custom_scale"):
            kwargs["scale_fn"] = lambda x: 1.0 / (1.0 + 0.25 * x)
        return lr_sched.CyclicLR(opt, **kwargs)
    if kind == "OneCycleLR":
        kwargs = {
            "max_lr": cfg["max_lr"],
            "pct_start": cfg.get("pct_start", 0.3),
            "anneal_strategy": cfg.get("anneal_strategy", "cos"),
            "cycle_momentum": cfg.get("cycle_momentum", True),
            "base_momentum": cfg.get("base_momentum", 0.85),
            "max_momentum": cfg.get("max_momentum", 0.95),
            "div_factor": cfg.get("div_factor", 25.0),
            "final_div_factor": cfg.get("final_div_factor", 1e4),
            "three_phase": cfg.get("three_phase", False),
        }
        if "total_steps" in cfg:
            kwargs["total_steps"] = cfg["total_steps"]
        else:
            kwargs["epochs"] = cfg["epochs"]
            kwargs["steps_per_epoch"] = cfg["steps_per_epoch"]
        return lr_sched.OneCycleLR(opt, **kwargs)
    if kind == "SequentialLR":
        sub = [build_scheduler(opt, s["kind"], s["cfg"]) for s in cfg["schedulers"]]
        return lr_sched.SequentialLR(opt, schedulers=sub, milestones=cfg["milestones"])
    if kind == "ChainedScheduler":
        sub = [build_scheduler(opt, s["kind"], s["cfg"]) for s in cfg["schedulers"]]
        return lr_sched.ChainedScheduler(sub, optimizer=opt)
    if kind == "ReduceLROnPlateau":
        return lr_sched.ReduceLROnPlateau(
            opt,
            mode=cfg.get("mode", "min"),
            factor=cfg.get("factor", 0.1),
            patience=cfg.get("patience", 10),
            threshold=cfg.get("threshold", 1e-4),
            threshold_mode=cfg.get("threshold_mode", "rel"),
            cooldown=cfg.get("cooldown", 0),
            min_lr=cfg.get("min_lr", 0),
            eps=cfg.get("eps", 1e-8),
        )
    if kind == "SWALR":
        return torch.optim.swa_utils.SWALR(
            opt,
            swa_lr=cfg["swa_lr"],
            anneal_epochs=cfg.get("anneal_epochs", 10),
            anneal_strategy=cfg.get("anneal_strategy", "cos"),
        )
    raise ValueError(kind)


def metrics_series(steps):
    # Deterministic non-monotonic series with plateaus, improvements, and regressions.
    out = []
    for i in range(steps):
        if i < 20:
            out.append(10.0 - 0.1 * i)
        elif i < 60:
            out.append(8.1 + 0.00001 * (i % 3))
        elif i < 100:
            out.append(8.0 - 0.05 * (i - 60))
        elif i < 150:
            out.append(6.05 + 0.01 * math.sin(i))
        else:
            out.append(6.05)
    return out


def run_schedule(kind, cfg, opt_name="SGD", track_momentum=False, steps=STEPS):
    opt = make_optimizer(opt_name)
    sched = build_scheduler(opt, kind, cfg)
    lrs = [[float(g["lr"]) for g in opt.param_groups]]
    moms = [get_momentums(opt, opt_name)] if track_momentum else []
    metrics = metrics_series(steps) if kind == "ReduceLROnPlateau" else None

    for step in range(steps):
        opt.step()
        if kind == "ReduceLROnPlateau":
            sched.step(metrics[step])
        else:
            sched.step()
        lrs.append([float(g["lr"]) for g in opt.param_groups])
        if track_momentum:
            moms.append(get_momentums(opt, opt_name))

    # Also verify restoring at MID reproduces the second half identically.
    mid = steps // 2
    opt2 = make_optimizer(opt_name)
    sched2 = build_scheduler(opt2, kind, cfg)
    for step in range(mid):
        opt2.step()
        if kind == "ReduceLROnPlateau":
            sched2.step(metrics[step])
        else:
            sched2.step()
    opt_state = opt2.state_dict()
    sched_state = sched2.state_dict()

    opt3 = make_optimizer(opt_name)
    sched3 = build_scheduler(opt3, kind, cfg)
    opt3.load_state_dict(opt_state)
    sched3.load_state_dict(sched_state)
    for step in range(mid, steps):
        opt3.step()
        if kind == "ReduceLROnPlateau":
            sched3.step(metrics[step])
        else:
            sched3.step()
        got = [float(g["lr"]) for g in opt3.param_groups]
        assert math.isclose(got[0], lrs[step + 1][0], rel_tol=1e-12, abs_tol=1e-15), (kind, step, got, lrs[step + 1])
        assert math.isclose(got[1], lrs[step + 1][1], rel_tol=1e-12, abs_tol=1e-15), (kind, step, got, lrs[step + 1])

    out = [torch.tensor(lrs, dtype=torch.float64)]
    if track_momentum:
        out.append(torch.tensor(moms, dtype=torch.float64))
    return out


def schedule_case(name, kind, cfg, opt_name="SGD", track_momentum=False, steps=STEPS):
    args = {
        "kind": kind,
        "cfg": cfg,
        "optimizer": opt_name,
        "track_momentum": track_momentum,
        "steps": steps,
    }
    return Case(name, "schedule", lambda: run_schedule(kind, cfg, opt_name, track_momentum, steps), args=args)


def cases():
    yield schedule_case("LambdaLR single", "LambdaLR", {"mode": "single"})
    yield schedule_case("LambdaLR list", "LambdaLR", {"mode": "list"})
    yield schedule_case("MultiplicativeLR single", "MultiplicativeLR", {"mode": "single"})
    yield schedule_case("MultiplicativeLR list", "MultiplicativeLR", {"mode": "list"})
    yield schedule_case("StepLR", "StepLR", {"step_size": 30, "gamma": 0.5})
    yield schedule_case("MultiStepLR", "MultiStepLR", {"milestones": [30, 80, 80, 150], "gamma": 0.2})
    yield schedule_case("ConstantLR", "ConstantLR", {"factor": 0.25, "total_iters": 40})
    yield schedule_case("LinearLR warmup", "LinearLR", {"start_factor": 0.1, "end_factor": 1.0, "total_iters": 50})
    yield schedule_case("LinearLR decay", "LinearLR", {"start_factor": 1.0, "end_factor": 0.1, "total_iters": 120})
    yield schedule_case("ExponentialLR", "ExponentialLR", {"gamma": 0.97})
    yield schedule_case("PolynomialLR", "PolynomialLR", {"total_iters": 150, "power": 1.5})
    yield schedule_case("CosineAnnealingLR", "CosineAnnealingLR", {"T_max": 80, "eta_min": 1e-4})
    yield schedule_case(
        "CosineAnnealingWarmRestarts T_mult=1",
        "CosineAnnealingWarmRestarts",
        {"T_0": 25, "T_mult": 1, "eta_min": 1e-4},
    )
    yield schedule_case(
        "CosineAnnealingWarmRestarts T_mult=2",
        "CosineAnnealingWarmRestarts",
        {"T_0": 15, "T_mult": 2, "eta_min": 1e-5},
    )
    yield schedule_case(
        "CyclicLR triangular SGD",
        "CyclicLR",
        {"base_lr": 0.01, "max_lr": [0.1, 0.05], "step_size_up": 20, "mode": "triangular"},
        opt_name="SGD",
        track_momentum=True,
    )
    yield schedule_case(
        "CyclicLR triangular2 Adam",
        "CyclicLR",
        {
            "base_lr": [0.001, 0.002],
            "max_lr": [0.01, 0.02],
            "step_size_up": 15,
            "step_size_down": 25,
            "mode": "triangular2",
        },
        opt_name="Adam",
        track_momentum=True,
    )
    yield schedule_case(
        "CyclicLR exp_range",
        "CyclicLR",
        {
            "base_lr": 0.01,
            "max_lr": 0.1,
            "step_size_up": 18,
            "mode": "exp_range",
            "gamma": 0.99,
            "cycle_momentum": False,
        },
    )
    yield schedule_case(
        "CyclicLR custom scale_fn",
        "CyclicLR",
        {
            "base_lr": 0.01,
            "max_lr": 0.1,
            "step_size_up": 20,
            "custom_scale": True,
            "scale_mode": "cycle",
            "cycle_momentum": True,
        },
        opt_name="SGD",
        track_momentum=True,
    )
    yield schedule_case(
        "OneCycleLR cos two_phase SGD",
        "OneCycleLR",
        {"max_lr": [0.1, 0.05], "total_steps": 201, "anneal_strategy": "cos"},
        opt_name="SGD",
        track_momentum=True,
        steps=200,
    )
    yield schedule_case(
        "OneCycleLR linear three_phase Adam",
        "OneCycleLR",
        {
            "max_lr": 0.05,
            "epochs": 10,
            "steps_per_epoch": 21,
            "pct_start": 0.25,
            "anneal_strategy": "linear",
            "three_phase": True,
        },
        opt_name="Adam",
        track_momentum=True,
        steps=200,
    )
    yield schedule_case(
        "SequentialLR warmup+cosine",
        "SequentialLR",
        {
            "schedulers": [
                {"kind": "LinearLR", "cfg": {"start_factor": 0.1, "end_factor": 1.0, "total_iters": 30}},
                {"kind": "CosineAnnealingLR", "cfg": {"T_max": 170, "eta_min": 1e-5}},
            ],
            "milestones": [30],
        },
    )
    yield schedule_case(
        "SequentialLR three-stage",
        "SequentialLR",
        {
            "schedulers": [
                {"kind": "ConstantLR", "cfg": {"factor": 0.2, "total_iters": 20}},
                {"kind": "LinearLR", "cfg": {"start_factor": 0.5, "end_factor": 1.0, "total_iters": 40}},
                {"kind": "ExponentialLR", "cfg": {"gamma": 0.98}},
            ],
            "milestones": [20, 60],
        },
    )
    yield schedule_case(
        "ChainedScheduler constant+exp",
        "ChainedScheduler",
        {
            "schedulers": [
                {"kind": "ConstantLR", "cfg": {"factor": 0.5, "total_iters": 30}},
                {"kind": "ExponentialLR", "cfg": {"gamma": 0.99}},
            ],
        },
    )
    yield schedule_case(
        "ReduceLROnPlateau min rel",
        "ReduceLROnPlateau",
        {"mode": "min", "factor": 0.5, "patience": 5, "cooldown": 3, "min_lr": [1e-4, 5e-5]},
    )
    yield schedule_case(
        "ReduceLROnPlateau max abs",
        "ReduceLROnPlateau",
        {"mode": "max", "factor": 0.2, "patience": 4, "threshold": 0.05, "threshold_mode": "abs", "min_lr": 1e-5},
    )
    yield schedule_case(
        "SWALR cos",
        "SWALR",
        {"swa_lr": [0.02, 0.01], "anneal_epochs": 20, "anneal_strategy": "cos"},
    )
    yield schedule_case(
        "SWALR linear anneal_epochs=0",
        "SWALR",
        {"swa_lr": 0.01, "anneal_epochs": 0, "anneal_strategy": "linear"},
    )
