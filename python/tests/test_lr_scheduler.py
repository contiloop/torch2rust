# SPDX-License-Identifier: BSD-3-Clause
"""``torch.optim.lr_scheduler`` and ``SWALR``: 200-step parity, mid-run restore, custom subclasses, warnings, errors."""

import warnings

import pytest
import torch
import torch2rust
from compare import MODULES, TOLERANCES, check, same
from suite import compare_all


def test_schedules_200_steps():
    compare_all("optim_lr_scheduler", tolerance=TOLERANCES["torch.float64"])


def test_custom_subclass():
    def run(m):
        p = m.nn.Parameter(m.zeros(2))
        opt = m.optim.SGD([p], lr=0.1)

        class CustomLR(m.optim.lr_scheduler.LRScheduler):
            def __init__(self, optimizer, scale=0.9, last_epoch=-1):
                self.scale = scale
                super().__init__(optimizer, last_epoch)

            def get_lr(self):
                return [base_lr * (self.scale**self.last_epoch) for base_lr in self.base_lrs]

        sched = CustomLR(opt, scale=0.8)
        lrs = [sched.get_last_lr()]
        for _ in range(10):
            opt.step()
            sched.step()
            lrs.append(sched.get_last_lr())
        sd = sched.state_dict()
        opt2 = m.optim.SGD([m.nn.Parameter(m.zeros(2))], lr=0.1)
        sched2 = CustomLR(opt2, scale=0.8)
        sched2.load_state_dict(sd)
        for _ in range(5):
            opt2.step()
            sched2.step()
            lrs.append(sched2.get_last_lr())
        return lrs

    same(run, works=True)


def test_warnings_category_and_text():
    def collect(m, scenario):
        p = m.nn.Parameter(m.zeros(2))
        opt = m.optim.SGD([p], lr=0.1)
        sched = m.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if scenario == "before_opt":
                sched.step()
                sched.step()
            elif scenario == "normal":
                opt.step()
                sched.step()
            elif scenario == "epoch_arg":
                opt.step()
                sched.step(3)
            elif scenario == "get_lr_outside":
                sched.get_lr()
            elif scenario == "overridden_step":
                opt.step = lambda *a, **kw: None
                sched.step()
        return [(w.category.__name__, str(w.message)) for w in caught]

    for scenario in ("before_opt", "normal", "epoch_arg", "get_lr_outside", "overridden_step"):
        expected = collect(torch, scenario)
        actual = collect(torch2rust, scenario)
        assert actual == expected, f"{scenario}: {actual!r} != {expected!r}"


def test_closed_form_and_fractional_epoch():
    def run(m):
        out = []
        for make in [
            lambda opt: m.optim.lr_scheduler.StepLR(opt, 10, 0.5),
            lambda opt: m.optim.lr_scheduler.MultiStepLR(opt, [5, 10, 10], 0.2),
            lambda opt: m.optim.lr_scheduler.ConstantLR(opt, 0.25, 8),
            lambda opt: m.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, 10),
            lambda opt: m.optim.lr_scheduler.ExponentialLR(opt, 0.9),
            lambda opt: m.optim.lr_scheduler.PolynomialLR(opt, 10, 2.0),
            lambda opt: m.optim.lr_scheduler.CosineAnnealingLR(opt, 10, 1e-4),
        ]:
            p = m.nn.Parameter(m.zeros(2))
            opt = m.optim.SGD([p], lr=0.1)
            sched = make(opt)
            opt.step()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sched.step(7)
            out.append(sched.get_last_lr())
        # CosineAnnealingWarmRestarts with fractional epochs
        p = m.nn.Parameter(m.zeros(2))
        opt = m.optim.SGD([p], lr=0.1)
        sched = m.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2, eta_min=1e-4)
        for ep in [0.5, 2.25, 10.0, 15.5, 31.75]:
            sched.step(ep)
            out.append(sched.get_last_lr())
        return out

    same(run, works=True)


def test_callable_object_state_dict():
    def run(m):
        class ScaleObj:
            def __init__(self, k):
                self.k = k

            def __call__(self, x):
                return self.k ** x

        p = m.nn.Parameter(m.zeros(2))
        opt = m.optim.SGD([p], lr=0.1, momentum=0.9)
        sched = m.optim.lr_scheduler.LambdaLR(opt, ScaleObj(0.9))
        for _ in range(5):
            opt.step()
            sched.step()
        sd = sched.state_dict()
        opt2 = m.optim.SGD([m.nn.Parameter(m.zeros(2))], lr=0.1, momentum=0.9)
        sched2 = m.optim.lr_scheduler.LambdaLR(opt2, ScaleObj(0.1))
        sched2.load_state_dict(sd)
        opt2.step()
        sched2.step()
        return sched2.get_last_lr(), sched2.lr_lambdas[0].k

    same(run, works=True)


@pytest.mark.parametrize(
    "make",
    [
        lambda m: m.optim.lr_scheduler.StepLR("not_an_opt", 10),
        lambda m: m.optim.lr_scheduler.ConstantLR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), factor=1.5),
        lambda m: m.optim.lr_scheduler.LinearLR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), start_factor=0.0),
        lambda m: m.optim.lr_scheduler.LinearLR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), end_factor=-0.1),
        lambda m: m.optim.lr_scheduler.CosineAnnealingWarmRestarts(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), T_0=0),
        lambda m: m.optim.lr_scheduler.CosineAnnealingWarmRestarts(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), T_0=5, T_mult=0),
        lambda m: m.optim.lr_scheduler.CyclicLR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), 0.01, 0.1, mode="bad"),
        lambda m: m.optim.lr_scheduler.OneCycleLR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), 0.1),
        lambda m: m.optim.lr_scheduler.OneCycleLR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), 0.1, total_steps=0),
        lambda m: m.optim.lr_scheduler.OneCycleLR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), 0.1, total_steps=10, anneal_strategy="bad"),
        lambda m: m.optim.lr_scheduler.ReduceLROnPlateau(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), factor=1.0),
        lambda m: m.optim.lr_scheduler.ReduceLROnPlateau(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), mode="bad"),
        lambda m: m.optim.lr_scheduler.ReduceLROnPlateau(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), threshold_mode="bad"),
        lambda m: m.optim.lr_scheduler.SequentialLR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), [], []),
        lambda m: m.optim.lr_scheduler.ChainedScheduler([]),
        lambda m: m.optim.swa_utils.SWALR(m.optim.SGD([m.nn.Parameter(m.zeros(1))]), 0.01, anneal_epochs=-1),
    ],
)
def test_errors(make):
    same(lambda m: type(make(m)).__name__)


@pytest.mark.parametrize("name", ["StepLR", "CosineAnnealingLR"])
@pytest.mark.parametrize("epoch", [None, 3])
def test_zero_period(name, epoch):
    for m in MODULES:
        opt = m.optim.SGD([m.nn.Parameter(m.zeros(1))])
        sched = getattr(m.optim.lr_scheduler, name)(opt, 0)
        opt.step()
        with warnings.catch_warnings(), pytest.raises(ZeroDivisionError):
            warnings.simplefilter("ignore")
            sched.step(epoch)


def test_missing_initial_lr():
    def message(m):
        opt = m.optim.SGD([m.nn.Parameter(m.zeros(1))])
        with pytest.raises(KeyError) as caught:
            m.optim.lr_scheduler.StepLR(opt, 2, last_epoch=1)
        return caught.value.args

    same(message, works=True)


@pytest.mark.parametrize("source,target", [MODULES, MODULES[::-1]])
def test_multisteplr_counter_save_load_both_directions(source, target):
    import collections
    import io

    def make(m, milestones, gamma):
        p = m.nn.Parameter(m.zeros(2))
        p.grad = m.ones_like(p)
        opt = m.optim.SGD([p], lr=0.1, momentum=0.9)
        return opt, m.optim.lr_scheduler.MultiStepLR(opt, milestones, gamma)

    def advance(opt, sched, steps):
        rates = []
        for _ in range(steps):
            opt.step()
            sched.step()
            rates.append((sched.get_last_lr()[0], opt.param_groups[0]["lr"]))
        return rates

    milestones = [2, 5, 5, 7]
    ref = make(torch, milestones, 0.5)
    expected = advance(*ref, 9)
    opt, sched = make(source, milestones, 0.5)
    rates = advance(opt, sched, 3)
    buf = io.BytesIO()
    source.save((opt.state_dict(), sched.state_dict()), buf)
    buf.seek(0)
    opt_state, sched_state = target.load(buf, weights_only=True)
    assert isinstance(sched_state["milestones"], collections.Counter)
    assert sched_state["milestones"] == ref[1].milestones
    opt, sched = make(target, [1], 0.1)
    opt.load_state_dict(opt_state)
    sched.load_state_dict(sched_state)
    rates.extend(advance(opt, sched, 6))
    assert rates == expected
    check(ref[0].state_dict()["state"], opt.state_dict()["state"])


@pytest.mark.parametrize("tensor_lr", [False, True])
@pytest.mark.parametrize("name", ["ConstantLR", "LinearLR", "PolynomialLR"])
def test_zero_divisor_at_update(name, tensor_lr):
    def run(m):
        lr = m.tensor(0.1, dtype=m.float64) if tensor_lr else 0.1
        opt = m.optim.SGD([m.nn.Parameter(m.zeros(1))], lr=lr)
        constant = name == "ConstantLR"
        options = dict(factor=0.0, total_iters=2) if constant else dict(total_iters=0)
        sched = getattr(m.optim.lr_scheduler, name)(opt, **options)
        if name == "PolynomialLR":
            with pytest.raises(ZeroDivisionError):
                sched.get_lr()
        opt.step()
        sched.step()
        rates = [sched.get_last_lr()]
        opt.step()
        with pytest.raises(ZeroDivisionError):
            sched.step(None if constant else 2)
        rates.append(sched.get_last_lr())
        if constant:
            sched.step(2)
            rates.append(sched.get_last_lr())
            with pytest.raises(ZeroDivisionError):
                m.optim.lr_scheduler.ConstantLR(opt, last_epoch=1, **options)
        return rates, sched.last_epoch, opt.param_groups[0]["lr"]

    same(run, works=True)


@pytest.mark.parametrize("last_epoch", [0, 1])
def test_initial_step_on_resume(last_epoch):
    def run(m):
        rates = []
        for name, kwargs in [
            ("StepLR", dict(step_size=2)),
            ("LinearLR", {}),
            ("ExponentialLR", dict(gamma=0.8)),
            ("PolynomialLR", {}),
            ("CosineAnnealingLR", dict(T_max=7)),
        ]:
            group = dict(params=[m.nn.Parameter(m.zeros(1))], lr=0.06, initial_lr=0.2)
            opt = m.optim.SGD([group])
            sched = getattr(m.optim.lr_scheduler, name)(opt, last_epoch=last_epoch, **kwargs)
            rates.append(sched.get_last_lr())
            opt.step()
            sched.step()
            rates.append(sched.get_last_lr())
        return m.tensor(rates, dtype=m.float64)

    same(run, works=True)


@pytest.mark.parametrize("sequential", [False, True])
def test_resume_before_milestone(sequential):
    def run(m, restore):
        def build(factor, gamma):
            opt = m.optim.SGD([m.nn.Parameter(m.zeros(1))], lr=0.1)
            lr = m.optim.lr_scheduler
            subs = [lr.ConstantLR(opt, factor, 4), lr.ExponentialLR(opt, gamma)]
            return opt, lr.SequentialLR(opt, subs, [4]) if sequential else lr.ChainedScheduler(subs)

        opt, sched = build(0.25, 0.8)
        rates = []
        for step in range(7):
            if restore and step == 2:
                opt_state, sched_state = opt.state_dict(), sched.state_dict()
                opt, sched = build(0.5, 0.9)
                opt.load_state_dict(opt_state)
                sched.load_state_dict(sched_state)
            opt.step()
            sched.step()
            rates.append([sched.get_last_lr()[0], opt.param_groups[0]["lr"]])
        return m.tensor(rates, dtype=m.float64)

    expected = run(torch, False)
    for m in MODULES:
        check(expected, run(m, True))


def test_plateau_metric_and_epoch_warnings():
    def collect(m):
        opt = m.optim.SGD([m.nn.Parameter(m.zeros(1))], lr=0.1)
        sched = m.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=0)
        previous = m.is_warn_always_enabled()
        m.set_warn_always(True)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sched.step(1.0)
                sched.step(m.tensor(1.0, requires_grad=True), epoch=2)
                sched.step(m.tensor(1.0))
            return [(w.category, str(w.message).split(" (Triggered internally at")[0]) for w in caught]
        finally:
            m.set_warn_always(previous)

    assert collect(torch2rust) == collect(torch)
