# SPDX-License-Identifier: BSD-3-Clause
"""``torch.optim.lr_scheduler`` and ``SWALR``: 200-step parity, mid-run restore, custom subclasses, warnings, errors."""

import warnings

import pytest
import torch
import torch2rust
from compare import MODULES, check, same
from suite import compare_all


def test_schedules_200_steps():
    compare_all("optim_lr_scheduler")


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
            elif scenario == "epoch_arg":
                opt.step()
                sched.step(3)
            elif scenario == "get_lr_outside":
                sched.get_lr()
            elif scenario == "overridden_step":
                opt.step = lambda *a, **kw: None
                sched.step()
        return [(w.category.__name__, str(w.message)) for w in caught]

    for scenario in ("before_opt", "epoch_arg", "get_lr_outside", "overridden_step"):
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


def test_multisteplr_counter_save_load_both_directions():
    import collections
    import io

    p_pt = torch.nn.Parameter(torch.zeros(2))
    opt_pt = torch.optim.SGD([p_pt], lr=0.1)
    sched_pt = torch.optim.lr_scheduler.MultiStepLR(opt_pt, milestones=[2, 5, 5], gamma=0.5)
    for _ in range(3):
        opt_pt.step()
        sched_pt.step()

    # PyTorch -> torch2rust
    buf = io.BytesIO()
    torch.save(sched_pt.state_dict(), buf)
    loaded_t2r = torch2rust.load(io.BytesIO(buf.getvalue()), weights_only=True)
    assert isinstance(loaded_t2r["milestones"], collections.Counter)
    assert dict(loaded_t2r["milestones"]) == {2: 1, 5: 2}

    p_t2r = torch2rust.nn.Parameter(torch2rust.zeros(2))
    opt_t2r = torch2rust.optim.SGD([p_t2r], lr=0.1)
    sched_t2r = torch2rust.optim.lr_scheduler.MultiStepLR(opt_t2r, milestones=[1], gamma=0.1)
    sched_t2r.load_state_dict(loaded_t2r)
    opt_t2r.load_state_dict(torch2rust.load(io.BytesIO(io.BytesIO().getvalue()), weights_only=True)) if False else None

    # torch2rust -> PyTorch
    buf2 = io.BytesIO()
    torch2rust.save(sched_t2r.state_dict(), buf2)
    loaded_pt = torch.load(io.BytesIO(buf2.getvalue()), weights_only=True)
    assert isinstance(loaded_pt["milestones"], collections.Counter)
    assert dict(loaded_pt["milestones"]) == {2: 1, 5: 2}
    assert loaded_pt["last_epoch"] == sched_pt.last_epoch

