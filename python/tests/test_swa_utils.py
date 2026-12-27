# SPDX-License-Identifier: BSD-3-Clause
"""Compare SWA checkpoints, callbacks and recalibration against PyTorch."""

import io
import warnings

import pytest
import torch


def average(m, mode, buffers, device="cpu", checkpoint=None):
    swa = m.optim.swa_utils
    calls = []

    class Model(m.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = m.nn.Parameter(m.tensor([2.0, 3.0]))
            self.register_buffer("scale", m.tensor([1.0]))
            self.register_buffer("count", m.tensor(1))

        def forward(self, x, *, offset):
            return x * self.weight + self.scale + offset

    def multi(dst, src, n):
        calls.append((len(dst), str(dst[0].dtype), n.item(), dst[0].requires_grad))
        swa.get_ema_multi_avg_fn(0.25)(dst, src, n)

    opts = {
        "default": {},
        "single": {"avg_fn": swa.get_ema_avg_fn(0.25)},
        "multi": {"multi_avg_fn": multi},
    }[mode]
    model = Model()
    avg = swa.AveragedModel(model, device=device, use_buffers=buffers, **opts)
    for i in range(4):
        with m.no_grad():
            model.weight.add_(i + 1)
            model.scale.add_(2 * i)
            model.count.add_(3)
        if i == 2:
            saved = io.BytesIO()
            m.save(avg.state_dict(), saved)
            avg = swa.AveragedModel(model, device=device, use_buffers=buffers, **opts)
            avg.load_state_dict(m.load(io.BytesIO(checkpoint or saved.getvalue()), weights_only=True))
        avg.update_parameters(model)
    return (avg.state_dict(), avg(m.ones(2, device=device), offset=3), calls, model.weight), saved.getvalue()


def calibrate(m):
    bn = m.nn.BatchNorm1d(2, momentum=0.35)
    avg = m.optim.swa_utils.AveragedModel(bn).eval()
    data = m.tensor([[2., 4.], [4., 8.], [6., 12.]])
    batches = [(data, None), [data[:2]], data + 2]
    m.optim.swa_utils.update_bn(iter(batches), avg, device="cpu")
    empty = iter(batches)
    m.optim.swa_utils.update_bn(empty, m.nn.Linear(2, 1))
    return avg.state_dict(), avg.training, avg.module.training, avg.module.momentum, next(empty)


def helpers(m):
    swa = m.optim.swa_utils
    a = m.tensor([1., 4.], dtype=m.float64, requires_grad=True)
    b = m.tensor([8., -5.], dtype=m.float64)
    values = []
    for n in (2, m.tensor(2)):
        values.extend([swa.get_swa_avg_fn()(a, b, n), swa.get_ema_avg_fn()(a, b, n)])
        for fn in (swa.get_swa_multi_avg_fn(), swa.get_ema_multi_avg_fn()):
            x = a.clone().detach().requires_grad_()
            values.extend([fn([x], [b], n), x])
        with pytest.raises(RuntimeError):
            swa.get_swa_multi_avg_fn()([m.tensor(1)], [m.tensor(2)], n)
    for factory in (swa.get_ema_avg_fn, swa.get_ema_multi_avg_fn):
        with pytest.raises(ValueError):
            factory(-0.01)
    with pytest.raises(AssertionError):
        swa.AveragedModel(m.nn.Linear(2, 1), avg_fn=print, multi_avg_fn=print)
    return values


@pytest.mark.parametrize("mode", ["default", "single", "multi"])
@pytest.mark.parametrize("buffers", [False, True])
def test_average(mode, buffers):
    import torch2rust
    from compare import check

    expected, checkpoint = average(torch, mode, buffers)
    for saved in (None, checkpoint):
        actual, _ = average(torch2rust, mode, buffers, checkpoint=saved)
        check(expected, actual)


@pytest.mark.parametrize("run", [helpers, calibrate])
def test_utilities(run):
    import torch2rust
    from compare import check

    with warnings.catch_warnings(record=True) as expected:
        reference = run(torch)
    with warnings.catch_warnings(record=True) as actual:
        result = run(torch2rust)
    check(reference, result)
    assert [w.category for w in expected] == [w.category for w in actual]


def test_mps_destination():
    import torch2rust
    from compare import both_have_mps, check

    if not both_have_mps():
        pytest.skip("MPS required in both libraries")
    check(average(torch, "default", True, "mps")[0],
          average(torch2rust, "default", True, "mps")[0])


def schedule(m, strategy, resume):
    model = m.nn.Linear(1, 1)
    avg = m.optim.swa_utils.AveragedModel(model)

    def build():
        opt = m.optim.SGD(model.parameters(), lr=0.32, momentum=0.8)
        scheduler = m.optim.swa_utils.SWALR(opt, 0.02, anneal_epochs=7, anneal_strategy=strategy)
        return opt, scheduler

    opt, scheduler = build()
    rates = []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for step in range(10):
            if step == 4 and resume:
                state = opt.state_dict(), scheduler.state_dict(), avg.state_dict()
                opt, scheduler = build()
                scheduler.load_state_dict(state[1])
                opt.load_state_dict(state[0])
                avg = m.optim.swa_utils.AveragedModel(model)
                avg.load_state_dict(state[2])
            if step:
                for param in model.parameters():
                    param.grad = m.ones_like(param)
                opt.step()
            avg.update_parameters(model)
            scheduler.step()
            rates.append(opt.param_groups[0]["lr"])
    return rates, [(w.category, str(w.message)) for w in seen], avg.n_averaged.item()


@pytest.mark.parametrize("strategy", ["cos", "linear"])
def test_schedule_resume(strategy):
    import torch2rust

    expected, warnings_ref, count = schedule(torch, strategy, False)
    for m in (torch, torch2rust):
        rates, messages, n = schedule(m, strategy, True)
        torch.testing.assert_close(torch.tensor(rates, dtype=torch.float64),
                                   torch.tensor(expected, dtype=torch.float64),
                                   atol=1e-7, rtol=1e-7)
        assert messages == warnings_ref
        assert n == count
