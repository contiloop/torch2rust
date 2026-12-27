# SPDX-License-Identifier: BSD-3-Clause
"""Dense LOBPCG, including partially converged iterates and the implicit derivative."""

import pytest
import torch
import torch2rust

from compare import from_torch, to_torch


def run(m, options, batch=False, generalized=False, grad=False, track=False):
    def convert(t):
        return t if m is torch else from_torch(t)

    g = torch.Generator().manual_seed(93)
    raw = torch.randn((2, 9, 9) if batch else (9, 9), generator=g, dtype=torch.float64)
    a = convert(raw.mT @ raw + torch.eye(9)).requires_grad_(grad)
    x = convert(torch.randn((*raw.shape[:-1], 2), generator=g, dtype=raw.dtype))
    b = convert(torch.diag(torch.linspace(1, 2, 9, dtype=raw.dtype))) if generalized else None
    steps = []

    def tracker(worker):
        steps.append((worker.ivars["istep"], tuple(worker.S.shape), worker.ivars["converged_end"],
                      worker.iparams["n"], worker.bparams["largest"], tuple(worker.tvars["rerr"].shape)))
        if len(steps) == 3:
            worker.bvars["force_stop"] = True

    kw = options.copy()
    if kw.pop("precondition", False):
        kw["iK"] = m.eye(9, dtype=a.dtype)
    if not kw.pop("random", False):
        kw["X"] = x
    with m.random.fork_rng(devices=[]):
        m.manual_seed(601)
        d, u = m.lobpcg(A=a, B=b, tracker=tracker if track else None, **kw)
    residual = a @ u - (u if b is None else b @ u) * d.unsqueeze(-2)
    result = [d, u @ u.mT, residual.square().sum(dim=-2).sqrt(), x @ x.mT]
    if grad:
        (d.sum() + u[..., 0, :].square().sum()).backward()
        result.append(a.grad)
    return steps, [to_torch(t) for t in result]


@pytest.mark.parametrize("options,extra", [
    ({"k": 2, "tol": 1e-11}, {"grad": True}),
    ({"k": 1, "largest": False, "tol": 1e-11}, {"batch": True, "grad": True}),
    ({"method": "basic", "niter": 3, "precondition": True}, {"generalized": True}),
    ({"method": "ortho", "niter": 1}, {}),
    ({"k": 1, "random": True, "n": 1, "niter": 3}, {}),
    ({"niter": 4, "ortho_iparams": {"ortho_i_max": 2},
      "ortho_fparams": {"ortho_tol": 1e-9}, "ortho_bparams": {"ortho_use_drop": True}},
     {"generalized": True}),
    ({"largest": False}, {"track": True}),
])
def test_lobpcg(options, extra):
    steps, expected = run(torch, options, **extra)
    actual_steps, actual = run(torch2rust, options, **extra)
    assert steps == actual_steps
    torch.testing.assert_close(actual, expected)


def errors(m):
    a = m.eye(6, dtype=m.float64)
    for call in (
        lambda: m.lobpcg(a[:, :4]),
        lambda: m.lobpcg(a, B=a[:3, :3]),
        lambda: m.lobpcg(a, k=3),
        lambda: m.lobpcg(a, k=0, niter=1),
        lambda: m.lobpcg(a, X=a[:4, :1]),
        lambda: run(m, {"k": 1, "niter": 3}, generalized=True, grad=True),
    ):
        with pytest.raises((AssertionError, ValueError, ZeroDivisionError)) as err:
            call()
        yield err.type, str(err.value)


def test_errors():
    assert list(errors(torch2rust)) == list(errors(torch))


def tracker_history(m, method):
    gen = torch.Generator().manual_seed(116)
    raw = torch.randn(2, 9, 9, dtype=torch.float64, generator=gen)
    a = raw.mT @ raw + torch.eye(9)
    x = torch.randn(2, 9, 2, dtype=torch.float64, generator=gen)
    if m is not torch:
        a, x = from_torch(a), from_torch(x)
    workers = {}
    history = []

    def track(w):
        i = w.iparams["batch_index"]
        previous = workers.setdefault(i, (w, w.ivars, w.fvars, w.bvars, w.tvars))
        assert all(old is new for old, new in zip(previous, (w, w.ivars, w.fvars, w.bvars, w.tvars)))
        assert w.tracker is track
        assert w.method == method
        assert w.B is None and w.iK is None
        w.bvars["visited"] = w.ivars["istep"] == 1 or w.bvars["visited"]
        history.append((dict(w.iparams), dict(w.fparams), dict(w.bparams), dict(w.ivars),
                        dict(w.fvars), dict(w.bvars), to_torch(w.tvars["rerr"]).clone(),
                        to_torch(w.R).clone()))
        if w.ivars["istep"] == 2:
            w.bvars["force_stop"] = True

    m.lobpcg(a, X=x, method=method, niter=8, tracker=track,
             ortho_iparams={"ortho_i_max": 2, "label": 7},
             ortho_fparams={"ortho_tol": 1e-7}, ortho_bparams={"ortho_use_drop": True})
    assert workers[0][0] is not workers[1][0]
    return history


@pytest.mark.parametrize("method", ["basic", "ortho"])
def test_tracker_state(method):
    expected = tracker_history(torch, method)
    actual = tracker_history(torch2rust, method)
    for lhs, rhs in zip(actual, expected, strict=True):
        # Residual columns may change sign along with their Ritz vectors.
        torch.testing.assert_close(lhs[:-1], rhs[:-1])
        torch.testing.assert_close(lhs[-1].abs(), rhs[-1].abs())


def test_tracker_exception():
    def stop(worker):
        raise LookupError(worker.ivars["istep"])

    for m in (torch, torch2rust):
        with pytest.raises(LookupError) as caught:
            m.lobpcg(m.eye(6), X=m.ones(6, 1), tracker=stop)
        assert caught.value.args == (1,)
