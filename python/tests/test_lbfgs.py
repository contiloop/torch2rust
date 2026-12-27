# SPDX-License-Identifier: BSD-3-Clause
"""LBFGS closure counts, line search, history and cross-package checkpoints."""

import io
import inspect
import warnings

import pytest
import torch


CASES = [
    ("float64", dict(max_iter=1, lr=0.25, history_size=3)),
    ("float64", dict(max_iter=3, lr=0.5, max_eval=2, history_size=2)),
    ("float64", dict(max_iter=3, lr=4.0, line_search_fn="strong_wolfe", history_size=4)),
    ("float64", dict(max_iter=2, max_eval=4, lr=0.01, line_search_fn="strong_wolfe")),
    ("float32", dict(max_iter=1, lr=0.25, history_size=2)),
    ("complex128", dict(max_iter=2, lr=0.5, history_size=3)),
    ("complex128", dict(max_iter=3, lr=4.0, line_search_fn="strong_wolfe")),
]


def start(m, dtype, opts, data=None):
    if data is None:
        values = [1.25 + 0.5j, -0.75 - 0.25j] if dtype.startswith("complex") else [1.25, -0.75]
        params = [m.tensor(values, dtype=getattr(m, dtype), requires_grad=True) for _ in range(2)]
        return params, m.optim.LBFGS(params, **opts)
    params, state = m.load(io.BytesIO(data), weights_only=True)
    for p in params:
        p.requires_grad_()
    opt = m.optim.LBFGS(params)
    opt.load_state_dict(state)
    return params, opt


def advance(m, params, opt):
    calls = []

    def closure():
        assert m.is_grad_enabled()
        opt.zero_grad()
        x = m.view_as_real(params[0]) if params[0].is_complex() else params[0]
        loss = (x[0].square() + 3 * x[1].square()).sum()
        loss.backward()
        calls.append(loss)
        return loss

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Converting a tensor with requires_grad=True.*")
        with m.no_grad():
            result = opt.step(closure)
    assert calls[0] is result
    p = params[0].detach()
    return len(calls), result.detach(), m.view_as_real(p) if p.is_complex() else p, opt.state_dict()


def save(m, params, opt):
    f = io.BytesIO()
    m.save(([p.detach() for p in params], opt.state_dict()), f)
    return f.getvalue()


@pytest.mark.parametrize("dtype,opts", CASES)
def test_lbfgs(dtype, opts):
    import torch2rust
    from compare import check

    ref = start(torch, dtype, opts)
    own = start(torch2rust, dtype, opts)
    check(ref[1].state_dict(), own[1].state_dict())
    for i in range(12):
        check(advance(torch, *ref), advance(torch2rust, *own))
        if i in (3, 7):
            a, b = save(torch, *ref), save(torch2rust, *own)
            own = start(torch2rust, dtype, opts, a)
            ref = start(torch, dtype, opts, b)
            check(ref[1].state_dict(), own[1].state_dict())


def diagnostics(m):
    p, q = m.ones(2), m.ones(3)
    cls = m.optim.LBFGS
    errors = []
    for params, opts in [([p], dict(lr=-0.5)), ([p], dict(lr=m.ones(2))),
                         ([dict(params=[p]), dict(params=[q])], {})]:
        with pytest.raises(ValueError) as exc:
            cls(params, **opts)
        errors.append(str(exc.value))
    p.grad = m.ones_like(p)
    opt = cls([p], line_search_fn="invalid")
    with pytest.raises(RuntimeError) as exc:
        opt.step(lambda: 1.0)
    errors.append(str(exc.value))
    opt = cls([p])
    opt.add_param_group(dict(params=[q]))
    with pytest.raises(AssertionError) as exc:
        opt.step(lambda: 1.0)
    errors.append(str(exc.value))
    signature = [(k, v.kind.name, v.default) for k, v in inspect.signature(cls).parameters.items()]
    return signature, cls([p]).defaults, errors


def test_diagnostics():
    import torch2rust

    assert diagnostics(torch) == diagnostics(torch2rust)


def tensor_rate(m):
    p = m.tensor([2.0, -1.0], dtype=m.float64)
    rate = m.tensor([0.3], dtype=m.float32)
    opt = m.optim.LBFGS([p], lr=rate, max_iter=1, history_size=2)

    def closure():
        p.grad = p.clone()
        return p.square().sum().item() / 2

    for i in range(12):
        if i == 4:
            rate.fill_(0.125)
        loss = opt.step(closure)
        yield loss, p, opt.state_dict()


def test_tensor_rate():
    import torch2rust
    from compare import check

    for ref, own in zip(tensor_rate(torch), tensor_rate(torch2rust), strict=True):
        check(ref, own)


def closure_error(m):
    p = m.ones(2)
    opt = m.optim.LBFGS([p])
    error = LookupError("bad closure")

    def closure():
        raise error

    with pytest.raises(LookupError) as exc:
        opt.step(closure)
    assert exc.value is error
    return opt.state_dict()


def test_closure_error():
    import torch2rust
    from compare import check

    check(closure_error(torch), closure_error(torch2rust))
