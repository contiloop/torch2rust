# SPDX-License-Identifier: BSD-3-Clause
"""Adafactor and Muon updates and cross-package checkpoint exchange."""

import inspect
import io
import warnings
from importlib import import_module

import pytest
import torch

CASES = [
    ("Adafactor", {}),
    ("Adafactor", dict(foreach=False, maximize=True, weight_decay=0.03)),
    ("Adafactor", dict(foreach=True, maximize=True, eps=(1e-5, 0.02), d=1.2)),
    ("Muon", {}),
    ("Muon", dict(adjust_lr_fn="original", nesterov=False, ns_steps=3)),
    ("Muon", dict(adjust_lr_fn="match_rms_adamw", ns_coefficients=(3.4, -4.7, 2.0))),
]


def start(m, name, dtype, opts, data=None):
    cls = getattr(m.optim, name)
    if data is not None:
        params, state = m.load(io.BytesIO(data), weights_only=True)
        opt = cls([dict(params=[params[0]]), dict(params=params[1:])])
        opt.load_state_dict(state)
        return params, opt
    p = m.tensor([[0.5, -1.25, 0.25], [-0.5, 0.75, 1.5]], dtype=getattr(m, dtype))
    params = [p, p.t().clone()]
    if name == "Adafactor":
        params.extend([p[0].clone(), p.clone().reshape(1, 2, 3), p[0, 0].clone()])
    opt = cls([params[0]], **opts)
    opt.add_param_group(dict(params=params[1:], lr=m.tensor(0.015)))
    return params, opt


def advance(m, params, opt, i):
    if i == 3:
        opt.param_groups[1]["lr"].fill_(0.007)
    for j, p in enumerate(params):
        p.grad = None if j and i % 4 == 0 else (
            m.arange(p.numel(), dtype=p.dtype).reshape(p.shape) * 0.125 + ((i % 5) - 2) / 8
        )
    opt.step()
    return params, opt.state_dict()


def save(m, params, opt, legacy):
    state = opt.state_dict()
    if legacy:
        for values in state["state"].values():
            if "step" in values:
                values["step"] = int(values["step"].item())
    file = io.BytesIO()
    m.save((params, state), file)
    return file.getvalue()


@pytest.mark.parametrize("name,opts", CASES)
@pytest.mark.parametrize("dtype", ["float32", "float64", "bfloat16", "float16"])
def test_steps(name, opts, dtype):
    import torch2rust
    from compare import check

    args = name, dtype, opts
    ref = start(torch, *args)
    own = start(torch2rust, *args)
    check(ref[1].state_dict(), own[1].state_dict())
    for i in range(12):
        check(advance(torch, *ref, i), advance(torch2rust, *own, i))
        if i in (5, 8):
            a = save(torch, *ref, i == 8)
            b = save(torch2rust, *own, i == 8)
            ref = start(torch, *args, b)
            own = start(torch2rust, *args, a)
            check(ref[1].state_dict(), own[1].state_dict())


def diagnostics(m, name):
    cls = getattr(m.optim, name)
    p = m.ones(2, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cls([p, p])
    cases = [dict(lr=-0.1), dict(lr=m.ones(2)), dict(weight_decay=-0.1)]
    if name == "Adafactor":
        cases += [dict(beta2_decay=0.1), dict(d=0.1), dict(eps=(-0.1, 0.1)), dict(eps=(None, -0.1))]
    else:
        cases += [dict(momentum=-0.1), dict(adjust_lr_fn="unknown")]
    errors = []
    for opts in cases:
        with pytest.raises(ValueError) as exc:
            cls([p], **opts)
        errors.append(str(exc.value))
    if name == "Muon":
        with pytest.raises(ValueError) as exc:
            cls([m.ones(3)])
        errors.append(str(exc.value))
        for opts in (dict(ns_steps=100), dict(ns_coefficients=(1.0, 2.0))):
            opt = cls([p], **opts)
            p.grad = m.ones_like(p)
            with pytest.raises(ValueError) as exc:
                opt.step()
            errors.append(str(exc.value))
    signature = [(k, v.kind.name, v.default) for k, v in inspect.signature(cls).parameters.items()]
    return signature, cls([p]).defaults, errors, [(w.category.__name__, str(w.message)) for w in caught]


@pytest.mark.parametrize("name", ["Adafactor", "Muon"])
def test_diagnostics(name):
    import torch2rust

    assert diagnostics(torch, name) == diagnostics(torch2rust, name)


def functional(m, name, opts):
    fn = getattr(import_module(f"{m.__name__}.optim._{name.lower()}"), name.lower())
    p = m.ones(2, 3)
    opt = getattr(m.optim, name)([p], **opts)
    p.grad = m.ones_like(p)
    opt.step()
    state = opt.state[p]
    options = dict(opt.defaults, has_complex=False)
    if name == "Adafactor":
        options["eps1"], options["eps2"] = options.pop("eps")
        args = [[state["row_var"]], [state["col_var"]], [None], [state["step"]]]
    else:
        args = [[state["momentum_buffer"]]]
    for i in range(12):
        grad = m.arange(6, dtype=m.float32).reshape(2, 3) * 0.25 - i / 8
        assert fn([p], [grad], *args, **options) is None
    return p, state, p.grad


@pytest.mark.parametrize("name,opts", CASES)
def test_functional(name, opts):
    import torch2rust
    from compare import check

    check(functional(torch, name, opts), functional(torch2rust, name, opts))


def rejected_step(m, name, empty):
    p = m.ones(2, 0) if empty else m.ones(2, 3, dtype=m.complex64)
    opt = getattr(m.optim, name)([p])
    p.grad = m.ones_like(p)
    with pytest.raises(ZeroDivisionError if empty else RuntimeError) as exc:
        opt.step()
    return str(exc.value), opt.state_dict()


@pytest.mark.parametrize("name", ["Adafactor", "Muon"])
@pytest.mark.parametrize("empty", [True, False])
def test_rejected_step(name, empty):
    import torch2rust
    from compare import check

    check(rejected_step(torch, name, empty), rejected_step(torch2rust, name, empty))


def rejected_function(m, name):
    p = m.ones(2, 3)
    opts = getattr(m.optim, name)([p]).defaults.copy()
    fn = getattr(import_module(f"{m.__name__}.optim._{name.lower()}"), name.lower())
    if name == "Muon":
        with pytest.raises(RuntimeError) as exc:
            fn([p], [p], [m.zeros_like(p)], foreach=True, has_complex=False, **opts)
    else:
        opts["eps1"], opts["eps2"] = opts.pop("eps")
        with pytest.raises(AssertionError) as exc:
            fn([p], [p], [None], [None], [None], [m.tensor(0.0)], grad_scale=m.ones(1), **opts)
    return str(exc.value)


@pytest.mark.parametrize("name", ["Adafactor", "Muon"])
def test_rejected_function(name):
    import torch2rust

    assert rejected_function(torch, name) == rejected_function(torch2rust, name)
