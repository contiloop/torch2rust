# SPDX-License-Identifier: BSD-3-Clause
"""Call the standalone functions with caller-owned gradients and buffers."""

from importlib import import_module

import pytest
import torch


def function(m, name):
    module = import_module(f"{m.__name__}.optim.{name}")
    assert module.Tensor is m.Tensor
    if name == "adamw":
        assert module.Adam is m.optim.Adam
    else:
        assert module.Optimizer is m.optim.Optimizer
        assert module.DeviceDict is import_module(f"{m.__name__}.optim.optimizer").DeviceDict
        if name == "adam":
            assert module.DeviceDtypeDict is import_module(f"{m.__name__}.optim.optimizer").DeviceDtypeDict
    return getattr(module, name)


def steps(m, name, dtype, foreach, fused, extra):
    fn = function(m, name)
    p = m.tensor([0.75, -0.5, 1.5], dtype=getattr(m, dtype))
    zeros = lambda: [m.zeros_like(p)]
    options = dict(lr=0.012, maximize=extra, foreach=foreach, fused=fused, weight_decay=0.02 if extra else 0.0)
    if name == "sgd":
        args = [[None]]
        options.update(momentum=0.8, dampening=0.0, nesterov=True)
    else:
        args = [zeros(), zeros(), zeros() if extra else [], [m.tensor(0.0)]]
        options.update(beta1=0.82, beta2=0.95, amsgrad=extra, eps=1e-5)
        if name == "adam":
            options["decoupled_weight_decay"] = extra
    if not foreach and not fused:
        options["lr"] = m.tensor(options["lr"])
    for i in range(12):
        if i == 4 and isinstance(options["lr"], m.Tensor):
            options["lr"].fill_(0.008)
        if fused and extra:
            options.update(grad_scale=m.tensor(2.0), found_inf=m.tensor(float(i == 5)))
        g = m.tensor([i / 8 - 0.5, 0.25, -0.125], dtype=p.dtype)
        assert fn([p], [g], *args, **options) is None
        yield p, g, args, p.grad


@pytest.mark.parametrize("name", ["sgd", "adam", "adamw"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
@pytest.mark.parametrize("foreach,fused", [(None, None), (False, False), (True, False), (False, True)])
@pytest.mark.parametrize("extra", [False, True])
def test_steps(name, dtype, foreach, fused, extra):
    import torch2rust
    from compare import check

    args = name, dtype, foreach, fused, extra
    for ref, own in zip(steps(torch, *args), steps(torch2rust, *args), strict=True):
        check(ref, own)


def errors(m, name):
    fn = function(m, name)
    p = m.ones(2)
    options = dict(lr=0.1, maximize=False, weight_decay=0.0)
    cases = [dict(grad_scale=m.tensor(1.0))]
    if name == "sgd":
        args = [[None]]
        options.update(momentum=0.0, dampening=0.0, nesterov=False)
        cases.append(dict(fused=True, has_sparse_grad=True))
    else:
        args = [[m.zeros_like(p)], [m.zeros_like(p)], [], [m.tensor(0.0)]]
        options.update(beta1=0.9, beta2=0.99, amsgrad=False, eps=1e-8)
        cases.extend([dict(capturable=True), dict(capturable=True, foreach=True),
                      dict(foreach=True, differentiable=True), dict(fused=True, differentiable=True),
                      dict(foreach=True, lr=m.tensor(0.1)), dict(foreach=True, beta1=m.tensor(0.9))])
    result = []
    for case in cases:
        with pytest.raises((AssertionError, RuntimeError, ValueError)) as exc:
            fn([p], [m.ones_like(p)], *args, **(options | case))
        result.append((type(exc.value).__name__, str(exc.value)))
    return result


@pytest.mark.parametrize("name", ["sgd", "adam", "adamw"])
def test_errors(name):
    import torch2rust

    assert errors(torch, name) == errors(torch2rust, name)


def differentiate(m, name, requested, differentiable=True):
    fn = function(m, name)
    x = m.tensor([0.5, 1.0], dtype=m.float64, requires_grad=True)
    p = x.clone()
    g = m.tensor([0.4, -0.1], dtype=x.dtype, requires_grad=True)
    options = dict(lr=0.04)
    if name != "sgd":
        options.update(beta1=0.75, beta2=0.92)
    targets = [x, g]
    for key in options:
        if requested in (key, "all"):
            options[key] = m.tensor(options[key], dtype=x.dtype, requires_grad=True)
            targets.append(options[key])
    if name == "sgd":
        fn([p], [g], [None], momentum=0.0, dampening=0.0, nesterov=False, maximize=False,
           weight_decay=0.1, **options)
    else:
        fn([p], [g], [m.full_like(p, 0.05)], [m.full_like(p, 0.03)], [], [m.tensor(3.0)],
           amsgrad=False, differentiable=differentiable, weight_decay=0.1, eps=0.01, maximize=False, **options)
    return p.detach(), m.autograd.grad(p.sum(), tuple(targets))


@pytest.mark.parametrize("name,key", [("sgd", "lr")] + [
    (name, key) for name in ("adam", "adamw") for key in ("lr", "beta1", "beta2", "all")
])
def test_hyperparameter_gradients(name, key):
    import torch2rust
    from compare import check

    check(differentiate(torch, name, key), differentiate(torch2rust, name, key))
    if name != "sgd" and key != "all":
        with pytest.raises(TypeError) as ref:
            differentiate(torch, name, key, False)
        with pytest.raises(TypeError) as own:
            differentiate(torch2rust, name, key, False)
        assert str(ref.value) == str(own.value)


def variant_grad(m, name, key):
    fn = getattr(import_module(f"{m.__name__}.optim.{name}"), name)
    x = m.tensor([0.5, 1.0], requires_grad=True, dtype=m.float64)
    p = x.clone()
    g = m.tensor([0.4, -0.1], requires_grad=True, dtype=x.dtype)
    options = dict(lr=0.04, beta1=0.75, beta2=0.92)
    target = m.tensor(options[key], dtype=x.dtype, requires_grad=True)
    options[key] = target
    args = [[p], [g], [m.full_like(p, 0.05)], [m.full_like(p, 0.03)]]
    if name == "nadam":
        options["momentum_decay"] = 0.004
        args.append([m.tensor(0.25)])
    fn(*args, [m.tensor(3.0)], differentiable=True, weight_decay=0.1, eps=0.01, maximize=False, **options)
    return p.detach(), m.autograd.grad(p.sum(), (x, g, target))


@pytest.mark.parametrize("name", ["nadam", "radam", "adamax"])
@pytest.mark.parametrize("key", ["lr", "beta1", "beta2"])
def test_variant_grad(name, key):
    import torch2rust
    from compare import check

    if (name == "adamax") == (key == "beta2"):
        check(variant_grad(torch, name, key), variant_grad(torch2rust, name, key))
    else:
        with pytest.raises(TypeError) as ref:
            variant_grad(torch, name, key)
        with pytest.raises(TypeError) as own:
            variant_grad(torch2rust, name, key)
        assert str(ref.value) == str(own.value)
