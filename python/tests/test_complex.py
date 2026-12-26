# SPDX-License-Identifier: BSD-3-Clause
"""CPU complex tensors compared with PyTorch, including lazy and combined views."""

import pytest
import torch
import torch2rust

TYPES = ["complex32", "complex64", "complex128"]
VIEWS = ["plain", "conj", "neg", "both"]
TOLERANCES = {"complex32": (1e-3, 1e-5), "complex64": (1.3e-6, 1e-5), "complex128": (1e-7, 1e-7)}


def sample(m, dtype, view):
    x = m.tensor([[1 + 2j, 0.5 - 1j], [0.2 + 0.3j, -0.5 + 0.1j]], dtype=getattr(m, dtype))
    if view in ("neg", "both"):
        x = m._neg_view(x)
    if view in ("conj", "both"):
        x = x.conj()
    return x


def compare(run, dtype):
    try:
        expected = run(torch)
    except (RuntimeError, TypeError, ValueError) as exc:
        with pytest.raises(type(exc)):
            run(torch2rust)
        return
    actual = run(torch2rust)
    if isinstance(expected, bool):
        assert actual == expected
        return
    assert str(actual.dtype) == str(expected.dtype)
    assert tuple(actual.shape) == tuple(expected.shape)
    rtol, atol = TOLERANCES[dtype]
    result = torch.tensor(actual.tolist(), dtype=expected.dtype)
    torch.testing.assert_close(result, expected, rtol=rtol, atol=atol, equal_nan=True)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("op", "abs angle neg sgn exp log log1p sqrt rsqrt sin cos tanh reciprocal sigmoid isfinite isnan isreal sum mean prod conj_physical max".split())
def test_unary(dtype, view, op):
    compare(lambda m: getattr(m, op)(sample(m, dtype, view)), dtype)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("op", "add sub mul div pow eq ne equal allclose mm".split())
def test_binary(dtype, view, op):
    compare(lambda m: getattr(m, op)(sample(m, dtype, view), sample(m, dtype, "plain")), dtype)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("op", ["complex", "polar", "cumsum", "cumprod"])
def test_components(dtype, op):
    def run(m):
        x = sample(m, dtype, "plain")
        if op.startswith("cum"):
            return getattr(m, op)(x, 1)
        return getattr(m, op)(x.real.abs(), x.imag)

    compare(run, dtype)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("n", [3, 32, 513])
def test_randn(dtype, n):
    def run(m):
        m.manual_seed(248)
        return m.randn(n, dtype=getattr(m, dtype))

    compare(run, dtype)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("op", ["mul", "div", "exp", "log", "sin", "cos", "sqrt", "abs", "angle", "sgn", "mm", "real", "imag", "conj"])
def test_gradient(dtype, op):
    def run(m):
        x = sample(m, dtype, "plain").requires_grad_()
        out = getattr(m, op)(x, x) if op in ("mul", "div", "mm") else getattr(m, op)(x)
        out.backward(m.ones_like(out))
        return x.grad

    compare(run, dtype)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
def test_optimizer(dtype, name):
    def run(m):
        x = m.nn.Parameter(sample(m, dtype, "plain"))
        options = {"momentum": 0.9} if name == "SGD" else {"amsgrad": True}
        opt = getattr(m.optim, name)([x], lr=0.01, weight_decay=0.02, **options)
        for _ in range(3):
            x.grad = x.detach().clone()
            opt.step()
        return x.detach()

    compare(run, dtype)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("op", ["linear", "conv1d", "conv2d"])
def test_layers(dtype, op):
    def run(m):
        x = sample(m, dtype, "plain").requires_grad_()
        w = sample(m, dtype, "plain").requires_grad_()
        if op == "linear":
            y = m.nn.functional.linear(x, w)
        elif op == "conv1d":
            y = m.nn.functional.conv1d(x.view(1, 1, 4), w.view(1, 1, 4))
        else:
            y = m.nn.functional.conv2d(x.view(1, 1, 2, 2), w.view(1, 1, 2, 2))
        y.backward(m.ones_like(y))
        return m.cat([y.flatten(), x.grad.flatten(), w.grad.flatten()])

    compare(run, dtype)
