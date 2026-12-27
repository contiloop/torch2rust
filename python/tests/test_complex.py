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


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("op", ["abs", "add", "mul", "conj_physical", "sum"])
@pytest.mark.parametrize("n", [1, 17, 1031])
def test_vector_rows(dtype, op, n):
    def run(m):
        z = m.tensor([complex(i % 3 - 1, i % 5 - 2) for i in range(n)], dtype=getattr(m, dtype))
        if op in ("add", "mul"):
            return getattr(m, op)(z, z.conj())
        return getattr(m, op)(z)

    compare(run, dtype)


@pytest.mark.parametrize("dtype,large", [("complex64", 1e37), ("complex128", 1e300)])
@pytest.mark.parametrize("op", ["div", "abs", "isfinite", "isnan"])
def test_special_values(dtype, large, op):
    def run(m):
        z = m.tensor([complex(large, -large), 0j, complex(float("inf"), 1), complex(1, float("nan"))], dtype=getattr(m, dtype))
        return z / z if op == "div" else getattr(m, op)(z)

    compare(run, dtype)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("op", ["cumprod", "cumsum", "sum", "prod", "mean", "tanh", "sigmoid", "pow", "var", "std", "norm", "scalar"])
def test_other_gradients(dtype, op):
    def run(m):
        x = sample(m, dtype, "plain").requires_grad_()
        if op in ("cumprod", "cumsum"):
            y = getattr(m, op)(x, 1)
        elif op == "pow":
            y = x**x
        elif op == "scalar":
            y = (x + 0.3j) * (2 - 1j)
        elif op == "norm":
            y = m.linalg.vector_norm(x)
        else:
            y = getattr(m, op)(x)
        y.backward(m.ones_like(y))
        return x.grad

    compare(run, dtype)


def test_implicit_gradient_and_real_projection():
    for m in (torch, torch2rust):
        z = m.tensor(1 + 3j, requires_grad=True)
        with pytest.raises(RuntimeError):
            z.backward()

    def run(m):
        x = m.tensor([1.5, -0.25], dtype=m.float64, requires_grad=True)
        z = x * (1 + 2j)
        z.backward(m.tensor([2 + 1j, 0.5 - 3j], dtype=z.dtype))
        return x.grad

    compare(run, "complex128")


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_module_conversion(dtype):
    def run(m):
        layer = m.nn.Linear(2, 2)
        layer.weight.data.copy_(m.tensor([[1.0, 2.0], [3.0, 4.0]]))
        layer.bias.data.zero_()
        parameter = layer.weight
        layer.to(getattr(m, dtype))
        assert layer.weight is parameter
        return layer(sample(m, dtype, "conj"))

    compare(run, dtype)


@pytest.mark.parametrize("view", ["neg", "conj", "both"])
def test_writing_an_overlapping_view(view):
    def run(m):
        x = sample(m, "complex64", view)
        x.add_(x.conj())
        x[0].copy_(x[1].conj())
        return x

    compare(run, "complex64")


@pytest.mark.parametrize("mode", ["real", "imag", "conj", "neg", "view_as_real", "view_as_complex"])
def test_inplace_view_backward(mode):
    def run(m):
        x = sample(m, "complex128", "plain").requires_grad_()
        y = x * 2
        if mode == "neg":
            view = m._neg_view(y)
        elif mode == "view_as_real":
            view = m.view_as_real(y)
        elif mode == "view_as_complex":
            view = m.view_as_complex(m.view_as_real(y))
        elif mode == "conj":
            view = y.conj()
        else:
            view = getattr(y, mode)
        view.mul_(3)
        y.abs().sum().backward()
        return x.grad

    compare(run, "complex128")


def test_complex_linspace():
    compare(lambda m: m.linspace(1 + 1j, 2 - 3j, 17), "complex64")


@pytest.mark.parametrize("op", ["abs", "sgn", "angle", "exp", "log", "sqrt", "sin", "cos", "tanh", "reciprocal"])
def test_nonfinite_components(op):
    inf, nan = float("inf"), float("nan")
    numbers = [complex(a, b) for a, b in [(0, inf), (inf, 0), (-inf, 0), (inf, 1), (nan, 0), (0, nan),
                                            (1, nan), (nan, inf), (inf, nan), (1, inf)]]

    def run(m):
        x = m.tensor(numbers, dtype=m.complex128)
        y = getattr(m, op)(x)
        return m.view_as_real(y) if y.is_complex() else y

    compare(run, "complex128")


@pytest.mark.parametrize("dtype", TYPES)
def test_shared_complex_comparison(dtype):
    from compare import check

    # Compare both sides of the documented absolute threshold with PyTorch's
    # own default. The explicit zero tolerance must still demand exact values.
    _, atol = TOLERANCES[dtype]
    expected = torch.zeros(1, dtype=getattr(torch, dtype))
    for factor in (0.5, 2.0):
        ref = torch.tensor([complex(0, factor * atol)], dtype=expected.dtype)
        actual = torch2rust.tensor(ref.tolist(), dtype=getattr(torch2rust, dtype))
        if factor < 1:
            torch.testing.assert_close(ref, expected)
            check(expected, actual)
        else:
            with pytest.raises(AssertionError):
                torch.testing.assert_close(ref, expected)
            with pytest.raises(AssertionError):
                check(expected, actual)
        with pytest.raises(AssertionError):
            check(expected, actual, tolerance=(0, 0))
