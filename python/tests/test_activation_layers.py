# SPDX-License-Identifier: BSD-3-Clause
"""Activation values, endpoint derivatives, options and state against PyTorch."""

import pytest
import torch
import torch2rust
from compare import same

CASES = [
    ("Threshold", "threshold", (0.0, -2.0)),
    ("Hardtanh", "hardtanh", (-1.0, 1.0)),
    ("ReLU6", "relu6", ()),
    ("Hardsigmoid", "hardsigmoid", ()),
    ("Hardswish", "hardswish", ()),
    ("ELU", "elu", (1.5,)),
    ("CELU", "celu", (0.75,)),
    ("SELU", "selu", ()),
    ("GLU", "glu", (1,)),
    ("Hardshrink", "hardshrink", (0.5,)),
    ("LogSigmoid", "logsigmoid", ()),
    ("Softplus", "softplus", (1.5, 3.0)),
    ("Softshrink", "softshrink", (0.5,)),
    ("Softsign", "softsign", ()),
    ("Tanhshrink", "tanhshrink", ()),
    ("Softmin", "softmin", (1,)),
    ("Mish", "mish", ()),
]


def sample(m, dtype):
    return m.tensor([[-80., -3., -1., -0.5, 0., 0.5], [1., 2., 3., 6., 7., 80.]],
                    dtype=getattr(m, dtype), requires_grad=True)


def run(m, name, function, args, dtype, inplace=False):
    opts = {"inplace": True} if inplace else {}
    cls = getattr(m.nn, name)
    layer = cls(*args, **opts)
    x = sample(m, dtype)
    a, b = x.clone(), x.clone()
    y = layer(a)
    z = getattr(m.nn.functional, function)(b, *args, **opts)
    (y.sum() + z.sum()).backward()
    default = cls() if name != "Threshold" else layer
    return repr(default), repr(layer), y, z, y is a, z is b, a, b, x.grad


@pytest.mark.parametrize("name,function,args", CASES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_activation(name, function, args, dtype):
    same(lambda m: run(m, name, function, args, dtype), works=True)


@pytest.mark.parametrize("name,function,args", CASES[:8] + CASES[-1:])
def test_inplace(name, function, args):
    same(lambda m: run(m, name, function, args, "float64", True), works=True)


def prelu(m):
    layer = m.nn.PReLU(6, 0.125, device="cpu", dtype=m.float64)
    x = sample(m, "float64")
    y = layer(x)
    z = m.nn.functional.prelu(x, layer.weight)
    (y.sum() + z.sum()).backward()
    with m.no_grad():
        layer.weight.fill_(0.0)
    layer.reset_parameters()
    return repr(layer), layer.state_dict(), y, z, x.grad, layer.weight.grad


def test_prelu():
    same(prelu, works=True)


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3, 2, 2)])
def test_softmax2d(shape):
    def run_2d(m):
        x = m.arange(24, dtype=m.float64).reshape(shape).requires_grad_()
        y = m.nn.Softmax2d()(x)
        y.square().sum().backward()
        return y, x.grad

    same(run_2d, works=True)


def invalid(m, case):
    x = m.ones(2, 3)
    f = m.nn.functional
    return {
        "bounds": lambda: m.nn.Hardtanh(1., 1.),
        "order": lambda: f.hardtanh(x, 2., 1.),
        "alpha": lambda: f.celu(x, 0.),
        "shrink": lambda: m.nn.Softshrink(-0.1)(x),
        "rank": lambda: m.nn.Softmax2d()(x),
        "odd": lambda: m.nn.GLU()(x),
        "scalar": lambda: f.glu(x.sum()),
        "channels": lambda: m.nn.PReLU(2)(x),
        "dtype": lambda: f.prelu(x, m.ones(1, dtype=m.float64)),
        "int": lambda: f.mish(x.long()),
        "leaf": lambda: m.nn.ELU(inplace=True)(x.requires_grad_()),
    }[case]()


@pytest.mark.parametrize("case", "bounds order alpha shrink rank odd scalar channels dtype int leaf".split())
def test_invalid_activation(case):
    with pytest.raises((RuntimeError, ValueError, AssertionError, NotImplementedError)) as expected:
        invalid(torch, case)
    with pytest.raises(type(expected.value)):
        invalid(torch2rust, case)


def gumbel(m, hard):
    m.manual_seed(729)
    x = sample(m, "float64")
    y = m.nn.functional.gumbel_softmax(x, tau=1.5, hard=hard, dim=0)
    y[0].sum().backward()
    return y, x.grad


@pytest.mark.parametrize("hard", [True, False])
def test_gumbel(hard):
    same(lambda m: gumbel(m, hard), works=True)


@pytest.mark.parametrize("name,args", [
    ("elu_", (1.25,)), ("celu_", (1.25,)), ("selu_", ()),
    ("threshold_", (0.0, -1.0)), ("hardtanh_", (-2.0, 2.0)),
])
def test_functional_inplace(name, args):
    def call(m):
        x = sample(m, "float64")
        arg = x.clone()
        result = getattr(m.nn.functional, name)(arg, *args)
        result.sum().backward()
        return result is arg, arg, x.grad

    same(call, works=True)


def test_hardtanh_legacy_limits():
    def limits(m):
        with pytest.warns(FutureWarning) as warnings:
            layer = m.nn.Hardtanh(min_value=-2.0, max_value=1.5)
        return [str(w.message) for w in warnings], repr(layer), isinstance(m.nn.ReLU6(), m.nn.Hardtanh)

    same(limits, works=True)


@pytest.mark.parametrize("shape", [(), (4,), (2, 3, 4)])
def test_prelu_shared(shape):
    def shared(m):
        x = m.full(shape, -0.5, dtype=m.float64, requires_grad=True)
        layer = m.nn.PReLU(dtype=m.float64)
        y = layer(x)
        y.sum().backward()
        return y, x.grad, layer.weight.grad

    same(shared, works=True)


def test_shrink_nan_and_inplace_bounds():
    def values(m):
        x = m.tensor([float("nan"), -2.0, 0.0, 3.0])
        f = m.nn.functional
        return f.softshrink(x), f.hardshrink(x), f.hardtanh_(x.clone(), 2., 1.)

    same(values, works=True)


@pytest.mark.parametrize("name", ["hardtanh", "relu6", "threshold"])
def test_boolean_error(name):
    def call(m):
        args = (0., 1.) if name == "threshold" else ()
        return getattr(m.nn.functional, name)(m.ones(2, dtype=m.bool), *args)

    with pytest.raises(RuntimeError) as expected:
        call(torch)
    with pytest.raises(type(expected.value)) as actual:
        call(torch2rust)
    assert type(expected.value) is type(actual.value)


def test_torch_activation_aliases():
    def run_aliases(m):
        f = m.nn.functional
        names = ["hardshrink", "prelu", "celu_", "selu_", "threshold_"]
        x = sample(m, "float64")
        weight = m.ones(6, dtype=m.float64, requires_grad=True)
        ys = [x.prelu(weight), m.prelu(x, weight), x.hardshrink(), m.hardshrink(x),
              m.threshold(x, 0.0, -1.0), m.celu(x), m.selu(x)]
        sum(y.sum() for y in ys).backward()
        out = m.empty_like(x)
        result = m.threshold(x.detach(), 0., -1., out=out)
        return [getattr(m, n) is getattr(f, n) for n in names], ys, x.grad, weight.grad, out, result is out

    same(run_aliases, works=True)


@pytest.mark.parametrize("name,args", [
    ("glu", (-1,)), ("hardsigmoid", ()), ("hardswish", ()), ("hardtanh", (-1., 1.)),
    ("mish", ()), ("softplus", (1.25, 3.)), ("softshrink", (0.25,)), ("log_sigmoid", ()),
])
def test_native_activation(name, args):
    def run_native(m):
        x = sample(m, "float64")
        op = getattr(m._C._nn, name)
        y = op(x, *args)
        y.sum().backward()
        return y, x.grad

    same(run_native, works=True)


def test_hardsigmoid_double_slope():
    def slope(m):
        x = m.tensor([-3., -2., 0., 2., 3.], dtype=m.float64, requires_grad=True)
        m.nn.functional.hardsigmoid(x).sum().backward()
        return x.grad.tolist()

    assert slope(torch2rust) == slope(torch)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_add_relu_out_cast(dtype):
    def run_out(m):
        x = m.arange(8, dtype=m.float64).view(2, 4) / 7
        out = m.empty(0, dtype=getattr(m, dtype))
        y = m._add_relu(x, x, alpha=0.5, out=out)
        return y, out, y is out

    same(run_out, works=True)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("keyword", [False, True])
def test_mish_reduced_backward(dtype, inplace, keyword):
    from suites.aten_ops import pattern
    from compare import from_torch

    def run_mish(m):
        def values(period):
            data = pattern(8, getattr(torch, dtype), period).reshape(2, 4)
            return data if m is torch else from_torch(data)

        x = values(17).requires_grad_()
        op = m._C._nn.mish_ if inplace else m._C._nn.mish
        arg = x.clone() if inplace else x
        y = op(input=arg) if keyword else op(arg)
        y.backward(values(19))
        return x.grad

    same(run_mish, works=True)
