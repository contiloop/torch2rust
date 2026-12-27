# SPDX-License-Identifier: BSD-3-Clause
"""Bilinear projections and the legacy cross-channel response normalization."""

import math
import pytest


def bilinear(m, lead, bias, dtype):
    m.manual_seed(713)
    dtype = getattr(m, dtype)
    layer = m.nn.Bilinear(3, 4, 2, bias=bias, dtype=dtype)
    initial = [(k, v.clone()) for k, v in layer.state_dict().items()]
    layer.reset_parameters()
    reset = [(k, v.clone()) for k, v in layer.state_dict().items()]
    layer.load_state_dict(dict(initial))

    def leaf(n):
        x = m.arange(math.prod(lead) * n * 2, dtype=dtype).reshape((*lead, n, 2))
        return (x / 32)[..., 0].requires_grad_()

    x, y = leaf(3), leaf(4)
    z = layer(input1=x, input2=y)
    args = (x, y, layer.weight, layer.bias)
    grads = m.autograd.grad(z.sum(), (x, y, *layer.parameters()), create_graph=True)
    second = m.autograd.grad(grads[0].sum(), (y, layer.weight))
    return (initial, reset, list(layer.state_dict().items()), repr(layer), z,
            m.bilinear(*args), m.nn.functional.bilinear(*args), grads, second)


@pytest.mark.parametrize("lead", [(), (3,), (2, 3), (0, 2)])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bilinear(lead, bias, dtype):
    import torch
    from compare import same, to_torch
    ref, got = same(lambda m: bilinear(m, lead, bias, dtype), works=True)
    for left, right in zip(ref[:3], got[:3], strict=True):
        for (_, a), (_, b) in zip(left, right, strict=True):
            assert torch.equal(a, to_torch(b))


def cross(m, size, kwargs, dtype="float64", device="cpu"):
    layer = m.nn.CrossMapLRN2d(size, **kwargs)
    x = m.arange(120, dtype=getattr(m, dtype), device=device).reshape(2, 5, 3, 4)
    x = (x / 16 - 2).transpose(2, 3).requires_grad_()
    y = layer(x)
    y.backward(x.detach() / 4)
    return repr(layer), list(layer.state_dict().items()), y, x.grad


@pytest.mark.parametrize("size", [2, 3, 4, 5, 8])
@pytest.mark.parametrize("kwargs", [{}, dict(alpha=0.25, beta=0.5, k=1.5)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cross(size, kwargs, dtype):
    from compare import same
    same(lambda m: cross(m, size, kwargs, dtype), works=True)


@pytest.mark.parametrize("case", [
    lambda m: m.nn.Bilinear(0, 2, 3),
    lambda m: m.bilinear(m.ones(2, 3), m.ones(4, 2), m.ones(5, 3, 2)),
    lambda m: m.bilinear(m.ones(3), m.ones(2), m.ones(5, 3, 2), m.ones(4)),
    lambda m: m.nn.CrossMapLRN2d(3)(m.ones(2, 3, 4)),
    lambda m: cross(m, 1, {}),
    lambda m: cross(m, 0, {}),
])
def test_errors(case):
    from compare import same
    same(case)


def cross_create_graph(m):
    x = m.ones(1, 4, 2, 2, requires_grad=True)
    return m.autograd.grad(m.nn.CrossMapLRN2d(3)(x).sum(), x, create_graph=True)


def test_cross_create_graph():
    from compare import same
    same(cross_create_graph)


def tangent(m):
    fw = m.autograd.forward_ad
    with fw.dual_level():
        def dual(shape):
            x = m.arange(math.prod(shape), dtype=m.float64).reshape(shape) / 8
            return fw.make_dual(x, x + 1)
        out = m.bilinear(dual((2, 3)), dual((2, 4)), dual((5, 3, 4)), dual((5,)))
        return fw.unpack_dual(out).tangent


def test_tangent():
    from compare import same
    same(tangent, works=True)
