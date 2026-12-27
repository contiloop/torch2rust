# SPDX-License-Identifier: BSD-3-Clause
"""Compare normalization modules, their buffers, and the functional calls with PyTorch."""

import math

import pytest
import torch
import torch2rust

from opinfo import check_values


def sample(m, shape):
    x = m.arange(math.prod(shape), dtype=m.float64).reshape(shape)
    return (x / 7 - 2).requires_grad_()


def run(m, name, shape, args, kwargs):
    layer = getattr(m.nn, name)(*args, **kwargs).double()
    results = []
    for step, training in enumerate((True, True, False)):
        layer.train(training)
        x = (sample(m, shape).detach() * (step + 1) + step).requires_grad_()
        y = layer(x)
        y.backward(x.detach().square())
        results.append((y, x.grad, [p.grad.clone() for p in layer.parameters()],
                        [b.clone() for b in layer.buffers()]))
    if hasattr(layer, "reset_running_stats"):
        layer.reset_running_stats()
    return repr(layer), list(layer.state_dict()), list(dict(layer.named_parameters())), results, list(layer.buffers())


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("kwargs", [{}, dict(affine=True, track_running_stats=True),
                                    dict(affine=True, bias=False, momentum=None, track_running_stats=True)])
def test_instance_norm(rank, batched, kwargs):
    shape = ((2,) if batched else ()) + (3,) + (2,) * rank
    args = (f"InstanceNorm{rank}d", shape, (3,), kwargs)
    check_values(run(torch, *args), run(torch2rust, *args))


@pytest.mark.parametrize("args", [
    ("BatchNorm3d", (2, 3, 2, 2, 2), (3,), dict(momentum=None, bias=False)),
    ("RMSNorm", (2, 3, 4), (4,), {}),
    ("RMSNorm", (2, 3, 4), ((3, 4),), dict(eps=0.01, elementwise_affine=False)),
    ("LocalResponseNorm", (2, 4, 5), (2,), {}),
    ("LocalResponseNorm", (2, 4, 2, 3), (3,), dict(alpha=0.25, beta=0.5, k=2.0)),
    ("LocalResponseNorm", (2, 4, 2, 2, 3), (4,), {}),
])
def test_normalization(args):
    check_values(run(torch, *args), run(torch2rust, *args))


def functional(m, name):
    x = sample(m, (2, 3, 4))
    weight = sample(m, (3,) if name == "instance_norm" else (4,))
    if name == "instance_norm":
        y = m.nn.functional.instance_norm(x, weight=weight)
    elif name == "rms_norm":
        y = m.nn.functional.rms_norm(x, (4,), weight)
    else:
        y = m.nn.functional.local_response_norm(x, 4)
    y.backward(x.detach())
    return y, x.grad, weight.grad


@pytest.mark.parametrize("name", ["instance_norm", "rms_norm", "local_response_norm"])
def test_functional(name):
    check_values(functional(torch, name), functional(torch2rust, name))


@pytest.mark.parametrize("call", [
    lambda m: m.nn.BatchNorm3d(3)(m.ones(2, 3, 4, 5)),
    lambda m: m.nn.InstanceNorm1d(3)(m.ones(3)),
    lambda m: m.nn.InstanceNorm2d(3, affine=True)(m.ones(2, 4, 2, 2)),
    lambda m: m.nn.InstanceNorm3d(3)(m.ones(2, 3, 1, 1, 1)),
    lambda m: m.nn.functional.instance_norm(m.ones(2, 3, 4), use_input_stats=False),
    lambda m: m.nn.functional.rms_norm(m.ones(2, 3), (4,)),
    lambda m: m.nn.functional.rms_norm(m.ones(2, 3), (3,), m.ones(4)),
    lambda m: m.nn.functional.rms_norm(m.ones(2, 3), (1, 2, 3)),
    lambda m: m.nn.LocalResponseNorm(3)(m.ones(2, 3)),
    lambda m: m.nn.LocalResponseNorm(0)(m.ones(2, 3, 4)),
])
def test_errors(call):
    with pytest.raises(Exception) as expected:
        call(torch)
    with pytest.raises(type(expected.value)):
        call(torch2rust)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_rms_norm_precision(dtype):
    def run_case(m):
        x = m.tensor([[0.0, 0.01, 2.0], [0.0, -0.01, -1.0]], dtype=getattr(m, dtype)).t().requires_grad_()
        y = m.nn.functional.rms_norm(x, (2,))
        y.backward(m.ones_like(y))
        return y, x.grad

    check_values(run_case(torch), run_case(torch2rust))


def test_instance_norm_warning():
    for m in (torch, torch2rust):
        with pytest.warns(UserWarning, match="does not match num_features"):
            m.nn.InstanceNorm1d(3)(m.ones(2, 4, 5))
