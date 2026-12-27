# SPDX-License-Identifier: BSD-3-Clause
"""Lazy layers keep parameter identity across inference and loading."""

import pytest
import torch
import torch2rust

from opinfo import check_values


def exercise(m, name, args, options, shape, device="cpu"):
    m.manual_seed(321)
    layer = getattr(m.nn, name)(*args, **options).to(device=device, dtype=m.float64)
    state = layer.state_dict()
    before = repr(layer), [(k, type(v).__name__, str(v.dtype), str(v.device)) for k, v in state.items()]
    assert layer.has_uninitialized_params()
    params = list(layer.parameters())
    x = m.ones(shape, device=device, dtype=m.float64, requires_grad=True)
    y = layer(x)
    assert all(a is b for a, b in zip(params, layer.parameters(), strict=True))
    y.sum().backward()
    after = type(layer).__name__, repr(layer), list(layer.state_dict()), list(layer.state_dict().values())
    return before, after, y, x.grad, [p.grad for p in params], layer.eval()(x)


@pytest.mark.parametrize("bias", [False, True])
def test_lazy_linear(bias):
    args = ("LazyLinear", (4,), {"bias": bias}, (2, 3, 5))
    check_values(exercise(torch, *args), exercise(torch2rust, *args))


def test_load_before_first_input():
    def run(m):
        m.manual_seed(54)
        model = m.nn.Sequential(m.nn.LazyLinear(4))
        model.load_state_dict(m.nn.Sequential(m.nn.Linear(3, 4)).state_dict())
        assert not model[0].has_uninitialized_params()
        y = model(m.ones(2, 3))
        return y, model[0].in_features, type(model[0]).__name__

    check_values(run(torch), run(torch2rust))


def test_explicit_initialization_and_lazy_state():
    def run(m):
        layer = m.nn.LazyLinear(4)
        layer.load_state_dict(m.nn.LazyLinear(4).state_dict())
        assert layer.has_uninitialized_params()
        x = m.ones(2, 5)
        m.manual_seed(4321)
        layer.initialize_parameters(x)
        assert not layer.has_uninitialized_params()
        initial = layer.weight.detach().clone()
        y = layer(input=x)
        return initial, layer.weight, y, type(layer).__name__

    check_values(run(torch), run(torch2rust))


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("family", ["BatchNorm", "InstanceNorm"])
@pytest.mark.parametrize("options", [{}, {"bias": False}, {"affine": False}, {"track_running_stats": False}])
def test_lazy_norm(rank, family, options):
    args = (f"Lazy{family}{rank}d", (), options, (2, 3) + (2,) * rank)
    check_values(exercise(torch, *args), exercise(torch2rust, *args))


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("family", ["Conv", "ConvTranspose"])
@pytest.mark.parametrize("batched", [True, False])
def test_lazy_conv(rank, family, batched):
    shape = ((2,) if batched else ()) + (4,) + (3,) * rank
    args = (f"Lazy{family}{rank}d", (6, 2), {"groups": 2, "bias": batched}, shape)
    check_values(exercise(torch, *args), exercise(torch2rust, *args))


@pytest.mark.parametrize("shape", [(2, 3, 4, 4), (2, 4), (2, 4, 3, 4, 5)])
def test_lazy_conv_errors(shape):
    def run(m):
        m.nn.LazyConv2d(4, 2, groups=2)(m.ones(shape))

    with pytest.raises(Exception) as expected:
        run(torch)
    with pytest.raises(type(expected.value)):
        run(torch2rust)


def test_lazy_device_transfer_before_materialization():
    if not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m):
        layer = m.nn.LazyBatchNorm2d().to("mps")
        state = [(k, type(v).__name__, str(v.device)) for k, v in layer.state_dict().items()]
        x = m.ones(2, 3, 2, 2, device="mps", requires_grad=True)
        y = layer(x)
        y.sum().backward()
        return state, y, x.grad, list(layer.state_dict().values())

    check_values(run(torch), run(torch2rust))
