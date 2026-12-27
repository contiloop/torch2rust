# SPDX-License-Identifier: BSD-3-Clause
"""Module conversions include gradients, child modules and non-persistent buffers."""

import importlib
import os
import subprocess
import sys

import pytest


def model(m):
    net = m.nn.Sequential(m.nn.Linear(2, 3))
    net.register_buffer("counter", m.tensor([2, 4]), persistent=False)
    net.register_parameter("scale", m.nn.Parameter(m.ones(1)))
    net(m.ones(1, 2)).sum().backward()
    return net


def cast(m, target):
    net = model(m)
    weight = net[0].weight
    gradient = weight.grad
    assert net.type(target) is net
    assert net[0].weight is weight and weight.grad is gradient
    return [(str(x.dtype), str(x.device)) for x in (net.scale, net.counter, weight, gradient)], net.counter.tolist(), gradient.tolist()


@pytest.mark.parametrize("target", ["torch.DoubleTensor", "torch.HalfTensor", "torch.BFloat16Tensor", "float64"])
def test_type(target):
    import torch
    import torch2rust

    def run(m):
        return cast(m, m.float64 if target == "float64" else target)

    assert run(torch) == run(torch2rust)


@pytest.mark.parametrize("target", ["DoubleTensor", "torch.float64", 123, "torch.LongTensor"])
def test_bad_type(target):
    import torch
    import torch2rust

    with pytest.raises(Exception) as expected:
        cast(torch, target)
    with pytest.raises(type(expected.value)):
        cast(torch2rust, target)


@pytest.mark.parametrize("recurse", [False, True])
@pytest.mark.parametrize("device", ["cpu", "meta", None])
def test_empty(device, recurse):
    import torch
    import torch2rust

    def run(m):
        net = model(m)
        before = net.counter, net.scale, net[0].weight, net[0].weight.grad
        addresses = [x.data_ptr() for x in before]
        assert net.to_empty(device=device, recurse=recurse) is net
        after = net.counter, net.scale, net[0].weight, net[0].weight.grad
        return [(x is old, x.data_ptr() == address, str(x.device), str(x.dtype), tuple(x.shape), x.requires_grad)
                for x, old, address in zip(after, before, addresses, strict=True)]

    assert run(torch) == run(torch2rust)


def test_from_meta():
    import torch
    import torch2rust

    def run(m):
        layer = m.nn.Linear(3, 2, device="meta")
        layer.to_empty(device="cpu")
        with m.no_grad():
            layer.weight.fill_(2)
            layer.bias.zero_()
        return layer(m.ones(1, 3)).tolist()

    assert run(torch) == run(torch2rust)


@pytest.mark.parametrize("method", ["type", "share_memory", "to_empty"])
def test_uninitialized(method):
    import torch
    import torch2rust

    def run(m):
        layer = m.nn.LazyLinear(3)
        if method == "type":
            layer.type(m.float64)
        elif method == "share_memory":
            layer.share_memory()
        else:
            layer.to_empty(device="cpu")

    with pytest.raises(Exception) as expected:
        run(torch)
    with pytest.raises(type(expected.value)):
        run(torch2rust)


def test_empty_on_mps():
    import torch
    import torch2rust

    if not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m):
        net = model(m)
        weight = net[0].weight
        net.to_empty(device="mps")
        return weight is net[0].weight, [str(v.device) for v in (net.counter, net.scale, net[0].weight, net[0].weight.grad)]

    assert run(torch) == run(torch2rust)


def test_pinned_buffer():
    import torch2rust as m

    net = m.nn.Module()
    net.register_buffer("values", m.ones(3))
    exported = net.values.numpy()
    with pytest.raises(RuntimeError, match="non-resizable"):
        net.share_memory()
    net.values.add_(1)
    assert exported.tolist() == net.values.tolist()


def shared(m):
    # Avoid launching a parallel matrix product in the fresh process before fork.
    net = m.nn.Sequential(m.nn.Linear(2, 3))
    net.register_buffer("counter", m.tensor([2, 4]), persistent=False)
    net.register_parameter("scale", m.nn.Parameter(m.ones(1)))
    net[0].weight.grad = m.ones_like(net[0].weight)
    weight = net[0].weight
    view = net.counter[1:]
    assert net.share_memory() is net
    assert net.share_memory() is net
    assert net[0].weight is weight
    child = os.fork()
    if child == 0:
        try:
            with m.no_grad():
                weight.fill_(3)
                weight.grad.fill_(4)
                net.counter.add_(1)
                net.scale.fill_(5)
        except BaseException:
            os._exit(1)
        os._exit(0)
    assert os.waitpid(child, 0)[1] == 0
    return weight.tolist(), weight.grad.tolist(), net.counter.tolist(), view.tolist(), net.scale.tolist()


def test_share_memory():
    def probe(package):
        return subprocess.check_output([sys.executable, __file__, package], timeout=30)

    assert probe("torch") == probe("torch2rust")


if __name__ == "__main__":
    print(shared(importlib.import_module(sys.argv[1])))
