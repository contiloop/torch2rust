# SPDX-License-Identifier: BSD-3-Clause
"""Compare norm calculation and in-place clipping with PyTorch."""

import inspect
import warnings

import pytest
import torch
import torch2rust

from opinfo import check_values


def parameters(m, device="cpu", mixed=False):
    items = []
    for i, values in enumerate(([3.0, -4.0], [0.5, -1.5], [0.0])):
        dtype = m.float64 if mixed and i == 1 else m.float32
        p = m.nn.Parameter(m.ones(len(values), dtype=dtype, device=device))
        if i < 2:
            p.grad = m.tensor(values, dtype=dtype, device=device)
        items.append(p)
    return items


def clipped(m, foreach, order, device="cpu", mixed=False):
    p = parameters(m, device, mixed)
    u = m.nn.utils
    grads = [v.grad for v in p if v.grad is not None]
    norm = u.get_total_norm(iter(grads), norm_type=order, foreach=foreach)
    assert not norm.requires_grad
    assert u.clip_grads_with_norm_(iter(p), 1.5, norm, foreach=foreach) is None
    assert p[2].grad is None and p[0].grad is grads[0]
    q = parameters(m, device, mixed)
    combined = u.clip_grad_norm_((v for v in q), 1.5, order, foreach=foreach)
    return norm, grads, combined, [v.grad for v in q], u.get_total_norm(p[0], order)


@pytest.mark.parametrize("foreach", [None, False, True])
@pytest.mark.parametrize("order", [0, 1.0, 2.0, 3.5, -1.0, "inf"])
def test_clip_norm(foreach, order):
    check_values(clipped(torch, foreach, order, mixed=True), clipped(torch2rust, foreach, order, mixed=True))


@pytest.mark.parametrize("foreach", [None, False, True])
@pytest.mark.parametrize("limit", [0.0, 1.0, -1.0])
def test_clip_value(foreach, limit):
    def run(m):
        p = parameters(m, mixed=True)
        grad = p[0].grad
        before = grad._version
        assert m.nn.utils.clip_grad_value_(iter(p), limit, foreach=foreach) is None
        assert grad is p[0].grad
        return [v.grad for v in p], grad._version - before

    check_values(run(torch), run(torch2rust))


def test_aliases():
    for m in (torch, torch2rust):
        u = m.nn.utils
        assert u.clip_grad.Tensor is m.Tensor
        assert u.get_total_norm is u.clip_grad._get_total_norm
        assert u.clip_grads_with_norm_ is u.clip_grad._clip_grads_with_norm_
        for name in ("clip_grad_norm", "clip_grad_norm_", "clip_grad_value_"):
            assert getattr(u, name) is getattr(u.clip_grad, name)
        with pytest.warns(FutureWarning, match="deprecated"):
            u.clip_grad_norm(parameters(m), 2)
    for name in ("get_total_norm", "clip_grads_with_norm_", "clip_grad_norm", "clip_grad_norm_", "clip_grad_value_"):
        def signature(m):
            return [(p.name, p.default) for p in inspect.signature(getattr(m.nn.utils, name)).parameters.values()]

        assert signature(torch) == signature(torch2rust)


def test_empty():
    def run(m):
        with pytest.warns(UserWarning, match="empty generator"):
            result = m.nn.utils.clip_grad_norm_((x for x in []), 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            normal = m.nn.utils.clip_grad_norm_(iter([]), 1.0)
        assert m.nn.utils.clip_grads_with_norm_([], 1.0, result) is None
        return result, normal, m.nn.utils.get_total_norm([])

    check_values(run(torch), run(torch2rust))


@pytest.mark.parametrize("call", [
    lambda m: m.nn.utils.clip_grad_value_([], 1.0),
    lambda m: m.nn.utils.clip_grad_value_(m.nn.Parameter(m.ones(1)), 1.0),
    lambda m: m.nn.utils.clip_grad_norm_([1], 1.0),
    lambda m: m.nn.utils.get_total_norm(m.ones(2, dtype=m.long)),
    lambda m: m.nn.utils.get_total_norm([m.ones(1), None]),
    lambda m: m.nn.utils.get_total_norm([m.ones(1), 3]),
    lambda m: m.nn.utils.get_total_norm(m.tensor([float("inf")]), error_if_nonfinite=True),
    lambda m: m.nn.utils.get_total_norm(m.tensor([float("nan")]), error_if_nonfinite=True),
    lambda m: m.nn.utils.get_total_norm(m.ones(2, device="meta"), foreach=True),
])
def test_errors(call):
    with pytest.raises(Exception) as expected:
        call(torch)
    with pytest.raises(type(expected.value)):
        call(torch2rust)


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_device(device):
    if not all(getattr(m, device).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{device} unavailable")
    for foreach in (None, False, True):
        if device == "mps" and foreach:
            for m in (torch, torch2rust):
                with pytest.raises(RuntimeError, match="foreach"):
                    clipped(m, foreach, 2.0, device)
        else:
            check_values(clipped(torch, foreach, 2.0, device), clipped(torch2rust, foreach, 2.0, device))


def test_empty_uses_default_dtype():
    def run(m):
        previous = m.get_default_dtype()
        try:
            m.set_default_dtype(m.float64)
            return m.nn.utils.get_total_norm([])
        finally:
            m.set_default_dtype(previous)

    check_values(run(torch), run(torch2rust))


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_mixed_devices(device):
    if not all(getattr(m, device).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{device} unavailable")

    def run(m):
        p = [parameters(m, device)[0], parameters(m, "cpu")[1]]
        norm = m.nn.utils.get_total_norm([v.grad for v in p])
        m.nn.utils.clip_grads_with_norm_(p, 1.5, norm)
        m.nn.utils.clip_grad_value_(p, 0.5)
        return norm, [v.grad for v in p]

    check_values(run(torch), run(torch2rust))
