# SPDX-License-Identifier: BSD-3-Clause
"""Orthogonal initialization uses the same stream as one flattened normal draw."""

import pytest
import torch
import torch2rust

from compare import to_torch


def check_device(device):
    if device != "cpu" and not all(getattr(m, device).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{device} unavailable")


def initialize(m, device, dtype, shape, own, gain):
    kw = dict(device=device, dtype=getattr(m, dtype))
    x = m.empty(shape, **kw).requires_grad_()
    g = m.Generator(device=device) if own else None

    def reset():
        (g if own else m).manual_seed(419)

    reset()
    version = x._version
    try:
        result = m.nn.init.orthogonal_(x, gain=gain, generator=g)
    except (RuntimeError, TypeError, ValueError) as exc:
        return type(exc)
    assert result is x and x.is_leaf and x.grad_fn is None
    assert x._version - version == (2 if x.numel() else 0)
    following = m.rand(4, device=device, generator=g)
    reset()
    if x.numel():
        rows = shape[0]
        raw = m.empty(rows, x.numel() // rows, **kw).normal_(generator=g)
        # GPU random streams can differ. Use PyTorch's QR on the actual draw.
        flat = to_torch(raw)
        q, r = torch.linalg.qr(flat.T if rows < flat.shape[1] else flat)
        q *= r.diag().sign()
        expected = (q.T if rows < flat.shape[1] else q).reshape(shape) * gain
        torch.testing.assert_close(to_torch(x), expected)
        x.sum().backward()
        torch.testing.assert_close(to_torch(x.grad), torch.ones_like(expected))
    assert m.equal(following, m.rand(4, device=device, generator=g))
    return to_torch(x)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("shape,own", [((5, 3), True), ((3, 5), False), ((2, 3, 4), True),
                                       ((4, 4), False), ((0, 3), True), ((4,), False)])
def test_orthogonal(device, shape, own):
    check_device(device)
    results = [initialize(m, device, "float32", shape, own, -1.5) for m in (torch, torch2rust)]
    if len(shape) < 2:
        assert results[0] is results[1] is ValueError
    else:
        assert all(isinstance(x, torch.Tensor) for x in results)
        if device == "cpu":
            torch.testing.assert_close(*results)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "complex64", "float64", "complex128"])
def test_orthogonal_dtype(device, dtype):
    check_device(device)
    if device == "mps" and dtype in ("float64", "complex128"):
        pytest.skip("MPS has no double precision")
    expected, actual = [initialize(m, device, dtype, (5, 3), True, 1.) for m in (torch, torch2rust)]
    if isinstance(expected, type):
        assert actual is expected
    else:
        assert isinstance(actual, torch.Tensor)
        if device == "cpu":
            torch.testing.assert_close(actual, expected)
