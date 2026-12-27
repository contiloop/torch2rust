# SPDX-License-Identifier: BSD-3-Clause
"""Seeded dense low-rank decompositions compared with PyTorch."""

import pytest
import torch
import torch2rust

from compare import from_torch, to_torch


def decompose(m, name, data, options, seed):
    x = (data.clone() if m is torch else from_torch(data)).requires_grad_()
    fn = getattr(m, name)
    assert fn is getattr(m.functional, name)
    options = options.copy()
    target = x
    if options.pop("shift", False):
        options["M"] = x[..., :1, :].detach() / 4
        target = x - options["M"]
    elif name == "pca_lowrank" and options.get("center", True):
        target = x - x.mean(dim=-2, keepdim=True)
    with m.random.fork_rng(devices=[]):
        m.manual_seed(seed)
        u, s, v = fn(A=x, **options)
        following = m.rand(3)
    # A sign or complex phase can differ for each singular vector.
    reconstructed = (u * s.unsqueeze(-2)) @ v.mH
    residual = (target - reconstructed).abs().square().sum()
    s.sum().backward()
    return (u.shape, v.shape), [
        to_torch(t.detach().resolve_conj()) for t in (s, reconstructed, residual, x.grad, following)
    ]


@pytest.mark.parametrize("name,options,wide,batch,dtype", [
    ("svd_lowrank", {"q": 2, "niter": 0}, False, False, torch.float64),
    ("svd_lowrank", {"q": 2, "shift": True}, True, True, torch.complex128),
    ("svd_lowrank", {"q": None, "niter": None}, False, False, torch.float32),
    ("pca_lowrank", {}, False, True, torch.float64),
    ("pca_lowrank", {"q": 2, "center": False, "niter": 1}, True, False, torch.complex128),
    ("pca_lowrank", {"q": 2}, False, True, torch.complex128),
])
@pytest.mark.parametrize("seed", [23, 57])
def test_lowrank(name, options, wide, batch, dtype, seed):
    data = torch.randn((2, 5, 3) if batch else (5, 3), dtype=dtype,
                       generator=torch.Generator().manual_seed(713))
    if wide:
        data = data.mT
    expected = decompose(torch, name, data, options, seed)
    actual = decompose(torch2rust, name, data, options, seed)
    assert actual[0] == expected[0]
    torch.testing.assert_close(actual[1], expected[1])


@pytest.mark.parametrize("name,options,dtype", [
    ("svd_lowrank", {}, "int64"),
    ("pca_lowrank", {}, "int32"),
    ("pca_lowrank", {"center": False}, "int64"),
    ("svd_lowrank", {"q": -1}, "float32"),
    ("pca_lowrank", {"q": 4}, "float32"),
    ("pca_lowrank", {"niter": -1}, "float32"),
    ("pca_lowrank", {"niter": None}, "float32"),
])
def test_lowrank_errors(name, options, dtype):
    def run(m):
        with m.random.fork_rng(devices=[]):
            return getattr(m, name)(m.ones(4, 3, dtype=getattr(m, dtype)), **options)

    with pytest.raises((RuntimeError, ValueError, TypeError)) as expected:
        run(torch)
    with pytest.raises(expected.type) as actual:
        run(torch2rust)
    if expected.type is ValueError:
        assert str(actual.value) == str(expected.value)
