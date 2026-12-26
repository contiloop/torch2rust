# SPDX-License-Identifier: BSD-3-Clause
"""What ``print`` shows, character by character."""

import itertools
import math
import random

import pytest
import torch
import torch2rust
from compare import from_torch

VALUES = {
    "integers as floats": [0.0, 1.0, -2.0],
    "fractions": [0.5, 1.25, -3.0],
    "rounding": [0.00005, 0.00015, 1.00005, 2.5, 0.125],
    "large": [1e9, 1.0],
    "large integers": [1e9, 2e9],
    "small": [1e-5, 1.0],
    "wide": [0.001, 1000.0],
    "special": [math.inf, -math.inf, math.nan, 1.0],
    "special and fractions": [math.inf, math.nan, 1.5],
    "only special": [math.inf, math.nan],
    "zeros": [0.0, -0.0],
    "negative zero and a fraction": [-0.0, 1.5],
    "one third": [1 / 3, 2 / 3, 1e3 / 3],
    "limits": [3.4e38, 1e-38],
}


def both(text_of, tensor):
    expected, actual = text_of(tensor), text_of(from_torch(tensor))
    assert actual == expected


@pytest.mark.parametrize("name", VALUES)
def test_numbers(name):
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        both(repr, torch.tensor(VALUES[name], dtype=dtype))
        both(repr, torch.tensor(VALUES[name][0], dtype=dtype))
        both(str, torch.tensor([VALUES[name], VALUES[name][::-1]], dtype=dtype))


def test_integers():
    for dtype in (torch.int64, torch.int32, torch.uint8):
        both(repr, torch.tensor([0, 1, 100, 7], dtype=dtype))
        both(repr, torch.tensor(5, dtype=dtype))
    both(repr, torch.tensor([-5, 2**62]))
    both(repr, torch.tensor([[True, False]]))
    both(repr, torch.tensor(True))


SHAPES = [(0,), (0, 3), (2, 0), (1,), (30,), (2, 3), (3, 40), (2, 3, 4), (1, 1, 1, 1), (2, 2, 2, 2), (1001,), (1000,), (7, 200), (200, 7), (50, 50),
          (10, 11, 12), (3, 4, 100), (2, 2, 300, 2)]  # fmt: skip


@pytest.mark.parametrize("shape", SHAPES)
def test_shapes(shape):
    count = math.prod(shape)
    both(repr, torch.arange(count).reshape(shape))
    both(repr, (torch.arange(count, dtype=torch.float32) / 7).reshape(shape))
    both(repr, torch.arange(count, dtype=torch.float64).reshape(shape))
    both(repr, (torch.arange(count) % 3 == 0).reshape(shape))


def test_random_tensors():
    rng = random.Random(0)
    for _ in range(300):
        shape = [rng.randint(1, 9) for _ in range(rng.randint(0, 4))]
        scale = 10.0 ** rng.randint(-7, 9)
        dtype = rng.choice([torch.float32, torch.float64])
        x = (torch.rand(shape, dtype=dtype) - 0.5) * scale
        both(repr, x.round() if rng.random() < 0.3 else x)


def test_views():
    x = torch.arange(24.0).reshape(4, 6)
    for view in (lambda t: t.t(), lambda t: t[1:, ::2], lambda t: t[0].expand(2, 6)):
        assert repr(view(from_torch(x))) == repr(view(x))


def test_history(m):
    x = m.ones(2, requires_grad=True)
    assert repr(x) == "tensor([1., 1.], requires_grad=True)"
    assert repr(x * 2) == "tensor([2., 2.], grad_fn=<MulBackward0>)"
    assert repr(x.sum()) == "tensor(2., grad_fn=<SumBackward0>)"
    long = m.arange(12.0).reshape(1, 12) * x.sum()
    assert repr(long).endswith("]],\n       grad_fn=<MulBackward0>)")
    assert repr(m.ones(2, dtype=m.float64)[0:1]) == "tensor([1.], dtype=torch.float64)"


def test_devices():
    assert repr(torch2rust.ones(2, 3, device="meta")) == repr(torch.ones(2, 3, device="meta"))
    device = "cuda" if torch2rust.cuda.is_available() else "mps"
    if device == "cuda" or (torch2rust.backends.mps.is_available() and torch.backends.mps.is_available()):
        for x in (torch.arange(6.0).reshape(2, 3) / 3, torch.arange(3)):
            assert repr(from_torch(x).to(device)) == repr(x.to(device))


def test_contents(m):
    assert m.ones(2).__repr__(tensor_contents="abc") == "tensor(abc)"


OPTIONS = [
    {"precision": 2},
    {"edgeitems": 1, "threshold": 5},
    {"linewidth": 40},
    {"sci_mode": True},
    {"sci_mode": False},
    {"profile": "short"},
    {"profile": "full"},
    {"threshold": 3, "edgeitems": 0},
]


@pytest.mark.parametrize("options", OPTIONS, ids=str)
def test_options(options):
    try:
        for m in (torch, torch2rust):
            m.set_printoptions(**options)
        for shape in ((3,), (4, 5), (3, 3, 3), (1200,)):
            both(repr, torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) / 3)
            both(repr, torch.arange(math.prod(shape)).reshape(shape))
        both(repr, torch.tensor([1e-6, 1.0, 1e6]))
        assert torch._tensor_str.get_printoptions() == torch2rust._tensor_str.get_printoptions()
    finally:
        for m in (torch, torch2rust):
            m.set_printoptions(profile="default")


def test_default_type():
    try:
        for m in (torch, torch2rust):
            m.set_default_dtype(m.float64)
        for dtype, shape in itertools.product((torch.float32, torch.float64, torch.int64), ((2,), (0,))):
            both(repr, torch.zeros(shape, dtype=dtype))
    finally:
        for m in (torch, torch2rust):
            m.set_default_dtype(m.float32)
