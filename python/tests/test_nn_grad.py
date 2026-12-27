# SPDX-License-Identifier: BSD-3-Clause
"""Convolution input and weight gradients from the public helpers."""

import inspect
import math

import pytest
import torch
import torch2rust

from opinfo import check_values


def example(m, rank, part, grouped):
    def data(size):
        return m.arange(math.prod(size), dtype=m.float64).reshape(size) / 11

    groups = 2 if grouped else 1
    x = data((2, 2) + (5,) * rank)
    weight = data((4, 2 // groups) + (2,) * rank)
    options = dict(stride=(2,) * rank, padding=1, dilation=2, groups=groups) if grouped else {}
    grad = data((2, 4) + ((3,) if grouped else (4,)) * rank)
    function = getattr(m.nn.grad, f"conv{rank}d_{part}")
    args = (x.shape, weight) if part == "input" else (x, weight.shape)
    return function(*args, grad, **options)


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("part", ["input", "weight"])
@pytest.mark.parametrize("grouped", [False, True])
def test_grad(rank, part, grouped):
    name = f"conv{rank}d_{part}"
    signatures = [inspect.signature(getattr(m.nn.grad, name)) for m in (torch, torch2rust)]
    assert signatures[0] == signatures[1]
    check_values(example(torch, rank, part, grouped), example(torch2rust, rank, part, grouped))


def test_bad_groups():
    def run(m):
        return m.nn.grad.conv2d_weight(m.ones(1, 2, 4, 4), (3, 2, 2, 2), m.ones(1, 3, 3, 3), groups=0)

    with pytest.raises(Exception) as expected:
        run(torch)
    with pytest.raises(type(expected.value)):
        run(torch2rust)
