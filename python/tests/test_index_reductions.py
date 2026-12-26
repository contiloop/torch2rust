# SPDX-License-Identifier: BSD-3-Clause
"""Stable updates and reduction gradients at repeated indices."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("reduce", ["sum", "prod", "mean", "amax", "amin"])
@pytest.mark.parametrize("include", [False, True])
def test_repeated_indices(reduce, include):
    def run(m, device):
        x = m.tensor([2., 5., 4., 7.], device=device, requires_grad=True)
        src = m.tensor([3., 0., 5., 2., 4.], device=device, requires_grad=True)
        index = m.tensor([0, 0, 1, 1, 2], device=device)
        out = x.scatter_reduce(0, index, src, reduce, include_self=include)
        out.sum().backward()
        return [v.cpu().tolist() for v in (out, x.grad, src.grad)]

    expected = run(torch, "cpu")
    previous = torch2rust.get_num_threads()
    try:
        for count in (1, 2, 3, 8):
            torch2rust.set_num_threads(count)
            assert run(torch2rust, "cpu") == expected
    finally:
        torch2rust.set_num_threads(previous)
    if torch2rust.mps.is_available():
        assert run(torch2rust, "mps") == expected
