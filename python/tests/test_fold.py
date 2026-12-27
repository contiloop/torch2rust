# SPDX-License-Identifier: BSD-3-Clause
"""Sliding image blocks and their adjoint."""

import pytest
import torch
import torch2rust

from opinfo import check_values


@pytest.mark.parametrize("batch", [(), (0,), (2,)])
@pytest.mark.parametrize("options", [dict(kernel_size=2), dict(kernel_size=(2, 3), dilation=(2, 1), padding=(1, 0), stride=(1, 2))])
def test_fold(batch, options):
    def run(m):
        size = batch + (2, 5, 4)
        x = m.arange(torch.Size(size).numel(), dtype=m.float64).reshape(size).transpose(-1, -2).requires_grad_()
        unfold = m.nn.Unfold(**options)
        fold = m.nn.Fold((4, 5), **options)
        columns = unfold(x)
        output = fold(columns)
        output.square().sum().backward()
        return repr(unfold), repr(fold), columns, output, x.grad

    check_values(run(torch), run(torch2rust))


@pytest.mark.parametrize("call", [
    lambda m: m.nn.functional.unfold(m.ones(2, 3), 2),
    lambda m: m.nn.functional.unfold(m.ones(2, 3, 4), 5),
    lambda m: m.nn.functional.unfold(m.ones(2, 3, 4), 2, stride=0),
    lambda m: m.nn.functional.unfold(m.ones(2, 3, 4, dtype=m.long), 2),
    lambda m: m.nn.functional.fold(m.ones(3, 5), (4, 4), 2),
    lambda m: m.nn.functional.fold(m.ones(4, 5), (4, 4), 2),
])
def test_errors(call):
    with pytest.raises(Exception) as expected:
        call(torch)
    with pytest.raises(type(expected.value)):
        call(torch2rust)
