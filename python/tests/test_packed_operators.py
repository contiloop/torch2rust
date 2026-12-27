# SPDX-License-Identifier: BSD-3-Clause
"""Raw packed sequences preserve data layout and route gradients to active samples."""

import pytest
import torch


def run(m, first, total):
    x = m.arange(30, dtype=m.float64).reshape(5, 3, 2).requires_grad_()
    data, sizes = m._pack_padded_sequence(x.transpose(0, 1) if first else x, m.tensor([4, 3, 1]), first)
    y, lengths = m._pad_packed_sequence(data, sizes, first, -0.75, total)
    y.square().sum().backward()
    return data.detach(), sizes, y.detach(), lengths, x.grad


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("total", [0, 4, 6])
def test_packed(first, total):
    import torch2rust
    from compare import check

    check(run(torch, first, total), run(torch2rust, first, total))
