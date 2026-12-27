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


def mps_lstm(m, first, bidirectional, bias):
    leaves = []

    def values(*shape):
        count = 1
        for dim in shape:
            count *= dim
        x = m.tensor([((i + 3 * len(leaves)) % 13 - 6) / 32 for i in range(count)],
                     device="mps", dtype=m.float32).reshape(shape).requires_grad_()
        leaves.append(x)
        return x

    directions = 2 if bidirectional else 1
    x = values(2, 4, 2) if first else values(4, 2, 2)
    hx = [values(2 * directions, 2, 3) for _ in range(2)]
    params = []
    for i in range(2 * directions):
        params.extend([values(12, 2 if i < directions else 3 * directions), values(12, 3)])
        if bias:
            params.extend([values(12), values(12)])
    result = m._lstm_mps(x, hx, params, bias, 2, 0.0, True, bidirectional, first)
    sum(t.square().sum() for t in result[:3]).backward()
    return [t.detach().cpu() for t in result], [t.grad.cpu() for t in leaves]


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_mps_lstm(first, bidirectional, bias):
    import torch2rust
    from compare import both_have_mps, check

    if not both_have_mps():
        pytest.skip("MPS required in both libraries")
    args = first, bidirectional, bias
    check(mps_lstm(torch, *args), mps_lstm(torch2rust, *args), tolerance=(1e-4, 1e-4))


def padded(m, first, side):
    seq = [m.arange(n * 3, dtype=m.float64).reshape(n, 3).requires_grad_() for n in (1, 4, 0, 2)]
    result = m.nn.utils.rnn.pad_sequence(iter(seq), first, -0.25, side)
    result.square().sum().backward()
    return result.detach(), [x.grad for x in seq]


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("side", ["left", "right"])
def test_pad_sequence(first, side):
    import torch2rust
    from compare import check

    check(padded(torch, first, side), padded(torch2rust, first, side))
