# SPDX-License-Identifier: BSD-3-Clause
"""Direct torch recurrent operators, including their packed overloads and gradients."""

import pytest
import torch


MODES = [("rnn_relu", 1), ("rnn_tanh", 1), ("gru", 3), ("lstm", 4)]


def run(m, name, gates, kind, bias, project=False):
    leaves = []

    def tensor(*shape):
        count = 1
        for size in shape:
            count *= size
        x = m.tensor([((i * 3 + len(leaves)) % 17 - 8) / 32 for i in range(count)],
                     dtype=m.float64).reshape(shape).requires_grad_()
        leaves.append(x)
        return x

    packed = kind == "data"
    cell = kind == "cell"
    hidden = 2 if project else 3
    x = tensor(2, 4) if cell else tensor(6, 4) if packed else tensor(2, 4, 4)
    dims = (2,) if cell else (4, 2)
    h = tensor(*dims, hidden)
    hx = (h, tensor(*dims, 3)) if gates == 4 else h
    params = []
    for i in range(1 if cell else 4):
        params.extend([tensor(3 * gates, 4 if i < 2 else hidden * 2), tensor(3 * gates, hidden)])
        if bias:
            params.extend([tensor(3 * gates), tensor(3 * gates)])
        if project:
            params.append(tensor(hidden, 3))
    if cell:
        out = getattr(m, name + "_cell")(x, hx, *params)
    else:
        args = [x, m.tensor([2, 2, 1, 1], dtype=m.int64)] if packed else [x]
        args.extend([hx, params, bias, 2, 0.0, True, True])
        if not packed:
            args.append(True)
        out = getattr(m, name)(*args)
    outputs = (out,) if isinstance(out, m.Tensor) else tuple(out)
    loss = sum(t.square().sum() for t in outputs)
    loss.backward()
    return tuple(t.detach() for t in outputs), [t.grad for t in leaves]


@pytest.mark.parametrize("name,gates", MODES)
@pytest.mark.parametrize("kind", ["cell", "input", "data"])
@pytest.mark.parametrize("bias", [False, True])
def test_recurrent_operators(name, gates, kind, bias):
    import torch2rust
    from compare import check

    args = name, gates, kind, bias
    check(run(torch, *args), run(torch2rust, *args))


@pytest.mark.parametrize("kind", ["input", "data"])
@pytest.mark.parametrize("bias", [False, True])
def test_projected_lstm(kind, bias):
    import torch2rust
    from compare import check

    args = "lstm", 4, kind, bias, True
    check(run(torch, *args), run(torch2rust, *args))
