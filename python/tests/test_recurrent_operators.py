# SPDX-License-Identifier: BSD-3-Clause
"""Direct torch recurrent operators, including their packed overloads and gradients."""

import pytest
import torch


MODES = [("rnn_relu", 1), ("rnn_tanh", 1), ("gru", 3), ("lstm", 4)]


def run(m, name, gates, kind, bias, project=False, dropout=0.0, dtype="float64"):
    leaves = []

    def tensor(*shape):
        count = 1
        for size in shape:
            count *= size
        x = m.tensor([((i * 3 + len(leaves)) % 17 - 8) / 32 for i in range(count)],
                     dtype=getattr(m, dtype)).reshape(shape).requires_grad_()
        leaves.append(x)
        return x

    packed = kind == "data"
    cell = kind == "cell"
    hidden = 2 if project else 3
    x = tensor(2, 4) if cell else tensor(6, 4) if packed else tensor(2, 4, 4)
    if kind == "time":
        x = x.transpose(0, 1)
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
        args.extend([hx, params, bias, 2, dropout, True, True])
        if not packed:
            args.append(kind != "time")
        out = getattr(m, name)(*args)
    outputs = (out,) if isinstance(out, m.Tensor) else tuple(out)
    loss = sum(t.square().sum() for t in outputs)
    loss.backward()
    return tuple(t.detach() for t in outputs), [t.grad for t in leaves]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name,gates,project", [(n, g, False) for n, g in MODES] + [("lstm", 4, True)])
@pytest.mark.parametrize("kind", ["input", "data", "time"])
@pytest.mark.parametrize("bias", [False, True])
def test_sequence(name, gates, project, kind, bias, dtype):
    import torch2rust
    from compare import check

    args = name, gates, kind, bias, project, 1.0 if kind == "time" else 0.0, dtype
    check(run(torch, *args), run(torch2rust, *args))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name,gates", MODES)
@pytest.mark.parametrize("bias", [False, True])
def test_cell(name, gates, bias, dtype):
    import torch2rust
    from compare import check

    args = name, gates, "cell", bias
    check(run(torch, *args, dtype=dtype), run(torch2rust, *args, dtype=dtype))


def diagnostics(m, name, gates):
    x = m.ones(2, 4, dtype=m.float64)
    h = m.ones(2, 3, dtype=m.float64)
    hx = (h, h) if gates == 4 else h
    ih = m.ones(3 * gates, 4, dtype=m.float64)
    hh = m.ones(3 * gates, 3, dtype=m.float64)
    cell = getattr(m, name + "_cell")
    seq = getattr(m, name)
    hidden = h.unsqueeze(0)
    state = (hidden, hidden) if gates == 4 else hidden
    errors = []
    for fn, args, kind in [
        (cell, (x[0], hx, ih, hh), IndexError),
        (cell, (x, hx, ih[:1], hh), RuntimeError),
        (cell, (x[:1], hx, ih, hh), RuntimeError),
        (seq, (m.zeros(0, 2, 4, dtype=m.float64), state, [ih, hh], False, 1, 0.0, False, False, False), RuntimeError),
        (seq, (x.unsqueeze(0), state, [ih], False, 1, 0.0, False, False, False), RuntimeError),
    ]:
        with pytest.raises(kind) as exc:
            fn(*args)
        errors.append(str(exc.value))
    return errors


@pytest.mark.parametrize("name,gates", MODES)
def test_recurrent_errors(name, gates):
    import torch2rust

    assert diagnostics(torch, name, gates) == diagnostics(torch2rust, name, gates)


def gate_grad(m):
    x = m.tensor([(i - 32) / 8 for i in range(64)], dtype=m.float16, requires_grad=True)
    weights = m.tensor([(i + 1) / 37 for i in range(64)], dtype=x.dtype)
    (x.sigmoid() * weights).sum().backward()
    return x.grad


def test_half_sigmoid_gate_gradient():
    import torch2rust
    from compare import check

    check(gate_grad(torch), gate_grad(torch2rust), tolerance=(0, 0))


def packed_gru_grad(m, dtype):
    def values(shape, period=17):
        count = 1
        for n in shape:
            count *= n
        middle = period // 2
        data = [((i * 37 + 11) % period - middle) / (middle / 2) for i in range(count)]
        return m.tensor(data, dtype=getattr(m, dtype)).reshape(shape)

    # The last two time steps have the same active batch. Both the intermediate
    # output and the final state contribute to the gradient of the earlier step.
    leaves = [values(shape).requires_grad_() for shape in [(4, 4), (1, 2, 3), (9, 4), (9, 3)]]
    outputs = m.gru(leaves[0], m.tensor([2, 1, 1]), leaves[1], leaves[2:], False, 1, 0.0, True, False)
    m.autograd.backward(outputs, [values(t.shape, 19) for t in outputs])
    return [leaf.grad for leaf in leaves]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_packed_gru_grad(dtype):
    import torch2rust
    from compare import check

    check(packed_gru_grad(torch, dtype), packed_gru_grad(torch2rust, dtype))
