# SPDX-License-Identifier: BSD-3-Clause
"""Recurrent modules compared with the installed PyTorch."""

import math

import pytest
import torch

from opinfo import check_values


def sample(m, shape):
    values = [((i * 7) % 19 - 9) / 10 for i in range(math.prod(shape))]
    return m.tensor(values, dtype=m.float64).reshape(shape).requires_grad_()


def run(m, name, batched, supplied, opts):
    m.manual_seed(529)
    layer = getattr(m.nn, name)(3, 4, dtype=m.float64, **opts)
    state = layer.state_dict()
    cell = name.endswith("Cell")
    batch = (2,) if batched else ()
    prefix = () if cell else (opts.get("num_layers", 1) * (2 if opts.get("bidirectional") else 1),)
    shape = batch if cell else batch + (5,) if opts.get("batch_first") else (5,) + batch
    x = sample(m, shape + (3,))
    initial = []
    if supplied:
        initial.append(sample(m, prefix + batch + (opts.get("proj_size", 4),)))
        if name.startswith("LSTM"):
            initial.append(sample(m, prefix + batch + (4,)))
    hx = tuple(initial) if len(initial) == 2 else initial[0] if initial else None
    result = layer(x, hx)
    outputs = []

    def collect(y):
        if isinstance(y, tuple):
            for item in y:
                collect(item)
        else:
            outputs.append(y)

    collect(result)
    loss = outputs[0].square().sum()
    for y in outputs[1:]:
        loss = loss + y.square().sum()
    loss.backward()
    gradients = [p.grad for p in [x, *initial, *layer.parameters()]]
    assert all(g is not None for g in gradients)
    return repr(layer), list(state), tuple(state.values()), result, gradients


@pytest.mark.parametrize("name", ["LSTMCell", "GRUCell", "RNNCell"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("supplied", [False, True])
def test_cell(name, batched, supplied):
    import torch2rust

    opts = dict(bias=supplied)
    if name == "RNNCell" and batched:
        opts["nonlinearity"] = "relu"
    args = name, batched, supplied, opts
    check_values(run(torch, *args), run(torch2rust, *args))


@pytest.mark.parametrize("name", ["LSTMCell", "GRUCell", "RNNCell"])
@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 5)])
def test_cell_errors(name, shape):
    import torch2rust

    def error(m):
        with pytest.raises(Exception) as exc:
            getattr(m.nn, name)(3, 4)(m.ones(shape))
        return type(exc.value), str(exc.value)

    assert error(torch) == error(torch2rust)


@pytest.mark.parametrize("name", ["LSTM", "GRU", "RNN"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("supplied", [False, True])
def test_sequence(name, batched, supplied):
    import torch2rust

    args = name, batched, supplied, sequence_options(name, batched, supplied)
    check_values(run(torch, *args), run(torch2rust, *args))


def sequence_options(name, batched, supplied):
    opts = dict(num_layers=2, bidirectional=True, batch_first=batched, bias=supplied)
    if name == "LSTM":
        opts["proj_size"] = 2
    if name == "RNN":
        opts["nonlinearity"] = "relu"
    return opts


@pytest.mark.parametrize("name", ["LSTM", "GRU", "RNN"])
@pytest.mark.parametrize("opts", [dict(num_layers=0), dict(dropout=1.2)])
def test_sequence_errors(name, opts):
    import torch2rust

    def error(m):
        with pytest.raises(Exception) as exc:
            getattr(m.nn, name)(3, 4, **opts)
        return type(exc.value), str(exc.value)

    assert error(torch) == error(torch2rust)


def packed_case(m, name, sorted_input):
    m.manual_seed(237)
    opts = sequence_options(name, True, True)
    layer = getattr(m.nn, name)(3, 4, dtype=m.float64, **opts)
    x = sample(m, (3, 5, 3))
    lengths = [5, 3, 2] if sorted_input else [2, 5, 3]
    utils = m.nn.utils.rnn
    packed = utils.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=sorted_input)
    initial = [sample(m, (4, 3, opts.get("proj_size", 4)))]
    if name == "LSTM":
        initial.append(sample(m, (4, 3, 4)))
    out, state = layer(packed, tuple(initial) if len(initial) == 2 else initial[0])
    padded, sizes = utils.pad_packed_sequence(out, batch_first=True, total_length=6, padding_value=-1.5)
    loss = padded.square().sum()
    for y in state if isinstance(state, tuple) else (state,):
        loss = loss + y.square().sum()
    loss.backward()
    return tuple(out), state, padded, sizes, [p.grad for p in [x, *initial, *layer.parameters()]]


@pytest.mark.parametrize("name", ["LSTM", "GRU", "RNN"])
@pytest.mark.parametrize("sorted_input", [False, True])
def test_packed(name, sorted_input):
    import torch2rust

    check_values(packed_case(torch, name, sorted_input), packed_case(torch2rust, name, sorted_input))


def custom_layer(m):
    class Network(m.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = m.nn.RNN(3, 4, nonlinearity="relu", bidirectional=True)

        def forward(self, x):
            return self.encoder(x)[0]

    m.manual_seed(823)
    net = Network()
    saved = {k: v.clone() for k, v in net.state_dict().items()}
    net.encoder.reset_parameters()
    net.load_state_dict(saved)
    p = m.nn.Parameter(m.ones_like(net.encoder.weight_ih_l0))
    net.encoder.weight_ih_l0 = p
    assert net.encoder.all_weights[0][0] is p
    y = net(m.ones(5, 2, 3))
    y.sum().backward()
    return net.encoder.nonlinearity, y, p.grad, list(saved)


def test_custom_recurrent_layer():
    import torch2rust

    check_values(custom_layer(torch), custom_layer(torch2rust))


@pytest.mark.parametrize("name", ["LSTM", "GRU", "RNN"])
@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 2, 3)])
def test_sequence_state_errors(name, shape):
    import torch2rust

    def error(m):
        h = m.ones(4)
        with pytest.raises(Exception) as exc:
            getattr(m.nn, name)(3, 4)(m.ones(shape), (h, h) if name == "LSTM" else h)
        return type(exc.value), str(exc.value)

    assert error(torch) == error(torch2rust)
