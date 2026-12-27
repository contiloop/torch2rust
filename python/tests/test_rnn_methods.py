# SPDX-License-Identifier: BSD-3-Clause
"""Recurrent parameter order, packed sizes, permutations and validation."""

import importlib
import warnings

import pytest
import torch


def make(m, name, first=False, bias=True):
    cls = getattr(m.nn, name)
    if name == "RNNCellBase":
        return cls(3, 4, bias, 2)
    if name.endswith("Cell"):
        return cls(3, 4, bias=bias)
    opts = dict(batch_first=first, bidirectional=True, num_layers=2, bias=bias)
    if name == "LSTM":
        opts["proj_size"] = 2
    if name == "RNNBase":
        return cls("GRU", 3, 4, **opts)
    return cls(3, 4, **opts)


def reset(m, name, bias):
    m.manual_seed(728)
    model = make(m, name, bias=bias)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    model.extra = m.nn.Parameter(m.zeros(3))
    params = list(model.parameters())
    versions = [p._version for p in params]
    assert model.reset_parameters() is None
    assert all(a is b for a, b in zip(params, model.parameters(), strict=True))
    return initial, model.state_dict(), [p._version - v for p, v in zip(params, versions)], m.rand(3)


def sizes(m, name, first, packed):
    model = make(m, name, first)
    x = m.ones(5, 3) if packed else m.ones((2, 4, 3) if first else (4, 2, 3))
    batches = m.tensor([3, 2]) if packed else None
    shape = model.get_expected_hidden_size(x, batches)
    h = m.arange(4 * shape[1] * shape[2], dtype=m.float32).reshape(shape).requires_grad_()
    hx = h
    if name == "LSTM":
        cell = model.get_expected_cell_size(x, batches)
        hx = (h, m.ones(cell, requires_grad=True))
    assert model.check_input(x, batches) is None
    assert model.check_hidden_size(h, shape) is None
    assert model.check_forward_args(x, hx, batches) is None
    assert model.permute_hidden(hx, None) is hx
    idx = m.tensor([1, 0, 1])
    out = model.permute_hidden(hx, idx)
    y = out[0] + out[1][:, :, :2] if name == "LSTM" else out
    y.sum().backward()
    return shape, out, h.grad, hx[1].grad if name == "LSTM" else None


def failures(m):
    layer = make(m, "LSTM")
    x, h, c = m.ones(5, 2, 3), m.ones(4, 2, 2), m.ones(4, 2, 4)
    calls = [
        lambda: layer.check_input(x.double(), None),
        lambda: layer.check_input(h, None),
        lambda: layer.check_input(x, m.tensor([2])),
        lambda: layer.check_input(x[0], None),
        lambda: layer.check_hidden_size(h, (1, 2, 3)),
        lambda: layer.check_hidden_size(c, (1, 2, 3), "want {0} found {1}"),
        lambda: layer.check_forward_args(x, (c, c), None),
        lambda: layer.check_forward_args(x, (h, h), None),
        lambda: make(m, "GRU").check_forward_args(x, h, None),
    ]
    errors = []
    for call in calls:
        with pytest.raises((RuntimeError, ValueError)) as exc:
            call()
        errors.append((type(exc.value).__name__, str(exc.value)))
    return errors


def permutation(m, device="cpu"):
    rnn = importlib.import_module(f"{m.__name__}.nn.modules.rnn")
    x = m.arange(12, dtype=m.float32, device=device).reshape(3, 4)
    idx = m.tensor([1, 0], device=device)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        outputs = rnn.apply_permutation(x, idx), rnn.apply_permutation(x, idx, dim=0)
    return outputs, [(w.category.__name__, str(w.message)) for w in seen]


def compare(run, *args):
    import torch2rust
    from compare import check

    check(run(torch, *args), run(torch2rust, *args))


@pytest.mark.parametrize("name", ["RNNBase", "RNNCellBase", "RNN", "LSTM", "GRU",
                                  "RNNCell", "GRUCell", "LSTMCell"])
@pytest.mark.parametrize("bias", [False, True])
def test_reset(name, bias):
    compare(reset, name, bias)


@pytest.mark.parametrize("name", ["RNNBase", "RNN", "GRU", "LSTM"])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_sizes(name, first, packed):
    compare(sizes, name, first, packed)


@pytest.mark.parametrize("run", [failures, permutation])
def test_helpers(run):
    compare(run)


def registration(m):
    events = []

    class Custom(m.nn.GRU):
        def flatten_parameters(self):
            names = self._flat_weights_names
            events.append(("flatten", tuple(names)))
            assert all(w is getattr(self, key) for w, key in zip(self._flat_weights, names, strict=True))

        def reset_parameters(self):
            events.append(("reset", tuple(self.state_dict())))
            super().reset_parameters()

    m.manual_seed(123)
    layer = Custom(3, 4, num_layers=2, bidirectional=True)
    layer.weight_hh_l0 = layer.weight_ih_l0
    layer.reset_parameters()
    return events, layer.state_dict(), m.rand(2)


def test_registration_order():
    compare(registration)



def test_mps_permutation():
    from compare import both_have_mps

    if not both_have_mps():
        pytest.skip("MPS required in both libraries")
    compare(permutation, "mps")
