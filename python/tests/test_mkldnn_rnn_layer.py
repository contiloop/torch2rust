# SPDX-License-Identifier: BSD-3-Clause
"""Compare the raw CPU LSTM layer and its derivatives where PyTorch provides it."""

import pytest
import torch


def run(m, reverse, create_graph, bias):
    def make(shape):
        n = 1
        for size in shape:
            n *= size
        return (m.arange(n, dtype=m.float32) / 32 - 0.15).reshape(shape).requires_grad_()

    ts = [make(shape) for shape in [(3, 2, 2), (8, 2), (8, 2), (8,), (8,), (2, 2), (2, 2)]]
    args = (*ts, reverse, [], 2, 2, 1, bias, False, False, True)
    y, h, c, workspace = m.mkldnn_rnn_layer(*args)
    # Workspace bytes and length belong to the backend and are never transferred.
    assert workspace.dtype == m.uint8 and workspace.dim() == 1
    roots = ts if bias else ts[:3] + ts[5:]
    grads = m.autograd.grad(y.sum() + h.sum() + c.sum(), tuple(roots), create_graph=create_graph)
    second = ()
    if create_graph:
        second = m.autograd.grad(sum(g.sum() for g in grads), tuple(roots))
    with m.no_grad():
        assert m.mkldnn_rnn_layer(*args)[3] is None
    return [v.detach() for v in (y, h, c, *grads, *second)]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_layer(reverse, create_graph, bias):
    if not torch.backends.mkldnn.is_available():
        pytest.skip("PyTorch built with MKLDNN is required for the raw CPU reference")
    import torch2rust
    from compare import check

    args = reverse, create_graph, bias
    check(run(torch, *args), run(torch2rust, *args))
