# SPDX-License-Identifier: BSD-3-Clause
"""Adaptive classification, including skipped tails and restored parameters."""

import pytest
import torch


def exercise(m, labels, dtype="float64", device="cpu"):
    m.manual_seed(721)
    cls = m.nn.AdaptiveLogSoftmaxWithLoss
    assert cls is m.nn.modules.adaptive.AdaptiveLogSoftmaxWithLoss
    layer = cls(8, 11, [3, 7], div_value=2, head_bias=True, dtype=getattr(m, dtype))
    initial = [(name, p.clone()) for name, p in layer.state_dict().items()]
    layer.reset_parameters()
    reset = [(name, p.clone()) for name, p in layer.state_dict().items()]
    params = list(layer.parameters())
    layer.load_state_dict(dict(initial))
    assert all(a is b for a, b in zip(params, layer.parameters(), strict=True))
    restored = list(layer.state_dict().items())
    layer.to(device)
    y = m.tensor(labels, dtype=m.long, device=device)
    x = m.arange(y.numel() * 8, dtype=getattr(m, dtype), device=device) / 16
    x = x.reshape((*y.shape, 8)).requires_grad_()
    out = layer(input_=x, target_=y)
    out.loss.backward()
    grads = [p.grad.clone() if p.grad is not None else None for p in layer.parameters()]
    batch = x.detach().reshape(-1, 8).requires_grad_()
    scores = layer.log_prob(batch)
    scores.sum().backward()
    return (initial, reset, restored, repr(layer), layer.cutoffs, out, x.grad, scores,
            batch.grad, layer.predict(batch), grads, [p.grad for p in layer.parameters()])


@pytest.mark.parametrize("labels", [[8, 3, 0, 7, 2, 6, 10], [1, 2], [4], 9, 1, []])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_adaptive(labels, dtype):
    from compare import same, to_torch
    ref, got = same(lambda m: exercise(m, labels, dtype), works=True)
    for expected, actual in zip(ref[:3], got[:3], strict=True):
        for (_, a), (_, b) in zip(expected, actual, strict=True):
            assert torch.equal(a, to_torch(b))


def derivatives(m):
    m.manual_seed(892)
    layer = m.nn.AdaptiveLogSoftmaxWithLoss(16, 10, [2, 5], dtype=m.float64)
    x = m.ones((3, 16), dtype=m.float64, requires_grad=True)
    out = layer(x, m.tensor([4, 0, 3]))
    grads = m.autograd.grad(out.loss, (x, *layer.parameters()), create_graph=True,
                            allow_unused=True)
    return grads, m.autograd.grad(grads[0].sum(), x)


def test_derivatives():
    from compare import same
    same(derivatives, works=True)


@pytest.mark.parametrize("cutoffs", [[], [0], [2, 2], [5, 3], [10], [2.5]])
def test_cutoffs(cutoffs):
    from compare import same
    same(lambda m: m.nn.AdaptiveLogSoftmaxWithLoss(16, 10, cutoffs))


@pytest.mark.parametrize("labels", [[10], [-1], [2, 3], [[0]], 1, [1.0]])
def test_targets(labels):
    from compare import same
    same(lambda m: m.nn.AdaptiveLogSoftmaxWithLoss(16, 10, [2, 5])(
        m.ones((1, 16)), m.tensor(labels)))


def predictions(m, signs):
    m.manual_seed(713)
    layer = m.nn.AdaptiveLogSoftmaxWithLoss(8, 7, [2, 4], div_value=2)
    with m.no_grad():
        layer.head.weight.copy_(m.tensor([[-1.] * 8, [0.] * 8, [1.] * 8, [0.] * 8]))
    x = m.tensor([[s] * 8 for s in signs])
    calls = []
    handle = layer.tail[0].register_forward_hook(
        lambda module, args, result: calls.append(args[0].size(0)))
    best = layer.predict(x)
    handle.remove()
    return calls, best, layer.log_prob(x).argmax(dim=1)


@pytest.mark.parametrize("signs", [[-1.], [1.], [1., -1., 1.]])
def test_prediction_routing(signs):
    from compare import same
    same(lambda m: predictions(m, signs), works=True)


def forward_ad(m):
    m.manual_seed(8)
    layer = m.nn.AdaptiveLogSoftmaxWithLoss(8, 7, [2, 4], div_value=2, dtype=m.float64)
    fw = m.autograd.forward_ad
    with fw.dual_level():
        x = fw.make_dual(m.ones((3, 8), dtype=m.float64),
                         m.arange(24, dtype=m.float64).reshape(3, 8))
        out = layer(x, m.tensor([0, 3, 6]))
        return [fw.unpack_dual(t).tangent for t in (out.output, out.loss, layer.log_prob(x))]


def test_forward_ad():
    from compare import same
    same(forward_ad, works=True)
