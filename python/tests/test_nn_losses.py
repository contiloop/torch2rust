# SPDX-License-Identifier: BSD-3-Clause
"""Losses and distances compared with the installed PyTorch, including backward."""

import pytest
import torch

CASES = [
    ("CosineEmbeddingLoss", "cosine_embedding_loss", dict(margin=0.2)),
    ("MarginRankingLoss", "margin_ranking_loss", dict(margin=0.5)),
    ("TripletMarginLoss", "triplet_margin_loss", dict(swap=True, p=1.5)),
    ("GaussianNLLLoss", "gaussian_nll_loss", dict(full=True, eps=0.2)),
    ("BCELoss", "binary_cross_entropy", dict(weight=[0.25, 1.5, 0.5])),
    ("SmoothL1Loss", "smooth_l1_loss", dict(beta=0.25)),
    ("SmoothL1Loss", "smooth_l1_loss", dict(beta=0.0)),
    ("HuberLoss", "huber_loss", dict(delta=0.25)),
    ("SoftMarginLoss", "soft_margin_loss", {}),
    ("HingeEmbeddingLoss", "hinge_embedding_loss", dict(margin=0.5)),
    ("MultiLabelSoftMarginLoss", "multilabel_soft_margin_loss", dict(weight=[1., 2., 3.])),
    ("KLDivLoss", "kl_div", {}),
    ("KLDivLoss", "kl_div", dict(log_target=True)),
    ("PoissonNLLLoss", "poisson_nll_loss", dict(full=True, log_input=False)),
]


def evaluate(m, case, reduction, dtype, device, functional):
    name, fn, opts = case
    def tensor(values):
        return m.tensor(values, dtype=getattr(m, dtype), device=device)
    x = tensor([[0., 0.5, 1.], [0.3, 0.4, 0.8]]).requires_grad_()
    y = tensor([[1., 0.25, 0.], [0., 1., 0.5]])
    if name in ("SoftMarginLoss", "HingeEmbeddingLoss"):
        y = y * 2 - 1
    if name == "PoissonNLLLoss":
        y = y * 4
    opts = dict(opts)
    if "weight" in opts:
        opts["weight"] = tensor(opts["weight"])
    opts["reduction"] = reduction
    args = (x, y)
    if name == "CosineEmbeddingLoss":
        args = x, y, tensor([1., -1.])
    if name == "MarginRankingLoss":
        args = x, y, y * 2 - 1
    if name == "TripletMarginLoss":
        args = x, y, y + 0.25
    if name == "GaussianNLLLoss":
        args = x, y, tensor([0.1, 0.75]).requires_grad_()
    if functional:
        result = getattr(m.nn.functional, fn)(*args, **opts)
        state = ()
    else:
        module = getattr(m.nn, name)(**opts)
        result = module(*args)
        state = repr(module), tuple(module.state_dict().items())
    result.backward(m.ones_like(result))
    return result, x.grad, state, args[-1].grad if name == "GaussianNLLLoss" else None


@pytest.mark.parametrize("device,dtype", [("cpu", "float32"), ("cpu", "float64"), ("mps", "float32")])
@pytest.mark.parametrize("case", CASES)
def test_losses(case, device, dtype):
    import torch2rust
    from opinfo import check_values
    if device == "mps" and not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")
    reductions = ["none", "sum", "mean"]
    if case[0] == "KLDivLoss":
        reductions.append("batchmean")
    for reduction in reductions:
        for functional in (True, False):
            args = case, reduction, dtype, device, functional
            check_values(evaluate(torch, *args), evaluate(torch2rust, *args))


@pytest.mark.parametrize("fn,opts", [
    ("smooth_l1_loss", dict(beta=-1.)),
    ("huber_loss", dict(delta=0.)),
    ("binary_cross_entropy", {}),
    ("kl_div", dict(reduction="invalid")),
])
def test_loss_errors(fn, opts):
    import torch2rust
    def call(m):
        return getattr(m.nn.functional, fn)(m.tensor([-0.5]), m.ones(1), **opts)
    with pytest.raises((ValueError, RuntimeError)) as expected:
        call(torch)
    with pytest.raises(type(expected.value)):
        call(torch2rust)


def distances(m, name, fn, kwargs):
    x = m.tensor([[0., 0., 0.], [0.01, 0.02, 0.03], [3., -4., 1.]], requires_grad=True)
    y = m.tensor([[0.5, 0.25, 1.]], requires_grad=True)
    layer = getattr(m.nn, name)(**kwargs)
    result = layer(x, y)
    other = getattr(m.nn.functional, fn)(x, y, **kwargs)
    result.backward(m.ones_like(result))
    return result, other, x.grad, y.grad, repr(layer), tuple(layer.state_dict())


@pytest.mark.parametrize("name,fn,kwargs", [
    ("CosineSimilarity", "cosine_similarity", dict(dim=-1, eps=0.125)),
    ("PairwiseDistance", "pairwise_distance", dict(p=1.5, eps=0.01, keepdim=True)),
])
def test_distance(name, fn, kwargs):
    import torch2rust
    from opinfo import check_values
    args = name, fn, kwargs
    check_values(distances(torch, *args), distances(torch2rust, *args))
