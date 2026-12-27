# SPDX-License-Identifier: BSD-3-Clause
"""Losses and distances compared with the installed PyTorch, including backward."""

import pytest
import torch

CASES = [
    ("MultiMarginLoss", "multi_margin_loss", dict(p=2, margin=0.5, weight=[0.5, 2., 3.])),
    ("MultiLabelMarginLoss", "multilabel_margin_loss", {}),
    ("TripletMarginWithDistanceLoss", "triplet_margin_with_distance_loss", dict(swap=True)),
    ("NLLLoss2d", "nll_loss", dict(ignore_index=1)),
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


def test_poisson_forward_keywords():
    from compare import same

    def run(m, key):
        x = m.tensor([0.5, 1.])
        return m.nn.PoissonNLLLoss().forward(**{key: x}, target=x)

    same(lambda m: run(m, "log_input"), works=True)
    same(lambda m: run(m, "input"))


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
    if name in ("MultiMarginLoss", "NLLLoss2d"):
        args = x, m.tensor([0, 1], device=device)
    if name == "MultiLabelMarginLoss":
        args = x, m.tensor([[0, -1, 2], [1, 1, -1]], device=device)
    if name in ("TripletMarginLoss", "TripletMarginWithDistanceLoss"):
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
            try:
                expected = evaluate(torch, *args)
            except NotImplementedError as exc:
                # PyTorch 2.12.1 has no MPS kernels for these two losses. Only
                # the reference runs on CPU. The implementation still runs on MPS.
                if device != "mps" or case[0] not in ("MultiMarginLoss", "MultiLabelMarginLoss"):
                    raise
                if "not currently implemented for the MPS device" not in str(exc):
                    raise
                from torch.utils._pytree import tree_map_only
                cpu = evaluate(torch, case, reduction, dtype, "cpu", functional)
                expected = tree_map_only(torch.Tensor, lambda t: t.to(device), cpu)
            check_values(expected, evaluate(torch2rust, *args))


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


def custom_distance(m):
    def distance(a, b):
        return ((a - b) ** 2).sum(-1)

    a = m.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    p = m.tensor([[0.5, 0.], [0.5, 1.]])
    n = m.tensor([[0., 1.], [1., 1.]])
    opts = dict(distance_function=distance, margin=1.5, swap=True, reduction="none")
    layer = m.nn.TripletMarginWithDistanceLoss(**opts)
    loss = layer(a, p, n)
    loss.sum().backward()
    return loss, a.grad, repr(layer), m.nn.functional.triplet_margin_with_distance_loss(a, p, n, **opts)


def test_custom_distance():
    import torch2rust
    from opinfo import check_values
    check_values(custom_distance(torch), custom_distance(torch2rust))


def changed_settings(m):
    x = m.tensor([[0.1, 0.4, 0.7], [0.9, 0.2, 0.3]], requires_grad=True)
    y = m.tensor([[0., 1., 1.], [1., 0., 0.]], requires_grad=True)
    loss = m.nn.BCELoss(weight=m.ones(3))
    loss.weight = m.tensor([0.5, 1.5, 1.])
    loss.reduction = "none"
    value = loss(x, y)
    value.sum().backward()
    huber = m.nn.functional.huber_loss(x, y, weight=x.detach(), delta=0.2)
    gaussian = m.nn.functional.gaussian_nll_loss(x, y, 0.5, full=True)
    return value, x.grad, y.grad, loss.state_dict()["weight"], huber, gaussian


def test_changed_settings():
    import torch2rust
    from opinfo import check_values
    check_values(changed_settings(torch), changed_settings(torch2rust))


def test_nll2d_subclass():
    import torch2rust
    for m in (torch, torch2rust):
        with pytest.warns(FutureWarning, match="NLLLoss2d"):
            loss = m.nn.NLLLoss2d()
        assert isinstance(loss, m.nn.NLLLoss)


@pytest.mark.parametrize("name,opts", [
    ("MultiMarginLoss", dict(p=3)),
    ("TripletMarginLoss", dict(margin=0.)),
    ("TripletMarginWithDistanceLoss", dict(margin=-0.5)),
])
def test_constructor_errors(name, opts):
    import torch2rust
    for m in (torch, torch2rust):
        with pytest.raises(ValueError):
            getattr(m.nn, name)(**opts)


def bce_tangent(m):
    fw = m.autograd.forward_ad
    with fw.dual_level():
        x = fw.make_dual(m.tensor([0.25, 0.8]), m.tensor([0.5, -0.25]))
        y = fw.make_dual(m.tensor([1., 0.]), m.tensor([0.1, 0.5]))
        result = fw.unpack_dual(m.nn.functional.binary_cross_entropy(x, y, reduction="none"))
        return result.primal, result.tangent


def test_bce_tangent():
    import torch2rust
    from opinfo import check_values
    check_values(bce_tangent(torch), bce_tangent(torch2rust))


def invalid_inputs(m, case):
    f = m.nn.functional
    x = m.ones(2, 3)
    if case == "bce_shape":
        return f.binary_cross_entropy(x, m.ones(2))
    if case == "bce_dtype":
        return f.binary_cross_entropy(x, x.double())
    if case == "weight":
        return f.huber_loss(x, x, weight=m.ones(3))
    if case == "variance":
        return f.gaussian_nll_loss(x, x, m.ones(3))
    if case == "cosine":
        return f.cosine_similarity(x, x, eps=-0.5)
    if case == "rank":
        return f.margin_ranking_loss(x, x, m.ones(2))
    if case == "integer":
        return f.kl_div(x, x.long(), reduction="sum")
    return f.multilabel_margin_loss(x, m.tensor([[0, 1, -1], [3, -1, -1]]))


@pytest.mark.parametrize("case", ["bce_shape", "bce_dtype", "weight", "variance", "cosine", "rank", "integer", "label"])
def test_invalid_inputs(case):
    import torch2rust
    with pytest.raises((ValueError, RuntimeError)) as expected:
        invalid_inputs(torch, case)
    with pytest.raises(type(expected.value)):
        invalid_inputs(torch2rust, case)


def half_target_gradient(m, loss):
    from suites.aten_ops import pattern

    def half(values):
        return m.tensor(values, dtype=m.float16).reshape(2, 3).requires_grad_()

    if loss == "kl_div":
        x = half(pattern(6, torch.float16).tolist())
        y = half([0.1, 0.7, 0.2, 0.3, 0.15, 0.55])
        output = m.kl_div(x, y, 0)
    else:
        x = half([0.15, 0.35, 0.82, 0.57, 0.87, 0.11])
        y = half([0.21, 0.86, 0.37, 0.47, 0.37, 0.75])
        output = m._C._nn.binary_cross_entropy(x, y, None, 0)
    output.backward(m.tensor(pattern(6, torch.float16, 19).tolist(), dtype=m.float16).reshape(2, 3))
    return y.grad


@pytest.mark.parametrize("loss", ["kl_div", "binary_cross_entropy"])
def test_half_target_gradient_rounding(loss):
    import torch2rust
    # KL contributions accumulate in a different order in the Linux and Mac
    # wheels. Compare on this host, including the cancellation-sensitive entry.
    expected = half_target_gradient(torch, loss)
    actual = half_target_gradient(torch2rust, loss)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=torch.float16), expected, rtol=0, atol=0)
