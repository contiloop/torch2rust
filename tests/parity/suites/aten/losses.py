# SPDX-License-Identifier: BSD-3-Clause
from suites.aten_ops import T, V, call


def composites():
    x = T([2, 3], "float64")
    y = V([[0.1, 0.7, 0.2], [0.3, 0.15, 0.55]], "float64")
    labels = V([[1., -1., 1.], [-1., 1., -1.]], "float64")
    yield call("cosine_similarity", "cpu", x1=x, x2=y, dim=-1, eps=1e-8)
    for reduction in (0, 1, 2):
        opts = dict(reduction=reduction)
        yield call("kl_div", "cpu", self=x, target=y, log_target=reduction == 2, **opts)
        yield call("hinge_embedding_loss", "cpu", self=x, target=labels, margin=0.4, **opts)
        yield call("cosine_embedding_loss", "cpu", input1=x, input2=y, target=V([1, -1]), margin=0.1, **opts)
        yield call("margin_ranking_loss", "cpu", input1=x, input2=y, target=labels, margin=0.25, **opts)
        yield call("triplet_margin_loss", "cpu", anchor=x, positive=y, negative=labels,
                   margin=1., p=2., eps=1e-6, swap=True, **opts)
        yield call("poisson_nll_loss", "cpu", input=x, target=y, log_input=True, full=True, eps=1e-8, **opts)


def point_losses():
    x = V([[0.15, 0.35, 0.82], [0.57, 0.87, 0.11]], "float64")
    y = V([[0.21, 0.86, 0.37], [0.47, 0.37, 0.75]], "float64")
    for reduction in (0, 1, 2):
        for op, extra in [
            ("binary_cross_entropy", dict(weight=None)),
            ("smooth_l1_loss", dict(beta=0.38)),
            ("huber_loss", dict(delta=0.43)),
            ("soft_margin_loss", {}),
        ]:
            kw = dict(self=x, target=y, reduction=reduction, **extra)
            yield call(op, "cpu", **kw)
            grad = T([] if reduction else [2, 3], "float64")
            yield call(op + "_backward", "cpu", grad_output=grad, **kw)


def margins():
    # Only shape-correct gradients here. Malformed buffers are tested in Rust.
    x = V([[0.2, 0.7, -0.4], [1.3, -0.1, 0.2]], "float64")
    multi = V([[0, -1, 2], [1, 1, -1]])
    mask = V([[1, 0, 0], [0, 1, 0]], "float64")
    for reduction in (0, 1, 2):
        g = V([0.75, -0.5] if not reduction else 0.75, "float64")
        for power in (1, 2):
            args = dict(self=x, target=V([0, 1]), p=power, margin=0.6, weight=None, reduction=reduction)
            yield call("multi_margin_loss", "cpu", **args)
            yield call("multi_margin_loss_backward", "cpu", grad_output=g, **args)
        args = dict(self=x, target=multi, reduction=reduction)
        yield call("multilabel_margin_loss", "cpu", **args)
        yield call("multilabel_margin_loss_forward", "cpu", **args)
        yield call("multilabel_margin_loss_backward", "cpu", grad_output=g, is_target=mask, **args)
