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
