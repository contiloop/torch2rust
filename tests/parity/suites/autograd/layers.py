# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import T, call


MORE_CALLS = {"scaled_dot_product_attention": 120}
# Arguments whose gradient is an error, with which most calls would only show that.
WITHOUT_FORMULA = {"native_layer_norm_backward": ["mean", "rstd"]}


def crashes(call, names):
    """The original ends the program in the backward pass of ``group_norm`` if the input has channels last and
    needs no gradient. ``group_norm_of_a_frozen_input`` in the tests has this case."""
    has_groups = call["op"] in ["group_norm", "native_group_norm"]
    return has_groups and len(call["args"]["input"]["size"]) == 4 and "input" not in names


def more():
    for reduction, weight in [(0, None), (1, None), (2, T([3], "float64")), (1, T([3], "float64"))]:
        target = T([2, 2, 3], "int64", value=[0, 1, 2, 1, 0, 2, 2, 0, 1, 1, 0, 2])
        grad = T([] if reduction else [2, 2, 3], "float64")
        options = dict(target=target, weight=weight, reduction=reduction, ignore_index=-100)
        image = T([2, 3, 2, 3], "float64")
        yield call("nll_loss2d_backward", grad_output=grad, self=image, total_weight=T([], "float64", value=[9.0]), **options)


def loss_partials():
    """Exercise each active input alone, including the cotangent of reduced losses."""
    from suites.aten_ops import V

    x = V([[0.125, 0.25, 0.75], [0.375, 0.625, 0.875]], "float32")
    y = V([[0.375, 0.25, 0.5], [0.875, 0.5, 0.25]], "float32")
    weights = V([[0.5, 1.25, 0.], [1., 0.75, 1.5]], "float32")
    signs = V([[1., -1., -1.], [-1., 1., 1.]], "float32")
    for reduction in (0, 1, 2):
        grad = V([[1., -0.5, 0.75], [0.25, 0., 1.5]] if reduction == 0 else 0.75, "float32")
        for op, target, params in [
            ("binary_cross_entropy", y, dict(weight=weights)),
            ("smooth_l1_loss", y, dict(beta=0.0)),
            ("smooth_l1_loss", y, dict(beta=0.25)),
            ("huber_loss", y, dict(delta=0.25)),
            ("soft_margin_loss", signs, {}),
        ]:
            # A difference exactly at the breakpoint has zero second derivative.
            inputs = ["self"] if op == "soft_margin_loss" else ["self", "target"]
            args = dict(self=x, target=target, reduction=reduction, **params)
            for name in inputs:
                yield dict(op=op, args=args, requires_grad=[name])
            backward = dict(args, grad_output=grad)
            for name in ["grad_output", *inputs]:
                yield dict(op=op + "_backward", args=backward, requires_grad=[name])
