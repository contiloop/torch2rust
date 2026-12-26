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
