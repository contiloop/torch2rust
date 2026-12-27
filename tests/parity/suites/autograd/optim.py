# SPDX-License-Identifier: BSD-3-Clause

from suites.aten.optim import foreach_ops
from suites.aten_ops import V, call


def foreach_gradients():
    overloads = {
        "div.List", "norm.Scalar", "pow.List", "pow.ScalarAndTensor", "pow.ScalarList",
        "minimum.Scalar", "minimum.ScalarList", "maximum.Scalar", "maximum.ScalarList",
    }
    for case in foreach_ops():
        if case["op"].removeprefix("_foreach_") in overloads:
            yield case
    # PyTorch keeps reduced dimensions in the tangent of a vector norm.
    # Scalar inputs also exercise a successful forward derivative.
    yield call("_foreach_norm.Scalar", self=[V(-2, "float64"), V(3, "float64")])
