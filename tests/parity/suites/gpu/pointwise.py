# SPDX-License-Identifier: BSD-3-Clause

import itertools
from suites.gpu_ops import LAYOUTS, SIZES, T, call


def elementwise():
    for n in SIZES:
        for layout in LAYOUTS:
            yield call("add.Tensor", self=T([n], layout=layout), other=T([n]), alpha=3)
        yield call("relu", self=T([n]))
        yield call("gelu", self=T([n]))
        yield call("add_.Tensor", self=T([n]), other=T([1]))
        yield call("mul.Tensor", self=T([n], "int64"), other=T([n], "int32"))
        yield call("lt.Tensor", self=T([n]), other=T([n], layout="stepped"))
    shapes = [([57, 1, 33], [15, 1]), ([40, 50], [50]), ([40, 50], [40, 1]), ([1], [3000]), ([7, 1, 9, 1], [5, 1, 11])]
    for (a, b), layout in itertools.product(shapes, LAYOUTS):
        yield call("mul.Tensor", self=T(a, layout=layout), other=T(b))
        yield call("sub.Tensor", self=T(b), other=T(a, layout=layout))
        yield call("where.self", condition=T(a, "bool", layout), self=T(b), other=T(a))
    for a, b in itertools.product(LAYOUTS, LAYOUTS):
        yield call("add_.Tensor", self=T([70, 90], layout=a), other=T([70, 90], layout=b))
