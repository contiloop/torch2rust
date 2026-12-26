# SPDX-License-Identifier: BSD-3-Clause

import itertools
from suites.gpu_ops import LAYOUTS, SIZES, T, call


def elementwise():
    for dtype in ("uint8", "int8", "int16", "int32", "int64"):
        x = T([3, 33], dtype, "stepped")
        for op in ("fmod.Tensor", "remainder.Tensor"):
            yield call(op, self=x, other=T([3, 1], dtype) | {"value": [2, 3, 7]})
    for dtype in ("float16", "bfloat16"):
        a = T([4], dtype) | {"value": [1.5, -2.0, 2.0, -0.5]}
        b = T([4], dtype) | {"value": [1.0, 1.0, -2.0, -0.25]}
        yield call("nextafter", self=a, other=b) | {"device_reference": True}
    for dtype in ("float16", "bfloat16", "int8", "int16"):
        x = T([3, 33], dtype, "stepped")
        yield call("add.Tensor", self=x, other=T([33], dtype))
        yield call("mul.Tensor", self=x, other=T([33], dtype))
        yield call("abs", self=x)
        if "float" in dtype:
            yield call("exp", self=x)
            yield call("sigmoid", self=x)
            yield call("sum", self=x)
            for n in (3, 17):
                yield call("mm", self=T([17, 33], dtype), mat2=T([33, n], dtype))
    for dtype in ("uint16", "uint32", "uint64"):
        yield call("clone", self=T([3, 33], dtype, "stepped"))
        x = T([2, 2], dtype) | {"value": [1, 2, 4, 3]}
        y = T([2, 2], dtype) | {"value": [2, 1, 4, 3]}
        for op in ("eq.Tensor", "ne.Tensor", "lt.Tensor", "ge.Tensor", "equal"):
            yield call(op, self=x, other=y) | {"device_reference": True}
        for op in ("max", "min", "sum"):
            yield call(op, self=x) | {"device_reference": True}
        for op in ("argmin", "argmax", "min.dim", "max.dim"):
            yield call(op, self=x, dim=1) | {"device_reference": True}
        pair = T([2], dtype) | {"value": [2, 3]}
        yield call("dot", self=pair, tensor=pair) | {"device_reference": True}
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


def complex_device():
    from suites import gpu_cuda
    types = ["complex32", "complex64"]
    if gpu_cuda.HAS_DOUBLE:
        types.append("complex128")
    for dtype in types:
        x = T([2, 2], dtype) | {"value": [[1, 2], [3, -4], [2, -1], [-1, 1]]}
        y = T([2, 2], dtype) | {"value": [[2, -1], [1, 3], [0, 1], [2, 1]]}
        for op in ("abs", "angle", "neg", "sgn", "exp", "log", "log1p", "sqrt", "rsqrt",
                   "reciprocal", "sin", "cos", "tanh", "sigmoid", "square", "sum", "mean",
                   "prod", "conj_physical"):
            yield call(op, self=x) | {"device_reference": True}
        for op in ("add.Tensor", "sub.Tensor", "mul.Tensor", "div.Tensor", "eq.Tensor", "ne.Tensor"):
            yield call(op, self=x, other=y) | {"device_reference": True}
        yield call("mm", self=x, mat2=y) | {"device_reference": True}
        yield call("where.self", condition=T([2], "bool"), self=x, other=y) | {"device_reference": True}
