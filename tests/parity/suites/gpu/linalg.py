# SPDX-License-Identifier: BSD-3-Clause

import itertools
from suites.gpu_ops import LAYOUTS, T, call


PRODUCTS = [
    (1, 1, 1), (7, 5, 9), (8, 8, 8), (9, 17, 8), (16, 16, 16), (31, 33, 32), (33, 31, 65), (40, 8, 10),
    (64, 784, 128), (64, 128, 10), (10, 64, 128), (784, 64, 128), (100, 1, 100), (129, 255, 77),
    (1, 300, 50), (50, 300, 1), (5, 300, 200), (200, 300, 5), (257, 64, 100), (1, 70_000, 1),
]  # fmt: skip


def products():
    for m, k, n in PRODUCTS:
        is_large = m * n > 20_000
        for a, b in zip(LAYOUTS, LAYOUTS) if is_large else itertools.product(LAYOUTS, LAYOUTS):
            yield call("mm", self=T([m, k], layout=a), mat2=T([k, n], layout=b))
        if is_large:
            continue
        inputs = {"mat1": T([m, k]), "mat2": T([k, n], layout="transposed")}
        yield call("addmm", self=T([m, n], layout="transposed"), **inputs, beta=0.5, alpha=-2)
        yield call("addmm", self=T([n]), **inputs)
        yield call("addmm", self=T([1, n], layout="stepped"), **inputs)
        yield call("addmm", self=T([m, 1]), **inputs)
        for layout in LAYOUTS:
            yield call("addmm_", self=T([m, n], layout=layout), **inputs, beta=2)
            yield call("mm.out", self=T([m, k]), mat2=T([k, n]), out=T([m, n], layout=layout))
        yield call("mv", self=T([m, k]), vec=T([k]))
        yield call("mv", self=T([m, k], layout="transposed"), vec=T([k], layout="stepped"))
    for m, k, n in [(3, 4, 5), (40, 50, 60), (33, 100, 35)]:
        for name in ["int64", "int32", "uint8"]:
            yield call("mm", self=T([m, k], name), mat2=T([k, n], name))
        for a, b in itertools.product(LAYOUTS, LAYOUTS):
            batch1, batch2 = T([5, m, k], layout=a), T([5, k, n], layout=b)
            yield call("bmm", self=batch1, mat2=batch2)
            yield call("baddbmm", self=T([m, n]), batch1=batch1, batch2=batch2, beta=3, alpha=0.5)
        one = T([m, k]) | {"size": [5, m, k], "stride": [0, k, 1]}
        yield call("bmm", self=one, mat2=T([5, k, n]))
    # CUDA starts 65,535 groups in one direction at most, so more matrices take several commands.
    many = 65_600
    batches = {"batch1": T([many, 2, 3]), "batch2": T([many, 3, 1])}
    yield call("baddbmm", self=T([many, 2, 1]), **batches, beta=0.5, alpha=2)
