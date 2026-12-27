# SPDX-License-Identifier: BSD-3-Clause

import itertools
from suites.gpu_ops import LAYOUTS, SIZES, T, call, dtype


def reductions():
    lines = [*itertools.product([*SIZES, 100_003], LAYOUTS), (1_100_000, LAYOUTS[0])]
    for n, layout in lines:
        x = T([n], layout=layout)
        yield call("sum", self=x)
        yield call("amax", self=x, dim=[0])
        yield call("argmax", self=x, dim=0)
        yield call("min.dim", self=x, dim=0)
        yield call("std.correction", self=x, dim=[0], correction=1)
        yield call("linalg_vector_norm", self=x, ord=2)
        yield call("sum", self=T([n], "int64", layout))
        yield call("any", self=T([n], "bool", layout))
        yield call("max", self=T([n], "int32", layout))
        yield call("dot", self=x, tensor=T([n]))
        yield call("equal", self=x, other=T([n], layout=layout))
    shape = [64, 130, 70]
    all_dims = [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]]
    for dims, layout in itertools.product(all_dims, LAYOUTS):
        x = T(shape, layout=layout)
        yield call("sum.dim_IntList", self=x, dim=dims)
        yield call("mean.dim", self=x, dim=dims, keepdim=True)
        yield call("amin", self=x, dim=dims)
        yield call("var.correction", self=x, dim=dims, correction=0)
        yield call("linalg_vector_norm", self=x, ord=3, dim=dims)
    for size, dim in itertools.product([[3, 600, 5], [5000, 6], [2, 40_000]], [0, 1, -1]):
        for layout in LAYOUTS:
            yield call("max.dim", self=T(size, layout=layout), dim=dim)
            yield call("argmin", self=T(size, "int64", layout), dim=dim)
            yield call("sum.dim_IntList", self=T(size, layout=layout), dim=[dim])
    # A plane works on a row, or a thread of it on a column. This lies on both sides of the limits for that: the
    # length and the number of the rows, the same for columns, and how much a group combines for each.
    rows = [(64, 63), (64, 64), (63, 64), (4096, 64), (4097, 127), (4097, 128), (64, 4097), (64, 16_384), (64, 16_385)]
    columns = [(511, 32), (512, 32), (512, 31), (4096, 33), (4097, 33), (513, 4096), (513, 4097)]
    for size, dim in [(size, 1) for size in rows] + [(size, 0) for size in columns]:
        x = T(size)
        yield call("sum.dim_IntList", self=x, dim=[dim])
        yield call("amax", self=x, dim=[dim])
        yield call("var.correction", self=x, dim=[dim], correction=1)
        yield call("sum.dim_IntList", self=T(size, "int64"), dim=[dim])
        yield call("sum.dim_IntList", self=T(size, layout="stepped"), dim=[dim])


def softmaxes():
    for storage in ("float16", "bfloat16"):
        for length in (7, 100, 513):
            x = T([3, length], storage)
            yield call("softmax.int", self=x, dim=1)
            yield call("_softmax_backward_data", grad_output=x, output=x, dim=1, input_dtype=dtype(storage))
    for length, layout in itertools.product([1, 10, 31, 32, 100, 256, 257, 5000], LAYOUTS):
        for name in ["softmax.int", "log_softmax.int"]:
            yield call(name, self=T([9, length], layout=layout), dim=1)
            yield call(name, self=T([length, 9], layout=layout), dim=0)
        a, b = T([9, length], layout=layout), T([9, length])
        for name in ["_softmax_backward_data", "_log_softmax_backward_data"]:
            yield call(name, grad_output=a, output=b, dim=1, input_dtype=dtype("float32"))
    yield call("softmax.int", self=T([3000, 10]), dim=1)
    yield call("softmax.int", self=T([4, 60, 50]), dim=1)


def windows():
    for size, step in [(0, 2), (2, 3), (3, 3), (5, 2)]:
        x = T([2, 11, 3], layout="stepped")
        yield call("unfold", self=x, dimension=-2, size=size, step=step)
        grad = T([2, (11 - size) // step + 1, 3, size], layout="stepped")
        yield call("unfold_backward", grad_in=grad, input_sizes=[2, 11, 3], dim=-2, size=size, step=step)


def prefix_scans():
    for length in (1, 2, 3, 32, 513):
        for layout in LAYOUTS:
            x = T([length, 3], layout=layout)
            yield call("cumsum", self=x, dim=0)
            yield call("cumprod", self=x, dim=-1)
    for storage in ("int32", "int64", "float16", "bfloat16"):
        yield call("cumsum", self=T([1_000_000], storage), dim=0)


def merge_sort():
    from suites import gpu_cuda
    from suites.aten_ops import V

    # NVIDIA's unstable sort uses a padded 32-key network. Compare the
    # permutation as well as the sorted values on either side of the cutoff.
    if gpu_cuda.HAS_DOUBLE:
        for length in (2, 3, 4, 7, 16, 31, 32, 33):
            for kind in ("bool", "bfloat16", "float32"):
                x = V([i % 3 == 0 for i in range(length)], kind)
                for descending in (False, True):
                    yield call("sort", self=x, dim=-1, descending=descending)
                    yield call("sort.stable", self=x, dim=-1, stable=True, descending=descending)
    for length in (1, 2, 3, 33, 1025):
        for layout in LAYOUTS:
            x = T([3, length], "float32", layout)
            yield call("sort.stable", self=x, dim=1, stable=True, descending=True)
            yield call("sort.stable", self=x, dim=0, stable=True)
    yield call("sort.stable", self=T([1_000_000]), dim=0, stable=True)


def largest_elements():
    # Which of several equal elements is chosen is open, so none of these tensors has equal elements in a line.
    for largest in (True, False):
        for k in (1, 10, 64, 65, 1024):
            yield call("topk", self=T([1024]), k=k, dim=0, largest=largest, sorted=True)
        for layout in LAYOUTS:
            yield call("topk", self=T([3, 300], layout=layout), k=5, dim=1, largest=largest, sorted=True)
            yield call("topk", self=T([257, 3], layout=layout), k=2, dim=0, largest=largest, sorted=True)
        for storage in ("bool", "uint8", "int8", "int16", "int32", "int64", "float16", "float64"):
            for k in (2, 100):
                x = T([300], storage) if storage not in ("uint8", "int8") else T([1, 120], storage) | {"period": 127}
                yield call("topk", self=x, k=k, dim=-1, largest=largest, sorted=True)


def tree_products():
    for storage in ("float32", "float16", "bfloat16", "int64"):
        yield call("prod", self=T([1_000_000], storage))
        yield call("prod.dim_int", self=T([65, 513], storage, "stepped"), dim=1)
