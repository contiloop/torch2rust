# SPDX-License-Identifier: BSD-3-Clause

import itertools
from suites import gpu_cuda
from suites.gpu_ops import LAYOUTS, T, V, call, dtype, indices


def indexing():
    for size, dim in [([5000], 0), ([300, 40], 0), ([300, 40], 1), ([12, 70, 30], 1)]:
        length = size[dim]
        for layout in LAYOUTS:
            for name in ["float32", "int64", "bool"]:
                x = T(size, name, layout)
                yield call("index_select", self=x, dim=dim, index=indices([90], length))
                yield call("gather", self=x, dim=dim, index=indices(size, length))
            more = [90 if d == dim else s for d, s in enumerate(size)]
            for name in ["float32", "int64", "int32", "uint8", "bool"]:
                source = T(more, name, layout)
                yield call("index_add", self=T(size, name), dim=dim, index=indices([90], length), source=source)
                index = indices(size, length)
                yield call("scatter_add", self=T(size, name), dim=dim, index=index, src=T(size, name, layout))
            index = indices([30], length, unique=True)
            one = [None] * dim + [index]
            yield call("index.Tensor", self=T(size, layout=layout), indices=one)
            yield call("index_put_", self=T(size, layout=layout), indices=one, values=T([1]))
            more = [length] + size[:dim] + size[dim + 1 :]
            yield call("index_put_", self=T(size, "int64"), indices=[None] * dim + [indices([2000], length)], values=V(3), accumulate=True)
    for size, layout in itertools.product([[1023], [1025], [50_000], [70, 80], [9, 40, 50]], LAYOUTS):
        for name in ["bool", "float32", "int64"]:
            yield call("nonzero", self=T(size, name, layout))
        yield call("index.Tensor", self=T(size, layout=layout), indices=[T(size, "bool")])


def shapes():
    parts = [T([n, 30], layout=layout) for n, layout in zip([1, 50, 7, 1100], [*LAYOUTS, "contiguous"])]
    yield call("cat", tensors=parts, dim=0)
    yield call("cat", tensors=[T([30, 40], "int64"), T([30, 9]), T([30, 1], "bool")], dim=1)
    for size, layout in itertools.product([[70, 90], [3, 41, 33]], LAYOUTS):
        for k in [-20, 0, 5]:
            yield call("tril", self=T(size, layout=layout), diagonal=k)
            yield call("triu", self=T(size, layout=layout), diagonal=k)
        yield call("flip", self=T(size, layout=layout), dims=[0, -1])
        yield call("roll", self=T(size, layout=layout), shifts=[3, -7], dims=[0, 1])
    yield call("arange", "meta", end=70_000, dtype=dtype("int64"), device={"device": gpu_cuda.DEVICE})
    yield call("linspace", "meta", start=-1.5, end=7, steps=3000, device={"device": gpu_cuda.DEVICE})


# Images, channels in and out, groups, kernel, image and the other settings. Blocks have 8 positions and 8
# channels, and tiles up to 4x4 blocks. PyTorch computes batches from 16 images on in a less exact way.
STORED = ["float32", "float16", "bfloat16", "int64", "int32", "uint8", "bool"]


def copies():
    for a, b in itertools.product(STORED, STORED):
        # Negative numbers become `uint8` in ways that C++ leaves open.
        for layout in LAYOUTS:
            yield call("copy_", self=T([60, 70], a, layout), src=T([60, 70], b))
            yield call("to.dtype", self=T([60, 70], b, layout), dtype=dtype(a))
    for layout in LAYOUTS:
        yield call("copy_", self=T([60, 70], layout=layout), src=T([70]))
        yield call("clone", self=T([33_000], layout=layout))
