# SPDX-License-Identifier: BSD-3-Clause
"""Calls with larger tensors than those of ``aten_ops``, for the kernels of a GPU.

A kernel for a GPU divides its work among groups of threads, and has other ways for long and short
lines, for neighbouring and scattered elements, and for matrices that its blocks fit or do not. The
sizes here lie on both sides of these limits. See ``gpu_aten_ops`` for what counts as right.
"""

import itertools
import random

from suites import aten_ops, gpu_aten_ops
from suites.aten_ops import V, call, dtype, strides_of

R = random.Random(12)

SIZES = [1, 31, 32, 33, 1023, 1024, 1025, 4097, 33_000]
LAYOUTS = ["contiguous", "transposed", "stepped"]


def T(size, dtype="float32", layout="contiguous"):
    """A tensor whose elements repeat after 1025 places."""
    size = list(size)
    stride, offset = strides_of(size), 0
    if layout == "transposed" and len(size) > 1:
        inner = strides_of(size[:-2] + [size[-1], size[-2]])
        stride = inner[:-2] + [inner[-1], inner[-2]]
    elif layout == "stepped":
        inner = strides_of(size[:-1] + [2 * size[-1] + 1])
        stride, offset = inner[:-1] + [2], 1
    return {"size": size, "stride": stride, "offset": offset, "dtype": dtype, "period": 1025}


def indices(size, below, unique=False):
    count = 1
    for length in size:
        count *= length
    values = R.sample(range(below), count) if unique else [R.randrange(below) for _ in range(count)]
    return V(values) | {"size": list(size), "stride": strides_of(size)}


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
    for length, layout in itertools.product([1, 10, 31, 32, 100, 256, 257, 5000], LAYOUTS):
        for name in ["softmax.int", "log_softmax.int"]:
            yield call(name, self=T([9, length], layout=layout), dim=1)
            yield call(name, self=T([length, 9], layout=layout), dim=0)
        a, b = T([9, length], layout=layout), T([9, length])
        for name in ["_softmax_backward_data", "_log_softmax_backward_data"]:
            yield call(name, grad_output=a, output=b, dim=1, input_dtype=dtype("float32"))
    yield call("softmax.int", self=T([3000, 10]), dim=1)
    yield call("softmax.int", self=T([4, 60, 50]), dim=1)


def losses():
    shapes = [[1, 3], [64, 10], [1025, 7], [3, 5, 40, 50]]
    shapes = list(itertools.product(shapes, LAYOUTS)) + [([33_000, 3], LAYOUTS[0]), ([2, 3, 130, 130], LAYOUTS[0])]
    for (size, layout), reduction in itertools.product(shapes, [0, 1, 2]):
        rows = size[:1] + size[2:]
        target = indices(rows, size[1])
        name = "nll_loss_forward" if len(size) == 2 else "nll_loss2d_forward"
        for weight in [None, T([size[1]]) | {"offset": 40}]:
            x = T(size, layout=layout)
            arguments = {"self": x, "target": target, "weight": weight, "reduction": reduction, "ignore_index": 1}
            yield call(name, **arguments)
            grad = T(rows) if reduction == 0 else V(2.0, "float32")
            total = V(1.5, "float32")
            backward = name.replace("forward", "backward")
            yield call(backward, grad_output=grad, **arguments, total_weight=total)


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
    yield call("arange", "meta", end=70_000, dtype=dtype("int64"), device={"device": "mps"})
    yield call("linspace", "meta", start=-1.5, end=7, steps=3000, device={"device": "mps"})


# Images, channels in and out, groups, kernel, image and the other settings. Blocks have 8 positions and 8
# channels, and tiles up to 4x4 blocks. PyTorch computes batches from 16 images on in a less exact way.
CONVOLUTIONS = [
    (1, 1, 1, 1, (3, 3), (5, 5), {}),
    (3, 1, 32, 1, (3, 3), (28, 28), {}),
    (3, 32, 64, 1, (3, 3), (26, 26), {}),
    (2, 8, 8, 1, (3, 3), (10, 10), {}),
    (2, 8, 8, 1, (3, 3), (9, 9), {}),
    (2, 9, 17, 1, (3, 3), (14, 19), {"padding": 1}),
    (2, 7, 33, 1, (1, 1), (11, 17), {}),
    (2, 40, 24, 1, (1, 1), (16, 16), {}),
    (2, 16, 40, 1, (1, 1), (15, 15), {"stride": 2}),
    (2, 16, 20, 1, (3, 3), (21, 33), {"stride": 2, "padding": 1}),
    (1, 24, 16, 1, (3, 5), (20, 40), {"padding": (2, 4), "dilation": 2}),
    (2, 3, 24, 1, (7, 7), (40, 41), {"stride": 2, "padding": 3}),
    (2, 12, 10, 1, (4, 5), (17, 40), {"stride": (3, 1), "padding": (1, 2), "dilation": (1, 3)}),
    (2, 32, 48, 2, (3, 3), (15, 14), {"padding": 1}),
    (2, 6, 12, 2, (3, 3), (15, 14), {"padding": 1}),
    (3, 24, 24, 24, (3, 3), (14, 15), {"padding": 1}),
    # Images times channels are more than the groups that CUDA starts in one direction.
    (22_000, 3, 3, 1, (1, 1), (1, 2), {}),
    (2, 7, 14, 7, (5, 3), (20, 33), {"stride": 2, "padding": (2, 1)}),
    (2, 20, 20, 1, (1, 9), (1, 600), {"padding": (0, 4)}),
    (1, 16, 8, 1, (1, 5), (1, 700), {"stride": (1, 5)}),
    # Kernels of 3x3 have a way of their own from 8 tiles of 4x4 positions on, with more than 8 channels after
    # the convolution. Their gradients need 4 channels on both sides. Tiles can end outside the image.
    (1, 16, 16, 1, (3, 3), (30, 6), {}),
    (1, 16, 16, 1, (3, 3), (31, 6), {}),
    (2, 12, 8, 1, (3, 3), (15, 21), {}),
    (2, 12, 9, 1, (3, 3), (15, 21), {}),
    (2, 3, 40, 1, (3, 3), (16, 13), {"padding": 1}),
    (2, 4, 40, 1, (3, 3), (16, 13), {"padding": 1}),
    (2, 40, 3, 1, (3, 3), (16, 13), {"padding": 1}),
    (2, 40, 4, 1, (3, 3), (16, 13), {"padding": 1}),
    (3, 33, 35, 1, (3, 3), (18, 11), {"padding": (0, 2)}),
    (3, 16, 24, 1, (3, 3), (9, 10), {"padding": (3, 4)}),
    (3, 16, 24, 1, (3, 3), (17, 18), {"padding": 1, "dilation": (1, 2)}),
    (3, 16, 24, 1, (3, 3), (17, 18), {"padding": 1, "stride": (1, 2)}),
    (3, 70, 72, 1, (3, 3), (18, 19), {"padding": 1}),
    # So have kernels with up to 25 elements and one channel before the convolution, or up to 96 pairs of
    # channels for the gradient of the weight. A thread computes 4 neighbours in a row.
    (2, 1, 6, 1, (5, 5), (14, 13), {}),
    (2, 1, 6, 1, (3, 9), (14, 13), {}),
    (2, 1, 9, 1, (2, 3), (9, 5), {"padding": (1, 2)}),
    (2, 5, 10, 5, (4, 3), (13, 6), {"padding": (4, 0)}),
    (2, 5, 5, 5, (3, 3), (40, 3), {}),
    (2, 6, 6, 6, (3, 3), (12, 11), {"padding": 2, "dilation": 2}),
    (2, 8, 12, 1, (3, 3), (12, 11), {"padding": 1, "stride": 2}),
    (2, 8, 13, 1, (3, 3), (12, 11), {"padding": 1, "stride": 2}),
    (2, 30, 6, 1, (5, 4), (12, 11), {"padding": 1, "stride": 2}),
]  # fmt: skip


def convolutions():
    for n, c, o, groups, kernel, image, more in CONVOLUTIONS:
        settings = {"stride": 1, "padding": 0, "dilation": 1} | more
        options = {name: [value, value] if isinstance(value, int) else list(value) for name, value in settings.items()}
        x, weight = T([n, c, *image]), T([o, c // groups, *kernel])
        yield call("conv2d", input=x, weight=weight, bias=T([o]), groups=groups, **options)
        yield call("conv2d", input=x, weight=weight, groups=groups, **options)
        size = [
            (image[d] + 2 * options["padding"][d] - options["dilation"][d] * (kernel[d] - 1) - 1) // options["stride"][d] + 1
            for d in range(2)
        ]
        options |= {"transposed": False, "output_padding": [0, 0], "groups": groups, "bias_sizes": [o]}
        backward = call("convolution_backward", grad_output=T([n, o, *size]), input=x, weight=weight, output_mask=[True] * 3, **options)
        if (n, c, o) == (3, 70, 72):
            # PyTorch's gradient of this weight in `float32` is 7.2e-4 away from the exact one on the CPU, but
            # exact on `mps`. As they differ by more than the tolerance, the record would have that of the CPU.
            backward["in_float64"] = True
        yield backward


def poolings():
    for size in [(1, 1, 5, 5), (3, 40, 24, 24), (2, 17, 31, 9), (5, 64, 65)]:
        x = T(size)
        for kernel, stride, padding, ceil in [(2, 2, 0, False), (3, 2, 1, True), (3, 1, 1, False), ((5, 2), (1, 3), (2, 1), True)]:
            pair = lambda value: [value, value] if isinstance(value, int) else list(value)
            options = {"kernel_size": pair(kernel), "stride": pair(stride), "padding": pair(padding), "ceil_mode": ceil}
            for dilation in [1, 2] if min(size[-2:]) > 8 else [1]:
                yield call("max_pool2d", self=x, dilation=[dilation, dilation], **options)
            for include in [True, False]:
                yield call("avg_pool2d", self=x, count_include_pad=include, **options)
        yield call("avg_pool2d", self=x, kernel_size=[3, 3], divisor_override=5)
        for target in [(1, 1), (3, 4), (7, 7), (30, 11)]:
            yield call("_adaptive_avg_pool2d", self=x, output_size=list(target))
    # The gradient has one kernel for windows up to twice as long as the stride, which is at most 4, and
    # another one for all others.
    for kernel, stride, padding, ceil in [
        (2, 2, 0, False), (3, 2, 1, False), (3, 2, 0, True), (2, 3, 1, True), ((4, 5), (4, 3), 2, False),
        ((1, 8), (1, 4), (0, 3), False), (3, 1, 1, False), (5, 5, 0, True), ((2, 4), 2, (0, 2), True),
    ]:  # fmt: skip
        pair = lambda value: [value, value] if isinstance(value, int) else list(value)
        options = {"kernel_size": pair(kernel), "stride": pair(stride), "padding": pair(padding), "ceil_mode": ceil}
        for dilation in [1, 2] if kernel == 3 else [1]:
            options["dilation"] = [dilation, dilation]
            x = T((3, 5, 24, 25))
            values, places = aten_ops.run_call(call("max_pool2d_with_indices", "cpu", self=x, **options))["results"]
            given = V(places["values"]) | {"size": places["size"], "stride": places["stride"]}
            yield call("max_pool2d_with_indices_backward", grad_output=T(values["size"]), self=x, indices=given, **options)


def batch_norms():
    # The parts of a channel have 8192 elements.
    for size in [(2, 3), (64, 100), (7, 3, 5), (5, 33, 9, 11), (4, 5, 64, 65), (3, 2, 100, 90)]:
        x, one = T(size), T([size[1]])
        # The variance is a shifted part of the numbers, all of which are positive there.
        running = {"running_mean": one, "running_var": T([size[1]]) | {"offset": 600}}
        for training, affine in itertools.product([True, False], [True, False]):
            some = {"weight": one, "bias": one} if affine else {"weight": None, "bias": None}
            yield call("native_batch_norm", input=x, **running, **some, training=training, momentum=0.1, eps=1e-5)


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


def normalizations():
    # Up to 511 elements, a plane has a row, and 8 planes from then on. Up to 256 elements, a group has 32 rows.
    sizes = [(3, 1), (7, 31), (90, 128), (5, 511), (4, 512), (2, 5000), (3000, 10), (31, 33), (32, 65), (33, 256), (33, 257)]
    for (rows, length), layout in itertools.product(sizes, LAYOUTS):
        x, weight, bias = T([rows, length], layout=layout), T([length]) | {"offset": 5}, T([length]) | {"offset": 9}
        for w, b in [(None, None), (weight, bias), (weight, None), (None, bias)]:
            options = {"normalized_shape": [length], "weight": w, "bias": b}
            yield call("native_layer_norm", input=x, **options, eps=1e-5)
            grads = {"grad_out": T([rows, length], layout=layout) | {"offset": 3}, "input": T([rows, length])}
            statistics = {"mean": T([rows, 1]), "rstd": T([rows, 1])}
            wanted = [True, w is not None, b is not None]
            yield call("native_layer_norm_backward", **grads, **options, **statistics, output_mask=wanted)
    for n, c, h, w in [(2, 8, 5, 7), (3, 6, 33, 10), (1, 2, 90, 111), (64, 12, 1, 1), (2, 70, 1, 3)]:
        for groups, mask in itertools.product([1, 2, c], [[True, True, True], [True, True, False], [False, False, True]]):
            x, weight, bias = T([n, c, h, w]), T([c]) | {"offset": 5}, T([c]) | {"offset": 9}
            sizes = {"N": n, "C": c, "HxW": h * w, "group": groups}
            arguments = {"input": x, "weight": weight if mask[1] else None, "bias": bias if mask[2] else None}
            yield call("native_group_norm", **arguments, **sizes, eps=1e-5) | {"in_float64": True}
            grads = {"grad_out": T([n, c, h, w]) | {"offset": 3}, "input": x, "weight": weight}
            statistics = {"mean": T([n, groups]), "rstd": T([n, groups])}
            yield call("native_group_norm_backward", **grads, **statistics, **sizes, output_mask=mask) | {"in_float64": True}


def embeddings():
    for (rows, width), size in itertools.product([(7, 3), (65, 128), (3000, 5)], [[5], [32, 64], [3, 1000]]):
        index = indices(size, rows)
        yield call("embedding", weight=T([rows, width]), indices=index)
        for padding, by_frequency in [(-1, False), (3, False), (-1, True), (3, True)]:
            options = {"num_weights": rows, "padding_idx": padding, "scale_grad_by_freq": by_frequency}
            yield call("embedding_dense_backward", grad_output=T([*size, width]), indices=index, **options)


def attentions():
    # Tiles have 32 places. The sizes are on both sides of that, and of the widths that have other kernels.
    shapes = [(2, 3, 33, 40, 8), (2, 4, 64, 64, 32), (1, 2, 65, 63, 5), (1, 1, 130, 300, 64), (1, 2, 1, 100, 96), (2, 1, 31, 32, 128),
              (1, 2, 70, 90, 128), (1, 1, 40, 50, 168), (1, 1, 40, 50, 200), (1, 1, 35, 33, 169)]  # fmt: skip
    # Narrow tiles have 8 places, and those of a key with at least 256 places have 64.
    shapes += [(1, 2, 7, 40, 16), (1, 2, 8, 40, 16), (1, 2, 9, 31, 16), (1, 1, 12, 255, 8), (1, 1, 12, 256, 8), (1, 1, 9, 257, 12)]
    for batch, heads, length, places, width in shapes:
        folded = lambda n: T([batch, heads, n, width]) | {"stride": [heads * n * width, width, heads * width, 1]}
        q, k = T([batch, heads, length, width]), T([batch, heads, places, width])
        added = T([batch, 1, length, places])
        for query, key in [(q, k), (folded(length), folded(places))]:
            value = dict(key, offset=7)
            for options in [{}, {"is_causal": True}, {"attn_mask": T([length, places], "bool")}, {"attn_mask": added, "scale": 0.3}, {"attn_mask": T([length, 1], "bool")}]:
                yield call("scaled_dot_product_attention", query=query, key=key, value=value, **options)


def cases():
    makers = [elementwise, reductions, softmaxes, losses, products, indexing, shapes, copies]
    makers += [normalizations, embeddings, attentions, convolutions, poolings, batch_norms]
    for make in makers:
        calls = list(make())
        for item in calls:
            item.pop("device")
        yield gpu_aten_ops.family(make.__name__, calls)


__all__ = ["aten_ops", "cases"]
