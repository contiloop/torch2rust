# SPDX-License-Identifier: BSD-3-Clause

import torch
import itertools
import math
from suites.cpu_ops import FLOATS, INF, INTS, NAN, call, exact, real, rounding, ties, whole


CONVOLUTIONS = [
    (1, 1, 1, 1, (3, 3), (5, 5), {}),
    (2, 3, 5, 1, (3, 3), (8, 9), {"padding": 1}),
    (3, 16, 17, 1, (3, 2), (9, 23), {"stride": 2, "padding": (1, 0)}),
    (17, 1, 32, 1, (3, 3), (28, 28), {}),
    (18, 32, 33, 1, (3, 3), (12, 13), {}),
    (2, 65, 70, 1, (1, 1), (11, 17), {}),
    (2, 6, 40, 1, (1, 1), (9, 9), {"stride": 3, "padding": 0}),
    (1, 130, 20, 1, (3, 3), (10, 40), {"padding": 2, "dilation": 2}),
    (1, 3, 24, 1, (7, 7), (64, 65), {"stride": 2, "padding": 3}),
    (1, 4, 1030, 1, (2, 2), (6, 5), {}),
    (2, 5, 7, 1, (4, 5), (17, 70), {"stride": (3, 1), "padding": (1, 2), "dilation": (1, 3)}),
    (3, 8, 12, 2, (3, 3), (15, 14), {"padding": 1}),
    (2, 30, 20, 10, (2, 3), (9, 20), {"stride": (1, 2)}),
    (20, 24, 24, 24, (3, 3), (14, 15), {"padding": 1}),
    (2, 7, 14, 7, (5, 3), (20, 33), {"stride": 2, "padding": (2, 1)}),
    (3, 9, 9, 9, (3, 3), (12, 11), {"dilation": 3, "padding": 3}),
    (2, 5, 40, 5, (3, 3), (9, 10), {}),
    (2, 3, 20, 1, (1, 9), (1, 3000), {"padding": (0, 4)}),
    (2, 33, 8, 1, (1, 5), (1, 700), {"stride": (1, 5)}),
    (2, 6, 6, 6, (1, 4), (1, 2500), {}),
    # Rows of channels that lie a power of two apart, which are not read in place.
    (2, 40, 70, 1, (3, 3), (32, 32), {"padding": 1}),
    (2, 140, 45, 1, (1, 1), (16, 64), {}),
]  # fmt: skip


def convolutions():
    for (n, c, o, groups, kernel, image, more), dtype in itertools.product(CONVOLUTIONS, FLOATS):
        settings = {"stride": 1, "padding": 0, "dilation": 1} | more
        options = {name: [value, value] if isinstance(value, int) else list(value) for name, value in settings.items()}
        x, weight = real(n, c, *image, dtype=dtype), real(o, c // groups, *kernel, dtype=dtype)
        places = c // groups * math.prod(kernel)

        def both(op, tensors, counts, **options):
            function = getattr(torch.ops.aten, op).default
            checks = exact(dtype)
            if checks:
                checks["rounding"] = rounding(function, tensors, counts, **options)
            return call(op, checks, **tensors, **options)

        for bias in [real(o, dtype=dtype), None]:
            tensors = {"input": x, "weight": weight, "bias": bias}
            yield both("conv2d", tensors, [places + 1], groups=groups, **options)
        out = torch.conv2d(x, weight, groups=groups, **options)
        options |= {"transposed": False, "output_padding": [0, 0], "groups": groups, "bias_sizes": [o]}
        tensors = {"grad_output": real(*out.shape, dtype=dtype), "input": x, "weight": weight}
        positions = n * math.prod(out.shape[2:])
        counts = [o // groups * math.prod(kernel), positions, positions]
        for mask in [[True, True, True], [True, False, False], [False, True, False]]:
            wanted = [count for count, is_wanted in zip(counts, mask) if is_wanted]
            yield both("convolution_backward", tensors, wanted, output_mask=mask, **options)
    # Elements that are not finite reach every sum in which they are.
    x = real(2, 3, 20, 20)
    x[0, 1, 5, 7], x[1, 2, 0, 0] = INF, NAN
    weight = real(18, 3, 3, 3)
    weight[2, 1, 1, 1], weight[17] = NAN, 0.0
    yield call("conv2d", input=x, weight=weight, bias=None, padding=[1, 1])
    # Pixels at the border depend on few elements of the output, so not on every weight.
    small = lambda *size: (torch.arange(math.prod(size)) * 7 % 11 - 4.5).view(size)
    x, weight = small(2, 3, 9, 10), small(3, 1, 3, 3)
    weight[0, 0, 0, 0], weight[1, 0, 2, 1] = NAN, INF
    options = {"padding": [1, 1], "stride": [1, 1], "dilation": [1, 1], "groups": 3}
    more = {"transposed": False, "output_padding": [0, 0], "bias_sizes": [3], "output_mask": [True, True, True]}
    yield call("convolution_backward", grad_output=x + 0.25, input=x, weight=weight, **options, **more)


def poolings():
    for dtype, size in itertools.product(FLOATS, [(1, 1, 5, 5), (3, 40, 24, 24), (2, 17, 31, 9), (5, 64, 65)]):
        for kernel, stride, padding, ceil in [(2, 2, 0, False), (3, 2, 1, True), (3, 1, 1, False), ((5, 2), (1, 3), (2, 1), True)]:
            pair = lambda value: [value, value] if isinstance(value, int) else list(value)
            options = {"kernel_size": pair(kernel), "stride": pair(stride), "padding": pair(padding), "ceil_mode": ceil}
            for x in [real(*size, dtype=dtype), ties(*size, dtype=dtype)]:
                for dilation in [1, 2] if min(size[-2:]) > 8 else [1]:
                    more = options | {"dilation": [dilation, dilation]}
                    yield call("max_pool2d_with_indices", self=x, **more)
                    out, indices = torch.nn.functional.max_pool2d_with_indices(x, **more)
                    grad = real(*out.shape, dtype=dtype)
                    yield call("max_pool2d_with_indices_backward", grad_output=grad, self=x, indices=indices, **more)
            x = real(*size, dtype=dtype)
            for include in [True, False]:
                more = options | {"count_include_pad": include, "divisor_override": None}
                yield call("avg_pool2d", self=x, **more)
                grad = real(*torch.nn.functional.avg_pool2d(x, **more).shape, dtype=dtype)
                yield call("avg_pool2d_backward", grad_output=grad, self=x, **more)
        for target in [(1, 1), (3, 4), (7, 7), (30, 11)]:
            x = real(*size, dtype=dtype)
            yield call("_adaptive_avg_pool2d", self=x, output_size=list(target))
            grad = real(*size[:-2], *target, dtype=dtype)
            yield call("_adaptive_avg_pool2d_backward", grad_output=grad, self=x)
    for dtype in INTS:
        yield call("max_pool2d", self=whole(3, 20, 21, dtype=dtype), kernel_size=[3, 3], padding=[1, 1])
    x = torch.full((1, 4, 4), -INF)
    yield call("max_pool2d_with_indices", self=x, kernel_size=[2, 2])


def integer_pooling():
    for dtype in [torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.uint16, torch.uint32, torch.uint64, torch.bool]:
        x = torch.arange(-105, 105).reshape(2, 3, 5, 7).to(dtype)
        yield call("avg_pool2d", self=x, kernel_size=[2, 2])
        yield call("avg_pool2d_backward", grad_output=x[:, :, :2, :3], self=x, kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], ceil_mode=False, count_include_pad=True, divisor_override=None)
        yield call("_adaptive_avg_pool2d", self=x, output_size=[2, 3])
