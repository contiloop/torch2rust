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


def upsamplings():
    for dtype in FLOATS:
        x2 = real(2, 8, 17, 19, dtype=dtype)
        for osize in ([34, 38], [9, 11]):
            g2 = real(2, 8, *osize, dtype=dtype)
            for op in ("upsample_nearest2d", "_upsample_nearest_exact2d"):
                yield call(op, self=x2, output_size=osize, scales_h=None, scales_w=None)
                yield call(f"{op}_backward", grad_output=g2, output_size=osize, input_size=[2, 8, 17, 19], scales_h=None, scales_w=None)
            for ac in (False, True):
                for op in ("upsample_bilinear2d", "upsample_bicubic2d", "_upsample_bilinear2d_aa", "_upsample_bicubic2d_aa"):
                    yield call(op, self=x2, output_size=osize, align_corners=ac, scales_h=None, scales_w=None)
                    yield call(f"{op}_backward", grad_output=g2, output_size=osize, input_size=[2, 8, 17, 19], align_corners=ac, scales_h=None, scales_w=None)
            yield call("_upsample_lanczos2d_aa", self=x2, output_size=osize, align_corners=False, scales_h=None, scales_w=None)
            yield call("_upsample_lanczos2d_aa_backward", grad_output=g2, output_size=osize, input_size=[2, 8, 17, 19], align_corners=False, scales_h=None, scales_w=None)
        x2_cl = x2.to(memory_format=torch.channels_last)
        yield call("upsample_bilinear2d", self=x2_cl, output_size=[31, 29], align_corners=False, scales_h=None, scales_w=None)
        yield call("upsample_bicubic2d", self=x2_cl, output_size=[31, 29], align_corners=False, scales_h=None, scales_w=None)
        yield call("_upsample_bilinear2d_aa", self=x2_cl, output_size=[11, 13], align_corners=False, scales_h=None, scales_w=None)
        x3 = real(2, 4, 6, 7, 8, dtype=dtype)
        yield call("upsample_trilinear3d", self=x3, output_size=[11, 5, 13], align_corners=False, scales_d=None, scales_h=None, scales_w=None)
        yield call("upsample_trilinear3d_backward", grad_output=real(2, 4, 11, 5, 13, dtype=dtype), output_size=[11, 5, 13], input_size=[2, 4, 6, 7, 8], align_corners=False, scales_d=None, scales_h=None, scales_w=None)
    # uint8 images
    u2 = whole(2, 3, 15, 17, dtype=torch.uint8)
    for op in ("upsample_nearest2d", "_upsample_nearest_exact2d"):
        yield call(op, self=u2, output_size=[25, 11], scales_h=None, scales_w=None)
    for op in ("upsample_bilinear2d", "upsample_bicubic2d", "_upsample_bilinear2d_aa", "_upsample_bicubic2d_aa", "_upsample_lanczos2d_aa"):
        yield call(op, self=u2, output_size=[25, 11], align_corners=False, scales_h=None, scales_w=None)


def integer_pooling():
    for dtype in [torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.uint16, torch.uint32, torch.uint64, torch.bool]:
        x = torch.arange(-105, 105).reshape(2, 3, 5, 7).to(dtype)
        yield call("avg_pool2d", self=x, kernel_size=[2, 2])
        yield call("avg_pool2d_backward", grad_output=x[:, :, :2, :3], self=x, kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], ceil_mode=False, count_include_pad=True, divisor_override=None)
        yield call("_adaptive_avg_pool2d", self=x, output_size=[2, 3])


def image_columns():
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        opts = dict(kernel_size=[2, 3], padding=[1, 0], stride=[1, 2], dilation=[2, 1])
        yield call("im2col", self=real(2, 3, 5, 4, dtype=dtype).transpose(-1, -2), **opts)
        yield call("col2im", self=real(2, 18, 8, dtype=dtype), output_size=[4, 5], **opts)
