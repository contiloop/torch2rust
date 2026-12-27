# SPDX-License-Identifier: BSD-3-Clause

from suites import aten_ops
from suites.gpu_ops import T, V, call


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
    for dtype in ("float16", "bfloat16"):
        x, w = T([2, 3, 8, 9], dtype), T([4, 3, 3, 3], dtype)
        yield call("conv2d", input=x, weight=w, padding=[1, 1])
        yield call("convolution_backward", grad_output=T([2, 4, 8, 9], dtype), input=x, weight=w, bias_sizes=[4],
                   stride=[1, 1], padding=[1, 1], dilation=[1, 1], transposed=False, output_padding=[0, 0],
                   groups=1, output_mask=[True, True, True])
        yield call("avg_pool2d", self=x, kernel_size=[2, 2], stride=[2, 2])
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
            # On the RTX 3090, 69 weights exceed tolerance. Products are integers divided
            # by 65536, so their exact sum fits in float64. At [40,14,0,1] the numerator
            # is 2735 (also GradEach), while the CUDA float32 reference gives 2708.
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


def upsamplings():
    for dtype in ("float32", "float16", "bfloat16"):
        x1 = T([2, 4, 9], dtype)
        g1 = T([2, 4, 15], dtype)
        yield call("upsample_nearest1d", self=x1, output_size=[15], scales=None)
        yield call("_upsample_nearest_exact1d", self=x1, output_size=[15], scales=None)
        yield call("upsample_nearest1d_backward", grad_output=g1, output_size=[15], input_size=[2, 4, 9], scales=None)
        yield call("upsample_linear1d", self=x1, output_size=[15], align_corners=False, scales=None)
        yield call("upsample_linear1d_backward", grad_output=g1, output_size=[15], input_size=[2, 4, 9], align_corners=False, scales=None)

        x2 = T([2, 4, 9, 11], dtype)
        g2 = T([2, 4, 16, 7], dtype)
        yield call("upsample_nearest2d", self=x2, output_size=[16, 7], scales_h=None, scales_w=None)
        yield call("_upsample_nearest_exact2d", self=x2, output_size=[16, 7], scales_h=None, scales_w=None)
        yield call("upsample_nearest2d_backward", grad_output=g2, output_size=[16, 7], input_size=[2, 4, 9, 11], scales_h=None, scales_w=None)
        for ac in (False, True):
            yield call("upsample_bilinear2d", self=x2, output_size=[16, 7], align_corners=ac, scales_h=None, scales_w=None)
            yield call("upsample_bilinear2d_backward", grad_output=g2, output_size=[16, 7], input_size=[2, 4, 9, 11], align_corners=ac, scales_h=None, scales_w=None)
            yield call("upsample_bicubic2d", self=x2, output_size=[16, 7], align_corners=ac, scales_h=None, scales_w=None)
            yield call("upsample_bicubic2d_backward", grad_output=g2, output_size=[16, 7], input_size=[2, 4, 9, 11], align_corners=ac, scales_h=None, scales_w=None)
        yield call("_upsample_bilinear2d_aa", self=x2, output_size=[16, 7], align_corners=False, scales_h=None, scales_w=None)
        yield call("_upsample_bilinear2d_aa_backward", grad_output=g2, output_size=[16, 7], input_size=[2, 4, 9, 11], align_corners=False, scales_h=None, scales_w=None)
        yield call("_upsample_bicubic2d_aa", self=x2, output_size=[16, 7], align_corners=False, scales_h=None, scales_w=None)
        yield call("_upsample_bicubic2d_aa_backward", grad_output=g2, output_size=[16, 7], input_size=[2, 4, 9, 11], align_corners=False, scales_h=None, scales_w=None)

        x3 = T([1, 3, 4, 5, 6], dtype)
        g3 = T([1, 3, 7, 3, 9], dtype)
        yield call("upsample_nearest3d", self=x3, output_size=[7, 3, 9], scales_d=None, scales_h=None, scales_w=None)
        yield call("_upsample_nearest_exact3d", self=x3, output_size=[7, 3, 9], scales_d=None, scales_h=None, scales_w=None)
        yield call("upsample_trilinear3d", self=x3, output_size=[7, 3, 9], align_corners=False, scales_d=None, scales_h=None, scales_w=None)
        yield call("upsample_trilinear3d_backward", grad_output=g3, output_size=[7, 3, 9], input_size=[1, 3, 4, 5, 6], align_corners=False, scales_d=None, scales_h=None, scales_w=None)
        yield call("_adaptive_avg_pool3d", self=x3, output_size=[2, 3, 2])
        yield call("_adaptive_avg_pool3d_backward", grad_output=T([1, 3, 2, 3, 2], dtype), self=x3)


def image_columns():
    opts = dict(kernel_size=[2, 3], padding=[1, 0], stride=[1, 2], dilation=[2, 1])
    for dtype in ("float32", "float16"):
        yield call("im2col", self=T([2, 3, 4, 5], dtype), **opts)
        yield call("col2im", self=T([2, 18, 8], dtype), output_size=[4, 5], **opts)
