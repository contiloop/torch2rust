# SPDX-License-Identifier: BSD-3-Clause


def depthwise_gradients():
    """CPU cannot select gradients for these CUDA-only operators."""
    from suites.aten_ops import T

    for dims, op in ((2, "_conv_depthwise2d"), (3, "conv_depthwise3d")):
        for channels in (1, 2):
            for dtype in ("float32", "float64", "float16", "bfloat16"):
                args = dict(self=T([1, channels] + [4] * dims, dtype),
                            weight=T([2, 1] + [2] * dims, dtype), bias=T([2], dtype),
                            kernel_size=[2] * dims, stride=[1] * dims,
                            padding=[0] * dims, dilation=[1] * dims)
                yield {"op": op, "args": args, "requires_grad": ["bias", "self", "weight"]}
