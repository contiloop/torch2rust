# SPDX-License-Identifier: BSD-3-Clause
"""Compare convolution outputs and all first derivatives with PyTorch."""
import pytest
import torch


def run(m, dims, transposed, groups, batched, bias, extra):
    spatial = (3, 4, 5)[-dims:]
    kernel = (2, 3, 2)[-dims:]
    stride = (2, 1, 2)[-dims:]
    dilation = (1, 2, 3)[-dims:]
    options = dict(stride=stride, padding=1, dilation=dilation, groups=groups)
    if transposed:
        options["output_padding"] = (1, 1, extra)[-dims:]
    name = ("conv_transpose" if transposed else "conv") + str(dims) + "d"
    def leaf(shape):
        import math
        t = m.arange(2 * math.prod(shape), dtype=m.float64).reshape(*shape, 2)
        return (t / 128)[..., 1].requires_grad_()
    x = leaf(((2,) if batched else ()) + (4,) + spatial)
    w = leaf(((4, 6 // groups) if transposed else (6, 4 // groups)) + kernel)
    b = leaf((6,)) if bias else None
    y = getattr(m.nn.functional, name)(x, w, b, **options)
    y.backward(m.arange(y.numel(), dtype=m.float64).reshape(y.shape) / 64)
    return y, x.grad, w.grad, b.grad if bias else None


@pytest.mark.parametrize("dims,transposed", [(1, True), (2, True), (3, True), (3, False)])
@pytest.mark.parametrize("groups,batched,bias,extra", [(1, True, True, 1), (2, False, False, 2)])
def test_convolution(dims, transposed, groups, batched, bias, extra):
    from compare import same
    same(lambda m: run(m, dims, transposed, groups, batched, bias, extra), works=True)
