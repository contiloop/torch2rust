# SPDX-License-Identifier: BSD-3-Clause
"""CPU Unfold2d uses the padded path only when at least one padding is positive."""

import itertools

import torch
from parity import Case


def data(shape):
    return ((torch.arange(torch.Size(shape).numel()) % 7) - 3).to(torch.float64).reshape(shape)


def reference(x, w, b, padding, stride, channels_last):
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    x = x.contiguous(memory_format=fmt).requires_grad_()
    w = w.contiguous(memory_format=fmt).requires_grad_()
    b = b.requires_grad_()
    y = torch.ops.aten._slow_conv2d_forward(x, w, [2, 2], b, stride, padding)
    dy = data(y.shape).contiguous(memory_format=fmt)
    grads = torch.autograd.grad(y, (x, w, b), dy)
    return y, dy, *grads


def cases():
    pads = [(-1, -1), (-1, 0), (0, -1), (-1, 1), (1, -1), (0, 0), (1, 1)]
    for pad, step, last in itertools.product(pads, [(1, 1), (2, 1), (1, 2)], (False, True)):
        opts = dict(padding=pad, stride=step, channels_last=last)
        inputs = dict(x=data((1, 2, 5, 5)), w=data((2, 2, 2, 2)), b=data((2,)))
        yield Case(f"slow_conv2d {opts}", "_slow_conv2d_forward",
                   lambda x, w, b, opts=opts: reference(x, w, b, **opts), inputs, opts)
