# SPDX-License-Identifier: BSD-3-Clause
"""Forward gradients through views, followed by a reverse derivative."""

import torch
from parity import Case
from torch.autograd import forward_ad


def cases():
    def run(x, v):
        x.requires_grad_()
        v.requires_grad_()
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(x, v)
            y = dual.transpose(0, 1).exp()
            primal, tangent = forward_ad.unpack_dual(y)
            dx, dv = torch.autograd.grad(tangent.sum(), (x, v), retain_graph=True)
            (reverse,) = torch.autograd.grad(primal.sum(), (x,))
            hvp = forward_ad.unpack_dual(reverse).tangent
            return primal, tangent, dx, dv, reverse, hvp

    x = torch.tensor([[0.5, 0.7], [-0.4, 0.1]], dtype=torch.float64)
    yield Case("exp", "exp", run, {"x": x, "v": x.flip(0)})

    def reshape(x, v):
        # The tangent of sort is made in another memory order than the values. The view must not
        # apply the strides of one to the other.
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(x, v)
            y = dual.movedim(1, -1).sort(-1).values.reshape(2, 1, 4, 3)
            return tuple(forward_ad.unpack_dual(y))

    x = ((torch.arange(24) * 7 + 3) % 24).double().reshape(2, 3, 4)
    yield Case("reshape", "reshape", reshape, {"x": x, "v": x.flip(1).sin()})
