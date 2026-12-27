# SPDX-License-Identifier: BSD-3-Clause
"""The dense MPS formula can be checked against CPU linear's autograd graph."""

import torch
from parity import Case


def derivatives(x, dy, w, dx, dw, db):
    for t in (x, dy, w, dx, dw, db):
        t.requires_grad_()
    bias = torch.zeros_like(db, requires_grad=True)
    y = torch.nn.functional.linear(x, w, bias)
    first = torch.autograd.grad(y, (x, w, bias), dy, create_graph=True)
    second = torch.autograd.grad(first, (x, dy, w), (dx, dw, db), create_graph=True)
    third = torch.autograd.grad(sum(t.sum() for t in second), (dx, dw, db))
    return first + second + third


def cases():
    rng = torch.Generator().manual_seed(391)

    def sample(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float64)

    for lead in ((), (4,), (2, 3)):
        yield Case(f"linear_rank_{len(lead) + 1}", "linear_backward", derivatives, dict(
            x=sample(*lead, 3), dy=sample(*lead, 2), w=sample(2, 3),
            dx=sample(*lead, 3), dw=sample(2, 3), db=sample(2)))
