# SPDX-License-Identifier: BSD-3-Clause
"""Reference values for the Rust dense eigensolver API."""

import torch
from parity import Case


def factors(a, x, largest):
    a.requires_grad_()
    d, u = torch.lobpcg(a, X=x, k=2, tol=1e-11, largest=largest)
    residual = a @ u - u * d.unsqueeze(-2)
    grad, = torch.autograd.grad(d.sum() + u[..., 0, :].square().sum(), a)
    return d, u @ u.mT, residual.square().sum(), grad


def cases():
    generator = torch.Generator().manual_seed(93)
    for name, shape, largest in (("leading", (9, 9), True), ("trailing_batch", (2, 9, 9), False)):
        raw = torch.randn(shape, generator=generator, dtype=torch.float64)
        a = raw.mT @ raw + torch.eye(9)
        x = torch.randn((*shape[:-1], 2), generator=generator, dtype=a.dtype)
        yield Case(name, "lobpcg", lambda a, x, largest=largest: factors(a, x, largest),
                   {"a": a, "x": x}, {"largest": largest})
    yield Case("too_small", "lobpcg", lambda a: torch.lobpcg(a, k=2),
               {"a": torch.eye(5)}, fails=True)
