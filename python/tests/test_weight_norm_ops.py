# SPDX-License-Identifier: BSD-3-Clause
"""The weight-normalization operators that torch exposes directly."""

import pytest


def exercise(m, dtype, dim, graph):
    kind = getattr(m, dtype)
    v = (m.arange(1, 25, dtype=kind).reshape(2, 4, 3) / 8).transpose(1, 2).requires_grad_()
    g = m.ones((), dtype=kind) if dim == -1 else m.ones(
        tuple(n if d == dim else 1 for d, n in enumerate(v.shape)), dtype=kind)
    g.requires_grad_()
    y = m._weight_norm(v, g, dim)
    grad = m.arange(24, dtype=kind).reshape(2, 3, 4) / 16
    first = m.autograd.grad(y, (v, g), grad, create_graph=graph)
    second = m.autograd.grad(first[0].sum(), (v, g)) if graph else None
    pair = m._weight_norm_interface(v.contiguous(), g, dim) if dim in (0, 2) else None
    return y, pair, first, second


@pytest.mark.parametrize("dim", [-1, 0, 1, 2])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("graph", [True, False])
def test_weight_norm(dtype, dim, graph):
    from compare import same
    same(lambda m: exercise(m, dtype, dim, graph), works=True)


@pytest.mark.parametrize("dim", [0, 2])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_saved_precision(dtype, dim):
    from compare import same
    same(lambda m: exercise(m, dtype, dim, False), works=True)
