# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest
import torch
import torch2rust


@pytest.mark.parametrize("name", ["jacobian", "hessian", "vjp", "jvp", "hvp", "vhp"])
def test_functional(name):
    def run(lib):
        x = lib.tensor([1., 2.], dtype=lib.float64)
        y = lib.tensor([0.3, 0.7], dtype=lib.float64)
        op = getattr(lib.autograd.functional, name)
        function = lambda a, b: (a * b).sin() + a.square()
        scalar = lambda a, b: function(a, b).sum()
        if name == "jacobian":
            return op(function, (x, y))
        if name == "hessian":
            return op(scalar, (x, y))
        if name == "vjp":
            return op(function, (x, y), y)
        return op(function if name == "jvp" else scalar, (x, y), (y, x))

    def compare(left, right):
        if isinstance(right, tuple):
            assert len(left) == len(right)
            for a, b in zip(left, right):
                compare(a, b)
        else:
            np.testing.assert_allclose(left.tolist(), right.tolist(), atol=1e-7, rtol=1e-7)
    compare(run(torch2rust), run(torch))


@pytest.mark.parametrize("order", [1, 2])
def test_gradient(order):
    for spacing in (0.5, [0.0, 1.0, 2.5, 4.0]):
        def run(lib):
            x = lib.tensor([[3., 4., 7., 11.]], dtype=lib.float64, requires_grad=True)
            step = spacing if isinstance(spacing, float) else (lib.tensor(spacing, dtype=lib.float64),)
            result, = lib.gradient(x, spacing=step, dim=1, edge_order=order)
            return result.tolist(), lib.autograd.grad(result.sum(), x)[0].tolist()
        np.testing.assert_allclose(run(torch2rust), run(torch), atol=1e-7, rtol=1e-7)
