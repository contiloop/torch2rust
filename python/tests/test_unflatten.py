# SPDX-License-Identifier: BSD-3-Clause

import inspect

import pytest
import torch
import torch2rust

from opinfo import check_values


@pytest.mark.parametrize("kind", ["tuple", "list", "size"])
def test_unflatten(kind):
    def run(m):
        shape = {"tuple": (2, -1), "list": [2, 3], "size": m.Size([2, 3])}[kind]
        layer = m.nn.Unflatten(-1, shape)
        x = m.arange(12, dtype=m.float64).reshape(6, 2).t().requires_grad_()
        y = layer(x)
        y.square().sum().backward()
        return repr(layer), y, x.grad, list(layer.state_dict())

    assert list(inspect.signature(torch.nn.Unflatten).parameters) == list(inspect.signature(torch2rust.nn.Unflatten).parameters)
    assert torch.nn.Unflatten.NamedShape == torch2rust.nn.Unflatten.NamedShape
    check_values(run(torch), run(torch2rust))


@pytest.mark.parametrize("dim,size", [(1, 2), (1, [2, 3.0]), (1.5, (2, 3)), ("C", [("H", 2)]), (1, (2, 4))])
def test_unflatten_errors(dim, size):
    with pytest.raises(Exception) as expected:
        torch.nn.Unflatten(dim, size)(torch.ones(2, 6))
    with pytest.raises(type(expected.value)):
        torch2rust.nn.Unflatten(dim, size)(torch2rust.ones(2, 6))
