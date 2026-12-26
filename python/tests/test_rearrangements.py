# SPDX-License-Identifier: BSD-3-Clause
"""Public variadic tensor functions and storage shared by views."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("name", ["atleast_1d", "atleast_2d", "atleast_3d", "broadcast_tensors"])
def test_variadic_tensors(name):
    def run(m):
        fn = getattr(m, name)
        a, b = m.tensor(2.), m.arange(4)
        result = fn(a, b)
        assert isinstance(result, tuple)
        assert fn() == ()
        if name.startswith("atleast"):
            assert isinstance(fn(a), m.Tensor)
            assert isinstance(fn([a]), tuple)
        return [(x.tolist(), x.stride(), x.data_ptr() == base.data_ptr())
                for x, base in zip(result, (a, b))]

    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("shapes", [(), (2,), ((0, 1), (1, 4)), ((-1,),), ((2,), (3,))])
def test_broadcast_shapes(shapes):
    try:
        expected = torch.broadcast_shapes(*shapes)
    except (RuntimeError, ValueError) as error:
        with pytest.raises(type(error)):
            torch2rust.broadcast_shapes(*shapes)
    else:
        actual = torch2rust.broadcast_shapes(*shapes)
        assert isinstance(actual, torch2rust.Size)
        assert tuple(actual) == tuple(expected)
