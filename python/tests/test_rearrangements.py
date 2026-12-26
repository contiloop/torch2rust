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


@pytest.mark.parametrize("layout", ["ij", "xy"])
def test_grid_and_products(layout):
    def run(m):
        x, y = m.arange(4, dtype=m.float32), m.arange(2, dtype=m.float32)
        grids = m.meshgrid(x, y, indexing=layout)
        result = [(v.tolist(), v.stride(), v.data_ptr() == base.data_ptr())
                  for v, base in zip(grids, (x, y))]
        result.append(m.cartesian_prod(x, y).tolist())
        result.append(m.combinations(x, 2, with_replacement=True).tolist())
        result.append(m.block_diag(x, y, m.tensor(2.)).tolist())
        return result

    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("name", ["moveaxis", "swapaxes", "swapdims"])
def test_axis_view_change(name):
    def run(m):
        source = m.arange(12, dtype=m.float32).requires_grad_()
        base = (source * 2).reshape(3, 4)
        view = getattr(base[:, 1:], name)(0, 1)
        view.mul_(3)
        base.sum().backward()
        return (view.storage_offset(), view.stride(), base.tolist(), source.grad.tolist(),
                view.untyped_storage().data_ptr() == base.untyped_storage().data_ptr())

    assert run(torch2rust) == run(torch)


def test_unravel():
    def run(m):
        idx = m.tensor([[-1, 0, 8], [7, 19, 25]])
        return [(x.tolist(), x.stride(), x.storage_offset()) for x in m.unravel_index(idx, (2, 3, 4))]
    assert run(torch2rust) == run(torch)


def test_dim_order():
    def run(m):
        a = m.ones(2, 3, 4)
        views = [a, a.transpose(0, 1), a.permute(2, 0, 1), a[:1].expand(4, 3, 4)]
        with pytest.raises(RuntimeError):
            a[:1].dim_order(ambiguity_check=True)
        return [x.dim_order() for x in views]
    assert run(torch2rust) == run(torch)


def test_legacy_resize():
    def run(m):
        x = m.arange(6., requires_grad=True)
        with pytest.warns(UserWarning, match="deprecated"):
            y = x.resize(2, 3)
        with pytest.warns(UserWarning, match="deprecated"):
            z = y.t().resize_as(x)
        z.sum().backward()
        return y.data_ptr() == x.data_ptr(), z.data_ptr() == x.data_ptr(), z.tolist(), x.grad.tolist()
    assert run(torch2rust) == run(torch)


def test_as_strided_scatter_derivative():
    # For size 2, stride 2 and offset 1, the sum equals
    # x[0] + src[0] + x[2] + src[1] + x[4] + x[5]. All terms below
    # are exactly representable. Changing each x[i] by one proves the slope.
    def evaluate(x, src):
        return x.as_strided_scatter(src, (2,), (2,), 1).sum()

    x = torch.arange(6., requires_grad=True)
    src = torch.tensor([7., 8.])
    slope = torch.stack([evaluate(x + step, src) - evaluate(x, src) for step in torch.eye(6)])
    native, = torch.autograd.grad(evaluate(x, src), x)
    assert torch.equal(native, 1 - slope)
    y = torch2rust.arange(6., requires_grad=True)
    evaluate(y, torch2rust.tensor(src.tolist())).backward()
    assert y.grad.tolist() == slope.tolist()
