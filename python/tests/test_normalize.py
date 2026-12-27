# SPDX-License-Identifier: BSD-3-Clause
"""Functional normalization, including the division into an existing tensor."""

import pytest
import torch
import torch2rust

from opinfo import check_values


def normalized(m, dtype, kwargs, device="cpu"):
    values = [[0, 0, 0], [3, -4, 0], [1, 2, -2]]
    if dtype.startswith("complex"):
        values[1][0] = 3 + 4j
    x = m.tensor(values, dtype=getattr(m, dtype), device=device).t().requires_grad_()
    y = m.nn.functional.normalize(x, **kwargs)
    y.backward(m.ones_like(y))
    return y, x.grad


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "complex64", "complex128"])
def test_normalize_types(device, dtype):
    if device == "mps":
        if not all(m.mps.is_available() for m in (torch, torch2rust)):
            pytest.skip("MPS unavailable")
        if dtype in ("float64", "complex128"):
            pytest.skip("MPS has no double precision")
    for kwargs in ({}, {"dim": 0}, {"dim": 0, "eps": 0.25}):
        expected = normalized(torch, dtype, kwargs, device)
        check_values(expected, normalized(torch2rust, dtype, kwargs, device))


@pytest.mark.parametrize("p", [0, 0.5, 1, 2, 3.5, -1, float("inf"), -float("inf"), "fro", None])
@pytest.mark.parametrize("dim", [-1, (0, -1), (), None])
def test_normalize_order(p, dim):
    kwargs = dict(p=p, dim=dim, eps=1.0)
    expected = normalized(torch, "float64", kwargs)
    check_values(expected, normalized(torch2rust, "float64", kwargs))


def out_case(m, kind):
    x = m.tensor([[3.0, 4.0], [0.0, 0.0]])
    out = x if kind == "alias" else m.empty(2, 2).t() if kind == "view" else m.empty(0)
    result = m.nn.functional.normalize(x, 2, -1, 0.5, out)
    assert result is out
    return x, out


@pytest.mark.parametrize("kind", ["alias", "view", "resize"])
def test_normalize_out(kind):
    check_values(out_case(torch, kind), out_case(torch2rust, kind))


def error_case(m, case):
    x = m.ones(2, 3, requires_grad=case == "input_grad")
    f = m.nn.functional.normalize
    if case == "order":
        return f(x, p="bad")
    if case == "complex_order":
        return f(x, p=1j)
    if case == "matrix_dim":
        return f(x, p="nuc")
    if case == "dim":
        return f(x, dim=-3)
    if case == "repeat":
        return f(x, dim=(1, -1))
    if case == "integer":
        return f(x.long())
    if case == "empty":
        return f(m.empty(2, 0), p=-1)
    if case == "overlap":
        return f(x, out=m.empty(1, 3).expand(2, 3))
    out = m.empty(2, 3, dtype=m.long if case == "cast" else m.float32, requires_grad=case == "out_grad")
    return f(x, out=out)


@pytest.mark.parametrize("case", [
    "dim", "repeat", "integer", "empty", "input_grad", "out_grad", "cast", "overlap",
    "order", "complex_order", "matrix_dim",
])
def test_normalize_error(case):
    with pytest.raises((RuntimeError, IndexError)) as expected:
        error_case(torch, case)
    with pytest.raises(type(expected.value)) as actual:
        error_case(torch2rust, case)
    assert str(actual.value) == str(expected.value)


def nuclear_case(m, batched, dim, out):
    x = m.tensor([[3., 1., 0.], [-1., 2., 1.]], dtype=m.float64)
    if batched:
        x = m.stack([x, x * 2], dim=1)
    if out:
        result = m.nn.functional.normalize(x, "nuc", dim, out=x)
        assert result is x
        return result
    x.requires_grad_()
    y = m.nn.functional.normalize(x, p="nuc", dim=dim)
    y.backward(m.ones_like(y))
    return y, x.grad


@pytest.mark.parametrize("batched,dim", [(False, None), (False, (0, 1)), (True, (0, -1))])
@pytest.mark.parametrize("out", [False, True])
def test_normalize_nuclear(batched, dim, out):
    expected = nuclear_case(torch, batched, dim, out)
    check_values(expected, nuclear_case(torch2rust, batched, dim, out))


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("order,dim,dtype", [
    ("nuc", (0, 1), "int64"), ("nuc", (0, 1), "float16"), ("nuc", (1, -1), "float32"),
    ("nuc", 0, "float32"), ("nuc", (), "float32"), ("bad", None, "float32"),
    ("fro", (0, 1, 2), "float32"),
])
def test_normalize_string_error(device, order, dim, dtype):
    if device == "mps" and not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m):
        x = m.ones(2, 3, dtype=getattr(m, dtype), device=device)
        return m.nn.functional.normalize(x, order, dim)

    with pytest.raises(RuntimeError) as expected:
        run(torch)
    with pytest.raises(type(expected.value)) as actual:
        run(torch2rust)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("order", [2, "fro"])
def test_normalize_mps_out(order):
    if not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m):
        x = m.tensor([[3., -4.], [0., 0.]], device="mps")
        out = m.empty_like(x)
        assert m.nn.functional.normalize(x, order, (0, 1), out=out) is out
        return out

    check_values(run(torch), run(torch2rust))


def test_normalize_nuclear_batched_none():
    with pytest.raises(RuntimeError) as expected:
        torch.nn.functional.normalize(torch.ones(2, 3, 4), "nuc", None)
    with pytest.raises(type(expected.value)) as actual:
        torch2rust.nn.functional.normalize(torch2rust.ones(2, 3, 4), "nuc", None)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("op", ["clamp_min", "clamp_max"])
def test_normalize_mps_scalar_limits(op):
    if not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m, dtype, limit):
        values = [-float("inf"), -0.5, 0., 0.125, 3., float("inf"), float("nan")]
        x = m.tensor(values, device="mps", dtype=getattr(m, dtype))
        return getattr(x, op)(limit).cpu().float()

    # A half limit stored as bfloat16 can turn a small positive denominator into zero.
    for dtype in ("float16", "bfloat16"):
        for limit in (1e-12, 0.25):
            expected = run(torch, dtype, limit)
            actual = torch.from_numpy(run(torch2rust, dtype, limit).numpy())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
