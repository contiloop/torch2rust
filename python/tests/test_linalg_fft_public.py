# SPDX-License-Identifier: BSD-3-Clause
"""Public Python wrappers and documentation exported by PyTorch 2.12.1."""

import warnings

import pytest
import torch
import torch2rust

from opinfo import check_values


def removed(m):
    x = m.eye(2)
    for call in (
        lambda: m.eig(x, True, e=None, v=None),
        lambda: m.symeig(x, upper=False),
        lambda: m.solve(x, A=x),
        lambda: m.lstsq(x, x, out=None),
        lambda: m.matrix_rank(x, symmetric=True),
        lambda: x.eig(eigenvectors=True),
        lambda: x.symeig(),
        lambda: x.solve(other=x),
        lambda: x.lstsq(x),
    ):
        with pytest.raises(RuntimeError) as err:
            call()
        yield err.type, str(err.value)


def test_removed_linalg():
    assert list(removed(torch2rust)) == list(removed(torch))


def precision(m):
    original = m.get_float32_matmul_precision()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            states = []
            for value in ("highest", "medium", "HIGH", b"high", "invalid", "highest"):
                states.append((m.set_float32_matmul_precision(precision=value),
                               m.get_float32_matmul_precision()))
            with pytest.raises(RuntimeError) as err:
                m.set_float32_matmul_precision(None)
            return states, [(w.category, str(w.message).split(" (Triggered internally")[0])
                            for w in caught], str(err.value)
    finally:
        m.set_float32_matmul_precision(original)


def test_precision():
    assert precision(torch2rust) == precision(torch)


def functional(m):
    x = m.tensor([[2., 1.], [1., 1.]])
    for name in ("cdist", "chain_matmul", "tensordot", "lu"):
        assert getattr(m, name) is getattr(m.functional, name)
    for mode in ("use_mm_for_euclid_dist_if_necessary", "use_mm_for_euclid_dist",
                 "donot_use_mm_for_euclid_dist"):
        yield m.functional.cdist(x, x, compute_mode=mode)
    with pytest.raises(ValueError):
        m.cdist(x, x, compute_mode="invalid")
    yield m.functional.chain_matmul(x, x, x)
    yield m.functional.tensordot(x, x)
    for dims in (0, 1, ([0], [1]), m.tensor([[1], [0]]), m.tensor(1)):
        yield m.tensordot(x, x, dims=dims)
    with pytest.raises(IndexError):
        m.tensordot(x, x, m.tensor(3))
    for dims in (-1, 3, "bad", None):
        with pytest.raises(RuntimeError):
            m.tensordot(x, x, dims)
    out = m.empty_like(x)
    assert m.chain_matmul(x, x, out=out) is out
    yield out
    assert m.tensordot(x, x, 1, out) is out
    yield out
    for infos in (False, True):
        result = m.functional.lu(x, get_infos=infos)
        if infos:
            assert result.info is result[2]
        yield tuple(result)
        method = x.lu(get_infos=infos)
        assert type(method) is tuple
        yield method
        buffers = [m.empty(0, dtype=v.dtype) for v in result]
        assert m.lu(x, get_infos=infos, out=buffers) is buffers
        yield tuple(buffers)
    with pytest.raises(TypeError):
        m.lu(x, out=(out,))


def test_functional():
    for expected, actual in zip(functional(torch), functional(torch2rust), strict=True):
        check_values(expected, actual)


def test_common_notes():
    assert torch2rust.linalg.common_notes == torch.linalg.common_notes


def grouped(m):
    x = m.arange(24, dtype=m.float32).reshape(2, 3, 4)
    y = x.transpose(-2, -1)
    f = m.nn.functional.grouped_mm
    yield f(mat_a=x, mat_b=y, out_dtype=m.float32)
    rows = x.reshape(6, 4)
    yield f(rows, y, offs=m.tensor([2, 6], dtype=m.int32))
    with pytest.raises(RuntimeError):
        f(rows, y)
    with pytest.raises(TypeError):
        f(x, y, None)


def test_grouped_mm():
    for expected, actual in zip(grouped(torch), grouped(torch2rust), strict=True):
        check_values(expected, actual)
