# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the public Python names and named results with the CPU backend."""

import pytest
import torch
import torch2rust
from suites.cpu_linalg import rounded_cholesky_pivot


def check(actual, expected):
    assert str(actual.dtype) == str(expected.dtype)
    assert tuple(actual.shape) == tuple(expected.shape)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=expected.dtype), expected)


def batch(m, dtype):
    z = 1 + 1j if dtype.startswith("complex") else 1
    return m.tensor([[[4, z], [z.conjugate(), 5]], [[2, 0], [0, 2]]], dtype=getattr(m, dtype))


def run(m, dtype, op):
    a = batch(m, dtype)
    b = m.tensor([[1, 2], [3, 4]], dtype=a.dtype)
    la = m.linalg
    if op == "qr":
        result = la.qr(a, mode="reduced")
        return result.Q @ result.R
    if op == "svd":
        result = la.svd(a, full_matrices=False)
        return (result.U * result.S.unsqueeze(-2)) @ result.Vh
    if op == "eigh":
        result = la.eigh(a, UPLO="U")
        return (result.eigenvectors * result.eigenvalues.unsqueeze(-2)) @ result.eigenvectors.mH
    if op == "eig":
        return la.eig(a).eigenvalues.abs().sort().values
    if op == "eigvals":
        return la.eigvals(a).abs().sort().values
    if op == "solve":
        return la.solve(a, b)
    if op == "lu_solve":
        lu = la.lu_factor(a)
        return la.lu_solve(lu.LU, lu.pivots, b.unsqueeze(-1))
    if op == "lstsq":
        tall = m.cat([a, b.unsqueeze(1)], dim=1)
        return la.lstsq(tall, tall[..., :1], driver="gelsy").solution
    if op == "vector_norm":
        return la.vector_norm(a, ord=2, dim=-1, keepdim=True)
    if op.startswith("matrix_norm"):
        return la.matrix_norm(a, ord={"matrix_norm": "fro", "matrix_norm_nuc": "nuc", "matrix_norm_2": 2}[op])
    return getattr(la, op)(a)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("op", (
    "cholesky qr svd svdvals eig eigvals eigh eigvalsh inv solve lu_solve lstsq "
    "matrix_norm matrix_norm_nuc matrix_norm_2 vector_norm"
).split())
def test_public_linalg(dtype, op):
    expected = run(torch, dtype, op)
    check(run(torch2rust, dtype, op), expected)


@pytest.mark.parametrize("op", ["inv", "solve", "cholesky"])
def test_singular_batch(op):
    def invoke(m):
        a = m.tensor([[[2., 0.], [0., 2.]], [[1., 1.], [1., 1.]]])
        args = (a, a) if op == "solve" else (a,)
        assert issubclass(m.linalg.LinAlgError, RuntimeError)
        with pytest.raises(m.linalg.LinAlgError, match="Batch element 1"):
            getattr(m.linalg, op)(*args)
        return getattr(m.linalg, op + "_ex")(*args).info

    actual = invoke(torch2rust)
    if op == "cholesky":
        a = torch.tensor([[[2., 0.], [0., 2.]], [[1., 1.], [1., 1.]]])
        if rounded_cholesky_pivot(a):
            check(actual, torch.linalg.lu_factor_ex(a).info)
            return
    check(actual, invoke(torch))


def test_indefinite_cholesky_batch():
    def invoke(m):
        a = m.tensor([[[2., 0.], [0., 2.]], [[1., 1.], [1., -1.]]])
        with pytest.raises(m.linalg.LinAlgError, match="Batch element 1"):
            m.linalg.cholesky(a)
        return m.linalg.cholesky_ex(a).info

    check(invoke(torch2rust), invoke(torch))


def test_rank_one_eig():
    def values(m):
        return m.linalg.eig(m.ones(70, 70)).eigenvalues.abs().sort().values

    check(values(torch2rust), values(torch))


def other(m, op):
    a = batch(m, "float64")[0]
    b = m.tensor([[2.], [3.]], dtype=a.dtype)
    la = m.linalg
    if op == "cross":
        v = m.tensor([1., 2., 3.])
        return la.cross(v, v.flip(0))
    if op == "householder_product":
        factors, tau = m.geqrf(a)
        return la.householder_product(factors, tau) @ factors.triu()
    if op in ("ldl_factor", "ldl_factor_ex", "ldl_solve"):
        factor = la.ldl_factor_ex(a) if op == "ldl_factor_ex" else la.ldl_factor(a)
        return la.ldl_solve(factor.LD, factor.pivots, b)
    if op == "lu":
        result = la.lu(a)
        return result.P @ result.L @ result.U
    if op == "lu_factor_ex":
        result = la.lu_factor_ex(a)
        return la.lu_solve(result.LU, result.pivots, b)
    if op == "matmul":
        return la.matmul(a, b)
    if op == "matrix_power":
        return la.matrix_power(a, -2)
    if op == "multi_dot":
        return la.multi_dot([a, a, b])
    if op == "slogdet":
        return la.slogdet(a).logabsdet
    if op == "solve_triangular":
        return la.solve_triangular(a, b, upper=True)
    if op == "tensorinv":
        return la.tensorinv(a, ind=1)
    if op == "tensorsolve":
        return la.tensorsolve(a, b.flatten())
    if op == "vander":
        return la.vander(b.flatten(), N=3)
    if op == "vecdot":
        return la.vecdot(a, a)
    return getattr(la, op)(a)


@pytest.mark.parametrize("op", (
    "cond cross det diagonal householder_product ldl_factor ldl_factor_ex ldl_solve lu lu_factor_ex "
    "matmul matrix_exp matrix_power matrix_rank multi_dot norm pinv slogdet solve_triangular "
    "tensorinv tensorsolve vander vecdot"
).split())
def test_other_linalg(op):
    expected = other(torch, op)
    check(other(torch2rust, op), expected)


def test_eig_out(m):
    a = batch(m, "float64")
    values = m.empty((2, 2), dtype=m.complex128)
    vectors = m.empty((2, 2, 2), dtype=m.complex128)
    result = m.linalg.eig(a, out=(values, vectors))
    assert result.eigenvalues is values
    assert result.eigenvectors is vectors
    av = a.to(m.complex128) @ vectors
    assert m.allclose(av, vectors * values.unsqueeze(-2))


def test_linalg_return_types():
    expected = {name for name in dir(torch.return_types) if name.startswith("linalg_")}
    actual = {name for name in dir(torch2rust.return_types) if name.startswith("linalg_")}
    assert actual == expected
    for name in expected:
        reference = getattr(torch.return_types, name)
        result = getattr(torch2rust.return_types, name)
        assert result.__match_args__ == reference.__match_args__
        assert result.n_fields == reference.n_fields


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("needs_a,needs_b", [(True, True), (True, False), (False, True)])
def test_solve_backward(dtype, needs_a, needs_b):
    def gradients(m):
        a = batch(m, dtype).requires_grad_(needs_a)
        b = m.tensor([[1, 2], [3, 4]], dtype=a.dtype, requires_grad=needs_b)
        solution = m.linalg.solve(a, b)
        solution.backward(m.ones_like(solution))
        return a.grad, b.grad

    expected = gradients(torch)
    for result, reference in zip(gradients(torch2rust), expected, strict=True):
        if reference is None:
            assert result is None
        else:
            check(result, reference)


@pytest.mark.parametrize("op", ["pairwise_distance", "pdist"])
def test_distance_aliases(op):
    def call(m):
        x = batch(m, "float64")[0]
        fn = getattr(m.nn.functional, op)
        return fn(x, x.t()) if op == "pairwise_distance" else fn(x)

    check(call(torch2rust), call(torch))
