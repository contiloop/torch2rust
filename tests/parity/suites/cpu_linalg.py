# SPDX-License-Identifier: BSD-3-Clause
"""Public decompositions, solves and their error paths on CPU."""

import torch
from parity import Case


def qr_product(a):
    q, r = torch.linalg.qr(a)
    return q @ r


def svd_product(a):
    u, s, vh = torch.linalg.svd(a)
    return (u * s.unsqueeze(-2)) @ vh


def eigh_product(a):
    w, v = torch.linalg.eigh(a)
    return (v * w.unsqueeze(-2)) @ v.mH


def lu_product(a):
    p, l, u = torch.linalg.lu(a)
    return p @ l @ u


def cases():
    for dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        z = 1 + 1j if dtype.is_complex else 1
        a = torch.tensor([[[4, z], [z.conjugate(), 5]], [[2, 0], [0, 2]]], dtype=dtype)
        b = torch.tensor([[6, 7], [4, 6]], dtype=dtype)
        for op in ("cholesky", "eigvalsh", "svdvals", "inv"):
            yield Case(f"{op} {dtype}", op, getattr(torch.linalg, op), {"a": a})
        yield Case(f"solve {dtype}", "solve", torch.linalg.solve, {"a": a, "b": b})
        yield Case(f"lu_solve {dtype}", "lu_solve", lambda a, b: torch.linalg.lu_solve(
            *torch.linalg.lu_factor(a), b), {"a": a, "b": b.unsqueeze(-1)})
        for op, fn in (("qr", qr_product), ("svd", svd_product), ("eigh", eigh_product),
                       ("lu", lu_product), ("inverse", torch.inverse),
                       ("cholesky_inverse", lambda a: torch.cholesky_inverse(torch.linalg.cholesky(a)))):
            yield Case(f"{op} {dtype}", op, fn, {"a": a})
        for op, fn in (
            ("cholesky_solve", lambda a, b: torch.cholesky_solve(b, torch.linalg.cholesky(a))),
            ("triangular", lambda a, b: torch.linalg.solve_triangular(a, b, upper=True)),
            ("lstsq", lambda a, b: torch.linalg.lstsq(a, b).solution),
            ("ldl_solve", lambda a, b: torch.linalg.ldl_solve(*torch.linalg.ldl_factor(a), b)),
        ):
            yield Case(f"{op} {dtype}", op, fn, {"a": a, "b": b.unsqueeze(-1)})
        # Non-Hermitian pivoting, broadcast batches and two right-hand sides.
        pivot = torch.tensor([[0, z], [2, 1]], dtype=dtype)
        yield Case(f"broadcast solve {dtype}", "solve", torch.linalg.solve, {"a": pivot, "b": a})
        yield Case(f"broadcast LU {dtype}", "lu_solve",
                   lambda a, b: torch.linalg.lu_solve(*torch.linalg.lu_factor(a), b),
                   {"a": pivot, "b": a})
        tall = torch.cat((a, b.unsqueeze(1)), dim=1)
        yield Case(f"tall QR {dtype}", "qr", qr_product, {"a": tall})
        yield Case(f"tall least squares {dtype}", "lstsq", lambda a, b: torch.linalg.lstsq(a, b).solution,
                   {"a": tall, "b": tall[..., :1]})
        for label, rhs in (("vector", tall[..., 0]), ("two columns", tall)):
            layout = torch.linalg.lstsq(tall, rhs).solution.stride()
            yield Case(f"tall {label} {dtype}", "lstsq", lambda a, b: torch.linalg.lstsq(a, b).solution,
                       {"a": tall, "b": rhs}, {"stride": layout})
        singular = a.clone()
        singular[1] = 1
        for op in ("cholesky", "inv", "solve"):
            inputs = {"a": singular}
            if op == "solve":
                inputs["b"] = b
            yield Case(f"singular {op} {dtype}", op, getattr(torch.linalg, op), inputs, fails=True)
            yield Case(f"info {op} {dtype}", op + "_ex",
                       lambda *args, fn=getattr(torch.linalg, op + "_ex"): fn(*args).info, inputs)
        yield Case(f"rank one {dtype}", "rank_one",
                   lambda a: torch.linalg.eig(a).eigenvalues.abs().sort().values,
                   {"a": torch.ones(70, 70, dtype=dtype)})
        # The order is fixed for triangular matrices. Include a defective repeated root and zeros.
        triangular = torch.tensor([[[z, 2], [0, z]], [[0, 0], [0, 0]]], dtype=dtype)
        yield Case(f"eig {dtype}", "eig", lambda a: torch.linalg.eig(a).eigenvalues, {"a": triangular})
        yield Case(f"eigvals {dtype}", "eigvals", torch.linalg.eigvals, {"a": triangular})
    yield Case("unconverged batch", "convergence",
               lambda info: torch._linalg_check_errors(info, "linalg.eig", is_matrix=False),
               {"a": torch.tensor([0, 3], dtype=torch.int32)}, fails=True)
