# SPDX-License-Identifier: BSD-3-Clause
"""Public decompositions, solves and their error paths on CPU."""

import platform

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


def rounded_cholesky_pivot(a):
    """Check the MKL exception to the exact zero pivot, keeping its measured factor."""
    result = torch.linalg.cholesky_ex(a)
    if result.info[1].item() != 0:
        return False
    # For this block det = 1*1 - 1*1 = 0 exactly. The Cholesky and LU
    # updates both subtract 1*1 from 1. A positive last diagonal of L
    # certifies that POTRF instead factored a nearby positive-definite matrix.
    assert torch.backends.mkl.is_available()
    assert torch.equal(a[1], torch.ones_like(a[1]))
    assert result.L[1, 1, 1].real.item() > 0
    torch.testing.assert_close(result.L @ result.L.mH, a)
    torch.testing.assert_close(torch.linalg.cholesky(a), result.L)
    assert torch.linalg.lu_factor_ex(a).info[1].item() != 0
    return True


def rank_one_spectrum(a):
    try:
        values = torch.linalg.eig(a).eigenvalues
    except torch.linalg.LinAlgError as error:
        # PyTorch 2.12.1 on Linux x86_64 can exhaust the general QR iteration
        # on this input. J = u u^T with u all ones: J u = 70 u and J x = 0
        # on the 69-dimensional orthogonal complement. J is real symmetric,
        # so the independent symmetric solver measures the same spectrum.
        if not (
            platform.system() == "Linux" and platform.machine() == "x86_64"
            and a.device.type == "cpu" and a.dtype == torch.float64
            and a.shape == (70, 70) and torch.equal(a, torch.ones_like(a))
            and str(error) == (
                "torch.linalg.eig: The algorithm failed to converge because the input matrix "
                "is ill-conditioned or has too many repeated eigenvalues (error code: 33)."
            )
        ):
            raise
        values = torch.linalg.eigvalsh(a)
        torch.testing.assert_close(values[-1], a.trace())
        torch.testing.assert_close(values[:-1], torch.zeros_like(values[:-1]))
    return values.abs().sort().values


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
            rounded = op == "cholesky" and rounded_cholesky_pivot(singular)
            metadata = {"rounded_pivot": rounded}
            yield Case(f"singular {op} {dtype}", op, getattr(torch.linalg, op), inputs, metadata,
                       fails=not rounded)
            info = getattr(torch.linalg, op + "_ex")
            # Preserve the observed POTRF info. Only for a verified rounded pivot,
            # also record the exact zero pivot measured by LU on the same input.
            yield Case(f"info {op} {dtype}", op + "_ex",
                       lambda *args, fn=info, extra=rounded: (
                           (fn(*args).info, torch.linalg.lu_factor_ex(args[0]).info) if extra else fn(*args).info
                       ), inputs, metadata)
        indefinite = singular.clone()
        indefinite[1, 1, 1] = -1
        yield Case(f"indefinite cholesky {dtype}", "cholesky", torch.linalg.cholesky,
                   {"a": indefinite}, fails=True)
        yield Case(f"indefinite info {dtype}", "cholesky_ex",
                   lambda a: torch.linalg.cholesky_ex(a).info, {"a": indefinite})
        yield Case(f"rank one {dtype}", "rank_one", rank_one_spectrum,
                   {"a": torch.ones(70, 70, dtype=dtype)})
        # The order is fixed for triangular matrices. Include a defective repeated root and zeros.
        triangular = torch.tensor([[[z, 2], [0, z]], [[0, 0], [0, 0]]], dtype=dtype)
        yield Case(f"eig {dtype}", "eig", lambda a: torch.linalg.eig(a).eigenvalues, {"a": triangular})
        yield Case(f"eigvals {dtype}", "eigvals", torch.linalg.eigvals, {"a": triangular})
    yield Case("unconverged batch", "convergence",
               lambda info: torch._linalg_check_errors(info, "linalg.eig", is_matrix=False),
               {"a": torch.tensor([0, 3], dtype=torch.int32)}, fails=True)
