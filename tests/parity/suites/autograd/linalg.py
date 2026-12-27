# SPDX-License-Identifier: BSD-3-Clause

import torch

from suites.aten_ops import T, V, call


def tensor(x):
    return T(x.shape, str(x.dtype).removeprefix("torch."), value=x.flatten().tolist())


def linear_algebra():
    a = torch.tensor([[4., 1.], [1., 3.]], dtype=torch.float64)
    b = torch.tensor([[1., -2.], [0.5, 3.]], dtype=torch.float64)
    x, y = tensor(a), tensor(b)
    v, w = V([1, 2, -1], "float64"), V([2, -1, 3], "float64")
    yield call("vdot", self=v, other=w)
    yield call("linalg_cross", self=v, other=w, dim=0)
    yield call("trace", self=y)
    for suffix in ("", "_"):
        yield call("addr" + suffix, self=T([3, 3], "float64"), vec1=v, vec2=w, alpha=0.5, beta=-1)
        yield call("addbmm" + suffix, self=x, batch1=tensor(torch.stack([a, b])),
                   batch2=tensor(torch.stack([b, a])), alpha=-0.5, beta=2)
    # Each row must occupy a multiple of 16 bytes.
    yield call("_grouped_mm", self=T([2, 4, 4]), mat2=T([2, 4, 4]))

    for op in ("_linalg_det", "_linalg_slogdet", "linalg_inv_ex", "linalg_lu", "linalg_lu_factor_ex"):
        yield call(op, A=x)
    yield call("_linalg_solve_ex", A=x, B=y)
    yield call("linalg_lstsq", self=x, b=y, driver="gelsd")
    yield call("linalg_pinv.atol_rtol_tensor", self=y)
    yield call("linalg_matrix_exp", self=y)
    lu, pivots = map(tensor, torch.linalg.lu_factor(a))
    yield call("lu_unpack", LU_data=lu, LU_pivots=pivots)
    yield call("linalg_lu_solve", LU=lu, pivots=pivots, B=y)

    lower = tensor(torch.linalg.cholesky(a))
    yield call("cholesky", self=x)
    yield call("linalg_cholesky_ex", self=x)
    yield call("cholesky_inverse", self=lower)
    yield call("cholesky_solve", self=y, input2=lower)
    yield call("triangular_solve", self=y, A=lower, upper=False)
    yield call("linalg_solve_triangular", self=lower, B=y, upper=False)

    # Distinct diagonal entries give unambiguous ordering and coordinate vectors.
    diagonal = V([[2, 0], [0, 4]], "float64")
    yield call("_linalg_eigh", A=diagonal)
    yield call("linalg_eig", self=diagonal)
    yield call("_linalg_svd", A=V([[4, 0], [0, 2]], "float64"))
    yield call("linalg_qr", A=y)
    yield call("geqrf", self=y)
    reflectors, tau = map(tensor, torch.geqrf(b))
    yield call("linalg_householder_product", input=reflectors, tau=tau)
    yield call("ormqr", self=reflectors, input2=tau, input3=x)


def distances():
    a = torch.tensor([[1., 2.], [3., -1.], [-2., 0.]], dtype=torch.float64)
    b = torch.tensor([[0., 1.], [2., 3.]], dtype=torch.float64)
    x, y = tensor(a), tensor(b)
    yield call("_euclidean_dist", x1=x, x2=y)
    yield call("_cdist_forward", x1=x, x2=y, p=2, compute_mode=2)
    yield call("_pdist_forward", self=x, p=2)
    # These backward operators and geqrf raise on differentiation in PyTorch.
    cd, pd = torch.cdist(a, b), torch.pdist(a)
    yield call("_cdist_backward", grad=T(cd.shape, "float64"), x1=x, x2=y, p=2, cdist=tensor(cd))
    yield call("_pdist_backward", grad=T(pd.shape, "float64"), self=x, p=2, pdist=tensor(pd))
