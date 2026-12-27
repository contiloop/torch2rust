# SPDX-License-Identifier: BSD-3-Clause

import itertools
from suites.aten_ops import COMPUTED, R, T, any_layout, call, out_for


def matrices():
    sizes = [0, 1, 2, 3]
    for _ in range(80):
        n, m, p, b = (R.choice(sizes) for _ in range(4))
        m2 = m if R.random() < 0.85 else m + 1
        kind = R.choice(COMPUTED)
        other = kind if R.random() < 0.85 else R.choice(COMPUTED)
        A, B = T([n, m], kind, any_layout()), T([m2, p], other, any_layout())
        bias = T(R.choice([[n, p], [1, p], [n, 1], [], [p], [n + 1, p]]), kind)
        yield call("mm", self=A, mat2=B)
        yield call("mm.out", self=A, mat2=B, out=out_for([n, p], [kind]))
        yield call("addmm", self=bias, mat1=A, mat2=B)
        yield call("addmm_", self=T([n, p], kind), mat1=A, mat2=B, beta=0.5)
        batches = b if R.random() < 0.9 else b + 1
        X, Y = T([b, n, m], kind, any_layout()), T([batches, m2, p], other, any_layout())
        yield call("bmm", self=X, mat2=Y)
        yield call("baddbmm", self=T(R.choice([[b, n, p], [n, p], [1], [b, n + 1, p]]), kind), batch1=X, batch2=Y)
        yield call("addmv", self=T(R.choice([[n], [1], [], [n + 1]]), kind), mat=A, vec=T([m2], other))
        yield call("mv", self=A, vec=T([m2], other))
        yield call("dot", self=T([m], kind), tensor=T([m2], other))
        yield call("outer", self=T([n], kind), vec2=T(R.choice([[m], [m, 1]]), other))
        yield call("mm", self=X, mat2=B)
    shapes = [[], [3], [2, 3], [3, 2], [4, 3], [5, 2, 3], [5, 3, 2], [1, 3, 4], [5, 1, 3, 2], [4, 1, 2, 3], [0, 2, 3], [2, 0]]
    for a, b in itertools.product(shapes, shapes):
        yield call("matmul", self=T(a, layout=any_layout()), other=T(b, layout=any_layout()))
        yield call("matmul.out", self=T(a), other=T(b), out=T([0]))
    for _ in range(60):
        lead, i, o = R.choice([[], [2], [2, 5], [0], [3, 0, 2]]), R.choice([1, 3]), R.choice([1, 4])
        bias = R.choice([None, T([o]), T([o]), T([1, o]), T([1])])
        weight = R.choice([T([o, i]), T([o, i], layout="permuted"), T([i]), T([o, i + 1])])
        yield call("linear", input=T([*lead, i], layout=any_layout()), weight=weight, bias=bias)
        yield call("linear.out", input=T([*lead, i]), weight=T([o, i]), bias=bias, out=T([0]))

    yield from matmul_backward()
    for dtype in ("float32", "float64"):
        for lead in ([], [2, 3], [0]):
            yield call("bilinear", "cpu", input1=T([*lead, 3], dtype), input2=T([*lead, 4], dtype),
                       weight=T([2, 3, 4], dtype), bias=T([2], dtype))
        for dim in (0, 1, 2, 3):
            yield call("_trilinear", "cpu", i1=T([5, 3], dtype), i2=T([2, 3, 4], dtype),
                       i3=T([5, 4], dtype), expand1=[1, 3], expand2=[0], expand3=[1, 2],
                       sumdim=[2, 3], unroll_dim=dim)

    # Dense linear_backward is registered only on MPS. CPU linear uses the
    # autograd graph of its constituent operations.
    yield call("linear_backward", "cpu", self=T([2, 3]), grad_output=T([2, 4]),
               weight=T([4, 3]), output_mask=[True, True, True])


EQUATIONS = [
    ("ij,jk->ik", [[2, 3], [3, 4]]), ("ij,jk", [[2, 3], [3, 4]]), ("ii->i", [[3, 3]]), ("ii", [[3, 3]]),
    ("ij->ji", [[2, 3]]), ("ij->", [[2, 3]]), ("i,j->ij", [[2], [3]]), ("i,i->", [[3], [3]]),
    ("bij,bjk->bik", [[5, 2, 3], [5, 3, 4]]), ("...ij,...jk->...ik", [[5, 2, 3], [1, 3, 4]]),
    ("...ij->...ji", [[2, 3, 4]]), ("bhqd,bhkd->bhqk", [[2, 3, 4, 5], [2, 3, 6, 5]]),
    ("ij,j->i", [[2, 3], [3]]), ("ab,bc,cd->ad", [[2, 3], [3, 4], [4, 5]]), ("i...->...", [[2, 3, 4]]),
    ("ijk,ilm,njm,nlk,abc->", [[2, 3, 4], [2, 5, 6], [7, 3, 6], [7, 5, 4], [2, 1, 2]]),
    (" i j , j k -> i k ", [[2, 3], [3, 4]]), ("ij,jk->ik", [[2, 3], [1, 4]]), ("Aa,aB", [[2, 3], [3, 4]]),
    ("ij,jk->ik", [[2, 3], [4, 5]]), ("ij,jk->iz", [[2, 3], [3, 5]]), ("ij->ii", [[2, 3]]), ("i1", [[2, 3]]),
    ("i..j", [[2, 3]]), ("ij,jk", [[2, 3]]), ("ij", [[2, 3], [2, 3]]), ("ijk", [[2, 3]]), ("ii", [[2, 3]]),
    ("...i...", [[2, 3]]), ("i,j,k->kji", [[2], [3], [4]]), ("b...,b...->b...", [[2, 3], [2, 3]]),
]  # fmt: skip


def einsums():
    for device in ["meta", "cpu"]:
        for equation, sizes in EQUATIONS:
            yield call("einsum", device, equation=equation, tensors=[T(s, "float64") for s in sizes])
        path = [T([2, 3], "float64"), T([3, 4], "float64"), T([4, 5], "float64")]
        for order in [[0, 1, 0, 1], [1, 2, 0, 1], [0, 1], [0, 0, 0, 1], [0, 5, 0, 1]]:
            yield call("einsum", device, equation="ab,bc,cd->ad", tensors=path, path=order)




def ger():
    yield call("ger", self=T([3]), vec2=T([2]))


def linear_algebra():
    """Pair functional calls with each matching out schema using fully sized, disjoint storage."""
    import torch
    from suites.aten_ops import convert

    def tensor(x):
        return T(x.shape, str(x.dtype).removeprefix("torch."), value=x.flatten().tolist())

    def paired(name, **args):
        base, _, overload = name.partition(".")
        packet = getattr(torch.ops.aten, base)
        fn = getattr(packet, overload or "default")
        yield call(name, "cpu", **args)
        signature = [(a.name, str(a.type)) for a in fn._schema.arguments]
        for variant in packet.overloads():
            schema = getattr(packet, variant)._schema
            outputs = [a.name for a in schema.arguments if a.is_out]
            if not outputs or [(a.name, str(a.type)) for a in schema.arguments if not a.is_out] != signature:
                continue
            result = fn(**{k: convert(v, "cpu") for k, v in args.items()})
            results = result if isinstance(result, tuple) else (result,)
            buffers = {k: T(t.shape, str(t.dtype).removeprefix("torch.")) for k, t in zip(outputs, results, strict=True)}
            yield call(f"{base}.{variant}", "cpu", **args, **buffers)

    for dtype in [torch.float64, torch.float32]:
        a = torch.tensor([[5., 1., -1.], [1., 4., 1.], [-1., 1., 3.]], dtype=dtype)
        b = torch.tensor([[2., -1.], [0.5, 3.], [-1., 2.]], dtype=dtype)
        x, y = tensor(a), tensor(b)
        v, w = tensor(a[0]), tensor(a[1])
        batch = tensor(torch.stack([a, a + torch.eye(3, dtype=dtype)]))
        rhs = tensor(torch.stack([b, b.flip(0)]))
        for name, args in [
            ("addr", dict(self=x, vec1=v, vec2=w, alpha=0.5, beta=-1)),
            ("addbmm", dict(self=y, batch1=batch, batch2=rhs, alpha=-0.5, beta=2)),
        ]:
            yield from paired(name, **args)
            yield call(name + "_", "cpu", **args)
        for name in ["cross", "linalg_cross"]:
            yield from paired(name, self=x, other=tensor(a.flip(0)), dim=1)
        yield from paired("vdot", self=v, other=w)
        yield from paired("inner", self=x, other=w)
        yield from paired("kron", self=y, other=w)
        yield from paired("tensordot", self=x, other=y, dims_self=[1], dims_other=[0])
        yield from paired("chain_matmul", matrices=[x, x, y])
        yield from paired("linalg_multi_dot", tensors=[x, x, y])
        yield from paired("linalg_matmul", self=batch, other=y)
        yield from paired("linalg_vecdot", x=x, y=w, dim=-1)
        yield from paired("linalg_vander", x=v, N=4)
        yield from paired("matrix_H", self=y)
        yield from paired("linalg_diagonal", A=batch, offset=1)
        yield call("trace", "cpu", self=x)
        yield from paired("cdist", x1=x, x2=tensor(b.T), p=2.)
        yield from paired("pdist", self=y, p=1.)
        yield from paired("pairwise_distance", x1=x, x2=w, p=2., keepdim=True)

        for name in ["matrix_exp", "linalg_matrix_exp"]:
            yield call(name, "cpu", self=tensor(a / 8))
            # Different scaling counts exercise the gather after repeated squaring.
            yield call(name, "cpu", self=tensor(torch.stack([a / 16, -a])))
        for name in ["matrix_power", "linalg_matrix_power"]:
            yield from paired(name, self=batch, n=-2)
        for name in ["det", "slogdet", "logdet", "inverse", "cholesky", "linalg_cholesky", "linalg_cholesky_ex",
                     "linalg_ldl_factor", "linalg_ldl_factor_ex", "linalg_eigh", "linalg_eigvalsh"]:
            yield from paired(name, self=batch)
        for name in ["linalg_det", "linalg_slogdet", "linalg_inv", "linalg_inv_ex", "linalg_svdvals"]:
            yield from paired(name, A=batch)
        for name in ["linalg_eig", "linalg_eigvals"]:
            yield from paired(name, self=tensor(a.triu()))
        lower = tensor(torch.linalg.cholesky(a))
        yield from paired("cholesky_inverse", self=lower)
        yield from paired("cholesky_solve", self=y, input2=lower)
        yield from paired("triangular_solve", self=y, A=lower, upper=False)
        yield from paired("linalg_solve_triangular", self=lower, B=y, upper=False)
        for name in ["linalg_solve", "linalg_solve_ex"]:
            yield from paired(name, A=batch, B=rhs)
        yield from paired("linalg_lstsq", self=y, b=x, driver="gelsd")
        yield from paired("linalg_tensorinv", self=tensor(a.reshape(1, 3, 3, 1)), ind=2)
        yield from paired("linalg_tensorsolve", self=x, other=v)

        pivoted = a.flip(0)
        for name in ["linalg_lu", "linalg_lu_factor", "linalg_lu_factor_ex"]:
            yield from paired(name, A=tensor(pivoted))
        lu, pivots = map(tensor, torch.linalg.lu_factor(pivoted))
        yield from paired("lu_unpack", LU_data=lu, LU_pivots=pivots)
        yield from paired("lu_solve", self=y, LU_data=lu, LU_pivots=pivots)
        yield from paired("linalg_lu_solve", LU=lu, pivots=pivots, B=y)
        ld, pivots = map(tensor, torch.linalg.ldl_factor(a))
        yield from paired("linalg_ldl_solve", LD=ld, pivots=pivots, B=y)
        reflectors, tau = map(tensor, torch.geqrf(b))
        yield from paired("geqrf", self=y)
        yield from paired("orgqr", self=reflectors, input2=tau)
        yield from paired("ormqr", self=reflectors, input2=tau, input3=x, transpose=True)
        yield from paired("linalg_householder_product", input=reflectors, tau=tau)
        yield from paired("qr", self=y)
        yield from paired("linalg_qr", A=y)
        yield from paired("svd", self=y)
        yield from paired("linalg_svd", A=y, full_matrices=False)

        yield from paired("nuclear_norm", self=y)
        yield from paired("nuclear_norm.dim", self=batch, dim=[1, 2], keepdim=True)
        yield from paired("linalg_norm", self=y, ord=2, dim=[0])
        yield from paired("linalg_norm.ord_str", self=batch, ord="fro", dim=[1, 2])
        yield from paired("linalg_matrix_norm", self=batch, ord=1)
        yield from paired("linalg_matrix_norm.str_ord", self=batch, ord="fro")
        yield from paired("linalg_cond", self=batch, p=2)
        yield from paired("linalg_cond.p_str", self=batch, p="fro")
        yield from paired("pinverse", self=y, rcond=1e-5)
        # Include a rectangular rank-deficient matrix as well as the full-rank solve.
        deficient = tensor(torch.stack([a[0], 2 * a[0]]))
        yield from paired("linalg_matrix_rank", self=deficient, tol=1e-5)
        yield from paired("linalg_pinv", self=deficient, rcond=1e-5)
        tol = tensor(torch.tensor(1e-5, dtype=dtype))
        for arg, suffix in [(1e-5, "float"), (tol, "tensor")]:
            yield from paired(f"linalg_pinv.atol_rtol_{suffix}", self=y, atol=arg, rtol=arg)
            key = "input" if suffix == "tensor" else "self"
            yield from paired(f"linalg_matrix_rank.atol_rtol_{suffix}", **{key: y}, atol=arg, rtol=arg)
        yield from paired("linalg_pinv", self=y, rcond=1e-5)
        yield from paired("linalg_pinv.rcond_tensor", self=y, rcond=tol)
        yield from paired("linalg_matrix_rank", self=y, tol=1e-5)
        yield from paired("linalg_matrix_rank.tol_tensor", input=y, tol=tol)


def matmul_backward():
    # Unlike ordinary matmul's autograd path, this ATen entry has only nested kernels.
    for left, right in itertools.product((False, True), repeat=2):
        yield call("matmul_backward", "cpu", grad=T([2, 4]), self=T([2, 3]),
                   other=T([3, 4]), mask=[left, right])
