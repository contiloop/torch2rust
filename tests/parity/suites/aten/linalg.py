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
