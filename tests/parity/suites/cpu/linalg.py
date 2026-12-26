# SPDX-License-Identifier: BSD-3-Clause

import torch
import itertools
from suites.cpu_ops import FLOATS, call, numbers, views


def matrices():
    for dtype in FLOATS + [torch.int64, torch.uint8]:
        a, b = numbers(70, 41, dtype=dtype), numbers(41, 83, dtype=dtype)
        for x, y in itertools.product(itertools.islice(views(a), 5), itertools.islice(views(b), 5)):
            yield call("mm", self=x, mat2=y)
        c = numbers(70, 83, dtype=dtype)
        rows = [c[0], c.t().contiguous()[:, 0]]
        for self_ in [c, c[:1], c[:, :1], c.t().contiguous().t(), *rows]:
            yield call("addmm", self=self_, mat1=a, mat2=b, beta=2, alpha=3)
        yield call("addmm", self=c, mat1=a, mat2=b, beta=0, alpha=1)
        yield call("addmm_", self=c.t().contiguous().t(), mat1=a, mat2=b, beta=1, alpha=1)
        square = numbers(30, 30, dtype=dtype)
        yield call("addmm_", self=square.clone(), mat1=square, mat2=square.t())
        yield call("mm.out", self=a, mat2=b, out=torch.zeros(70, 166, dtype=dtype)[:, ::2])
        yield call("mv", self=a, vec=b[:, 0])
        yield call("mv", self=b.t(), vec=a[0])
        yield call("addmv", self=c[:, 0], mat=a, vec=b[:, 3], beta=2, alpha=-1 if dtype != torch.uint8 else 1)
        yield call("dot", self=b[:, 1], tensor=a[3])
        yield call("dot", self=numbers(9001, dtype=dtype), tensor=numbers(9001, dtype=dtype))
        x, y = numbers(6, 20, 9, dtype=dtype), numbers(6, 9, 13, dtype=dtype)
        yield call("bmm", self=x, mat2=y)
        yield call("bmm", self=x, mat2=y[:1].expand(6, 9, 13))
        yield call("bmm", self=x.permute(2, 0, 1), mat2=numbers(9, 20, 5, dtype=dtype))
        yield call("baddbmm", self=numbers(20, 13, dtype=dtype), batch1=x, batch2=y, beta=3, alpha=2)
    # Without an inner dimension, only `beta * self` is left, also for types that have no products.
    for dtype in [*FLOATS, torch.int64, torch.uint8, torch.bool]:
        a, b = torch.zeros(3, 0, dtype=dtype), torch.zeros(0, 4, dtype=dtype)
        c = torch.arange(12).view(3, 4).to(dtype)
        yield call("mm", self=a, mat2=b)
        yield call("mm", self=b, mat2=torch.zeros(4, 2, dtype=dtype))
        yield call("mv", self=a, vec=b[:, 0])
        yield call("bmm", self=a[None], mat2=b[None])
        for beta in [0, 1, 3, 0.5, True]:
            yield call("addmm", self=c, mat1=a, mat2=b, beta=beta)
            yield call("addmm", self=c[0], mat1=a, mat2=b, beta=beta)
            yield call("baddbmm", self=c, batch1=a[None], batch2=b[None], beta=beta)
            yield call("addmv", self=c[:, 0], mat=a, vec=b[:, 0], beta=beta)
    a, b = torch.zeros(3, 0), torch.zeros(0, 4, dtype=torch.float64)
    yield call("bmm", self=a[None], mat2=b[None])
    yield call("mm", self=a, mat2=b)
    yield call("mm", self=a.t(), mat2=torch.zeros(3, 4, dtype=torch.float64))
    for name, more in [("mm", {"mat2": torch.ones(2, 2, dtype=torch.bool)}), ("mv", {"vec": torch.ones(2, dtype=torch.bool)})]:
        yield call(name, self=torch.ones(2, 2, dtype=torch.bool), **more)


# Batch, channels in and out, groups, kernel, image and the other settings. The sizes lie around the panels
# of the matrix product, which have up to 64 lanes, and around its blocks of 1024 values.
