# SPDX-License-Identifier: BSD-3-Clause

import torch
import itertools
from suites.cpu_ops import ALL, FLOATS, G, INTS, LARGE, call, numbers, real, special, views, whole


def indexing():
    for dtype in [torch.float32, torch.int64, torch.uint8, torch.bool, torch.float16]:
        make = lambda *size, d=dtype: numbers(*size, dtype=torch.float32 if d == torch.float16 else d).to(d)
        x = make(90, 301)
        for y in itertools.islice(views(x), 3):
            for dim in range(2):
                length = y.shape[dim]
                index = whole(length + 13, low=0, high=length)
                for i in [index, index.to(torch.int32), index[::2], index[:0]]:
                    yield call("index_select", self=y, dim=dim, index=i)
                full = whole(*(77 if d != dim else 130 for d in range(2)), low=0, high=length)
                for i in [full, full.t().contiguous().t()]:
                    yield call("gather", self=y, dim=dim, index=i)
                if dtype == torch.float16:
                    continue
                source = make(*(90 if dim == 1 else 103, 301 if dim == 0 else 314))
                yield call("index_add", self=y, dim=dim, index=index, source=source, alpha=1)
                yield call("scatter_add_", self=y, dim=dim, index=full, src=make(140, 140))
                yield call("scatter_.value", self=y, dim=dim, index=full, value=1)
                unique = torch.stack([torch.randperm(length, generator=G)[:60] for _ in range(80)], 1 - dim)
                yield call("scatter_.src", self=y, dim=dim, index=unique, src=make(90, 90))
            rows, columns = whole(500, low=-90, high=90), whole(500, low=-301, high=301)
            for indices in [[rows], [None, columns], [rows, columns], [rows.view(50, 10)], [rows[:20, None], columns[:9]]]:
                yield call("index.Tensor", self=y, indices=indices)
            yield call("index_put_", self=y, indices=[whole(40, low=0, high=90).unique()], values=make(1), accumulate=False)
            if dtype != torch.float16:
                yield call("index_put_", self=y, indices=[rows, columns], values=make(500), accumulate=True)
            yield call("flip", self=y, dims=[0])
            yield call("flip", self=y, dims=[1])
            yield call("flip", self=y, dims=[0, 1])
            yield call("roll", self=y, shifts=[5, -7], dims=[0, 1])
            for diagonal in [0, 3, -4, 1000, -1000]:
                yield call("tril", self=y, diagonal=diagonal)
                yield call("triu", self=y, diagonal=diagonal)
        yield call("tril_", self=make(5, 60, 70), diagonal=1)
        yield call("nonzero", self=whole(40, 50, 6, low=0, high=3).to(dtype))
        yield call("nonzero", self=whole(LARGE, low=0, high=3).to(dtype))
        parts = [make(30, n, 40) for n in (1, 7, 0, 90)]
        yield call("cat", tensors=parts, dim=1)
        yield call("cat", tensors=[p.transpose(0, 1) for p in parts], dim=0)
        yield call("cat", tensors=[p.permute(2, 1, 0) for p in parts], dim=1)
        yield call("cat", tensors=[make(30, 40, 9)] * 25, dim=2)
        yield call("stack", tensors=[make(300, 7)] * 9, dim=1)
    x = real(30, 40)
    yield call("cat", tensors=[x, whole(30, 5), x.double()], dim=1)
    # Places that do not exist.
    for op, more in [("index_select", {"index": torch.tensor([0, 30])}), ("index_select", {"index": torch.tensor([-1])}),
                     ("gather", {"index": torch.full((3, 3), 30)}), ("scatter_.value", {"index": torch.full((3, 3), -1), "value": 1})]:  # fmt: skip
        yield call(op, self=x, dim=0, **more)
    yield call("index.Tensor", self=x, indices=[torch.tensor([3, -31])])


def copies():
    # Only the one-element shortcut accepts finite overflow in reduced precision.
    for dtype in (torch.float16, torch.bfloat16):
        for size in (1, 2, 100):
            for value in (1e39, float("inf"), 2**40):
                yield call("fill_.Scalar", self=torch.zeros(size, dtype=dtype), value=value)
    stored = ALL + [torch.float16, torch.bfloat16]
    for source, target in itertools.product(stored, stored):
        for size in [1, 9, 130, 40_003]:
            x = numbers(size, dtype=torch.float32 if source.is_floating_point else source)
            # Negative numbers have no defined place in `uint8`, and large ones none in `float16`.
            x = x.abs() if target == torch.uint8 and source.is_floating_point else x
            x = x * 50 if source.is_floating_point and target != torch.bool else x
            yield call("to.dtype", self=x.to(source), dtype=target)
    # What does not fit saturates on a Mac, and NaN becomes 0. From `float64` to `int32`, PyTorch does
    # that only for the elements that are left after the last whole vector, and lets the others wrap.
    for dtype, target in [(torch.float32, torch.int32), (torch.float32, torch.int64), (torch.float64, torch.int64)]:
        yield call("to.dtype", {"only_on_mac": True}, self=special(300, dtype), dtype=target)
    for dtype in [torch.float32, torch.float64, torch.uint8, torch.float16]:
        for n, m in [(3, 5), (16, 16), (17, 33), (300, 257)]:
            x = numbers(n, m, dtype=torch.float32 if dtype == torch.float16 else dtype).to(dtype)
            for view in views(x):
                yield call("clone", self=view, memory_format=None)
                yield call("copy_", self=torch.zeros(n, m, dtype=dtype), src=view)
                yield call("copy_", self=torch.zeros(m, n, dtype=dtype), src=view.t())
                yield call("copy_", self=torch.zeros(n, 2 * m, dtype=dtype)[:, 1::2], src=view)
        x = numbers(5, 40, 50, dtype=torch.float32 if dtype == torch.float16 else dtype).to(dtype)
        for order in itertools.permutations(range(3)):
            y = x.permute(order)
            yield call("copy_", self=torch.zeros(y.shape, dtype=dtype), src=y)
        yield call("copy_", self=torch.zeros(300, 200, dtype=dtype), src=x[0, 0, :1])
        yield call("fill_.Scalar", self=torch.zeros(70, 90, dtype=dtype)[:, ::2], value=3)
        yield call("fill_.Scalar", self=torch.zeros(LARGE, dtype=dtype), value=3)
    x = real(400, 400)
    yield call("copy_", self=x[1:], src=x[:-1])
    yield call("copy_", self=x, src=x.t())
    for dtype in FLOATS + INTS:
        yield call("arange.start_step", start=3, end=40_003, step=2, dtype=dtype) if dtype != torch.uint8 else call("arange.start_step", start=3, end=250, step=2, dtype=dtype)
        yield call("linspace", start=-3, end=100, steps=1001, dtype=dtype) if dtype != torch.uint8 else call("linspace", start=3, end=250, steps=1001, dtype=dtype)
    yield call("arange.start_step", start=0.1, end=5000, step=0.3, dtype=torch.float32)
    yield call("eye.m", n=50, m=70)


def overlapping_outputs():
    # Every output exceeds the parallel threshold. Read PyTorch's serial result,
    # since its writes to repeated indices have no specified order in parallel.
    rows, cols = 257, 129
    x = torch.ones(rows, cols)
    index = torch.zeros_like(x, dtype=torch.long)
    repeated = torch.zeros(rows, dtype=torch.long)
    for out in (torch.zeros(1).expand_as(x), torch.zeros(rows + cols).as_strided(x.shape, (1, 1))):
        yield call("fill_.Scalar", self=out, value=3)
        yield call("zero_", self=out)
        yield call("copy_", self=out, src=x)
        yield call("masked_fill_.Scalar", self=out, mask=x.bool(), value=2)
        yield call("threshold_backward.grad_input", grad_output=x, self=x, threshold=0, grad_input=out)
        yield call("index.Tensor_out", self=x, indices=[repeated], out=out)
        yield call("index_select.out", self=x, dim=0, index=repeated, out=out)
        yield call("gather.out", self=x, dim=0, index=index, out=out)
        yield call("scatter_.src", self=out, dim=0, index=index, src=x)
        yield call("scatter_add_", self=out, dim=0, index=index, src=x)
        yield call("index_add_", self=out, dim=0, index=repeated, source=x, alpha=1)
        for accumulate in (False, True):
            yield call("index_put_", self=out, indices=[repeated], values=x, accumulate=accumulate)
        yield call("cumsum.out", self=x, dim=1, out=out)
        yield call("sum.IntList_out", self=torch.zeros(rows, cols, 2), dim=[2], out=out)
        yield call("flip", self=out, dims=[0, 1])
        yield call("tril.out", self=torch.zeros_like(x), diagonal=0, out=out)
        yield call("triu.out", self=torch.zeros_like(x), diagonal=0, out=out)
        yield call("sort.values_stable", self=x, stable=True, dim=1, descending=False, values=out, indices=torch.empty_like(index))
        # PyTorch 2.12.1's private _softmax.out writes a contiguous buffer
        # through this strided view and segfaults. Its public wrapper uses a temporary.
        yield call("softmax.int_out", self=x, dim=1, dtype=None, out=out)
        yield call("mm.out", self=torch.ones(rows, 4), mat2=torch.ones(4, cols), out=out)


def integer_types():
    # Keep this independent of G so existing families retain their inputs.
    signed = (torch.int8, torch.int16, torch.int32, torch.int64)
    unsigned = (torch.uint8, torch.uint16, torch.uint32, torch.uint64)
    for dtype in (*signed, *unsigned):
        info = torch.iinfo(dtype)
        edge = torch.tensor([info.min, info.max, 0, 1], dtype=dtype)
        yield call("sort.stable", self=edge, stable=True, dim=0, descending=False)
        for target in (*signed, *unsigned, torch.bool, torch.float16, torch.bfloat16, *FLOATS):
            yield call("to.dtype", self=edge, dtype=target)
        for n in (3, 131):
            a = torch.arange(n * 2) % 7
            a[0] = 10  # A unique maximum makes the index of topk defined.
            a = a.to(dtype)
            for x in (a[:n], a[::2]):
                y = torch.ones_like(x)
                index = torch.arange(n) % 3
                for name in ("add", "sub", "mul", "eq", "ne", "lt", "gt", "div"):
                    yield call(name + ".Tensor", self=x, other=y)
                for name in ("abs", "neg", "sign", "logical_not", "nonzero", "sum", "prod", "max", "min"):
                    yield call(name, self=x)
                yield call("cumsum", self=x, dim=0)
                yield call("where.self", condition=x.bool(), self=x, other=y)
                yield call("index_select", self=x, dim=0, index=index)
                yield call("gather", self=x, dim=0, index=index)
                yield call("index.Tensor", self=x, indices=[index])
                yield call("index_put_", self=x, indices=[index], values=y, accumulate=False)
                yield call("scatter_.src", self=x, dim=0, index=index, src=y)
                yield call("scatter_add_", self=x, dim=0, index=index, src=y)
                yield call("masked_fill_.Scalar", self=x, mask=x.bool(), value=2)
                yield call("topk", self=x, k=1, dim=0, largest=True, sorted=True)
                yield call("mm", self=x[:, None], mat2=y[None, :3])
