# SPDX-License-Identifier: BSD-3-Clause

import torch
import itertools
from suites.cpu_ops import FLOATS, G, INF, INTS, LARGE, NAN, call, numbers, real, special, ties, views, whole


def reductions():
    shapes = [(1,), (7,), (33,), (40_003,), (500, 1), (1, 500), (90, 301), (4099, 3), (3, 20_003), (20_003, 3),
              (12, 17, 201), (5, 6, 7, 8)]  # fmt: skip
    for dtype, shape in itertools.product(FLOATS + [torch.int64, torch.int32], shapes):
        x = numbers(*shape, dtype=dtype)
        if x.numel() > 1000 and dtype.is_floating_point:
            x += 1  # The sum of many numbers around 0 has no digits left that could be compared.
        dims = [d for r in range(1, len(shape) + 1) for d in itertools.combinations(range(len(shape)), r)]
        layouts = [x] if len(shape) != 2 else list(itertools.islice(views(x), 3))
        for y in layouts:
            # With one thread, PyTorch adds the 60,000 numbers of a view with gaps in few partial sums. Its
            # result of 59826.098 is 5e-6 away from the exact 59826.426, ours of 59826.398 5e-7.
            wide = {"in_float64": True} if dtype == torch.float32 and y.numel() > 50_000 else {}
            for dim in dims:
                keep = len(dim) == 1
                yield call("sum.dim_IntList", wide, self=y, dim=dim, keepdim=keep)
                yield call("amax", self=y, dim=dim, keepdim=keep)
                yield call("amin", self=y, dim=dim, keepdim=keep)
                if dtype.is_floating_point:
                    yield call("mean.dim", wide, self=y, dim=dim, keepdim=keep)
                    yield call("var.correction", self=y, dim=dim, correction=1, keepdim=keep)
                    # PyTorch adds the powers one by one in the type of the input. For 40,000 numbers of
                    # `float32`, the error is larger than the tolerance.
                    exact = {"in_float64": True} if dtype == torch.float32 else {}
                    for order in [2, 1, 0, INF, -INF, 3, 0.5]:
                        yield call("linalg_vector_norm", exact, self=y, ord=order, dim=dim, keepdim=keep)
            for dim in range(len(shape)):
                yield call("max.dim", self=y, dim=dim)
                yield call("min.dim", self=y, dim=dim, keepdim=True)
                yield call("argmax", self=y, dim=dim)
                yield call("argmin", self=y, dim=dim, keepdim=True)
                if dtype in (torch.float32, torch.int64):
                    yield call("cumsum", self=y, dim=dim)
                yield call("prod.dim_int", self=torch.where(y.abs() > 1, y.sign(), 1), dim=dim)
                yield call("any.dim", self=y > 2, dim=dim)
                yield call("all.dim", self=y > -2, dim=dim)
            yield call("sum", wide, self=y)
            for name in ["max", "min", "argmax", "argmin"]:
                yield call(name, self=y)
            if dtype.is_floating_point:
                yield call("std.correction", self=y, dim=None, correction=0)
                yield call("cumprod", self=1 + (y - 1) / 1000, dim=-1)
    # The largest and smallest among special numbers and equal ones.
    for dtype in FLOATS:
        for x in [special(300, dtype), special(3000, dtype), ties(3000, dtype=dtype), ties(50, 90, dtype=dtype), ties(LARGE, dtype=dtype),
                  torch.full((2000,), -INF, dtype=dtype), torch.full((70, 70), INF, dtype=dtype)]:  # fmt: skip
            for name in ["argmax", "argmin", "max", "min"]:
                yield call(name, self=x)
                for dim in range(x.dim()):
                    yield call(name if name[0] == "a" else f"{name}.dim", self=x, dim=dim)
            y = x[~x.isnan()]
            for name in ["argmax", "argmin"]:
                yield call(name, self=y)
    # Sums that lose digits when they are added in one go.
    for dtype in FLOATS:
        x = torch.full((1_000_003,), 0.1, dtype=dtype)
        yield call("sum", self=x)
        yield call("mean", self=x)
        yield call("sum.dim_IntList", self=x[:1_000_000].view(250_000, 4), dim=[0])
        yield call("linalg_vector_norm", {"in_float64": True} if dtype == torch.float32 else {}, self=x)
        yield call("cumsum", self=x[:200_000], dim=0)
    for size in [5, 100, 40_003]:
        for dtype in [torch.uint8, torch.bool]:
            x = whole(size, dtype=dtype)
            for name in ["sum", "prod", "all", "any", "max", "min"]:
                yield call(name, self=x)
            yield call("all", self=torch.ones(size, dtype=dtype))
            yield call("any", self=torch.zeros(size, dtype=dtype))


def softmaxes():
    for dtype in FLOATS:
        for shape in [(1,), (10,), (5000,), (64, 10), (10, 64), (300, 257), (257, 300), (6, 7, 300), (300, 1), (1, 300)]:
            x, grad = real(*shape, dtype=dtype, scale=5.0), real(*shape, dtype=dtype)
            for dim in range(len(shape)):
                yield call("_softmax", self=x, dim=dim, half_to_float=False)
                yield call("_log_softmax", self=x, dim=dim, half_to_float=False)
                y = torch.softmax(x, dim)
                yield call("_softmax_backward_data", grad_output=grad, output=y, dim=dim, input_dtype=dtype)
                yield call("_log_softmax_backward_data", grad_output=grad, output=y.log(), dim=dim, input_dtype=dtype)
        x = torch.tensor([[1e4, -1e4, 0.0], [INF, 1.0, 2.0], [NAN, 1.0, 2.0], [-INF, 1.0, 2.0], [-INF, -INF, -INF]], dtype=dtype)
        for dim in range(2):
            yield call("_softmax", self=x, dim=dim, half_to_float=False)
            yield call("_log_softmax", self=x, dim=dim, half_to_float=False)
        out = torch.zeros(20, 30, dtype=dtype)[:, ::2]
        yield call("softmax.int_out", self=real(20, 15, dtype=dtype), dim=1, out=out)


def sorting():
    for dtype in FLOATS + INTS + [torch.bool]:
        for shape in [(1,), (2,), (40,), (3000,), (20_001,), (50, 61), (3000, 4)]:
            for x in [ties(*shape, dtype=dtype), numbers(*shape, dtype=dtype)]:
                for descending in [False, True]:
                    for dim in range(len(shape)):
                        yield call("sort.stable", self=x, stable=True, dim=dim, descending=descending)
                    yield call("sort", {"values_only": True}, self=x, dim=-1, descending=descending)
                if dtype == torch.bool:
                    continue
                for k, largest, dim in itertools.product([1, 3, shape[0] // 2, shape[0]], [True, False], range(len(shape))):
                    if k <= shape[dim] and k > 0:
                        yield call("topk", {"values_only": True}, self=x, k=k, dim=dim, largest=largest, sorted=True)
    for dtype in FLOATS:
        yield call("sort.stable", self=special(500, dtype), stable=True, dim=0, descending=False)
        yield call("sort.stable", self=special(5000, dtype), stable=True, dim=0, descending=True)
        yield call("topk", self=torch.randperm(5000, generator=G).to(dtype), k=100, dim=0, largest=True, sorted=True)
    x = torch.randperm(6000, generator=G).view(60, 100).t()
    yield call("sort.stable", self=x, stable=True, dim=0, descending=True)
    yield call("topk", self=x, k=7, dim=1, largest=False, sorted=True)


def reduced_sums():
    for dtype in (torch.float16, torch.bfloat16):
        million = torch.full((1_000_003,), 2**-10, dtype=dtype)
        yield call("sum", self=million)
        yield call("cumsum", self=million, dim=0)
        for x in (torch.arange(17 * 33).reshape(17, 33) % 7, torch.ones(3, 5)):
            for a in (x.to(dtype), x.to(dtype).t()):
                for dim in (0, 1):
                    for name in ("sum.dim_IntList", "mean.dim", "amax", "amin"):
                        yield call(name, self=a, dim=[dim], keepdim=False)
                    for name in ("cumsum", "cumprod", "argmax", "argmin"):
                        yield call(name, self=a, dim=dim)
