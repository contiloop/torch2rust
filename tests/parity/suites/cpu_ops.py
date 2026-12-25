# SPDX-License-Identifier: BSD-3-Clause
"""Calls of operators that need more than a few elements to go wrong.

``aten_ops`` has thousands of small calls. These here have lengths around the size of vectors, of the
buffers in loops and of the parts that threads get, special numbers, and tensors that are views with
gaps, of another order, or of the same memory.

A case has the calls ``args["calls"]``, which follow each other in a family. The inputs of the case are
the storages of all arguments, and a tensor among the arguments of a call is described as a view of one:
``{"shares": "s0", "size": ..., "stride": ..., "offset": ...}``. Every call gets the storages as they
are, whatever the calls before it wrote. The outputs of the case are those of all calls, of which each
has ``"outputs"``, or the name of its ``"error"``.
"""

import itertools
import math
import warnings

import torch
from parity import Case

INF, NAN = math.inf, math.nan
FLOATS = [torch.float32, torch.float64]
INTS = [torch.int64, torch.int32, torch.uint8]
ALL = FLOATS + INTS + [torch.bool]
# Around vectors of 2 to 8 elements, four of them, a buffer of 128, and beyond the length from which
# threads share the work.
SIZES = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 127, 128, 129, 255, 257, 1000, 40_003]
LARGE = 100_003
SPECIAL = [0.0, -0.0, 1.0, -1.0, INF, -INF, NAN, 0.5, -0.5, 1.5, 2.5, -2.5, 1e-40, -1e-40, 1e-30, 1e30,
           -1e30, 88.0, 89.0, -87.5, -103.0, -104.5, 700.0, 1e5, 16777217.0]  # fmt: skip

G = torch.Generator().manual_seed(1)


# --- Making tensors


def real(*size, dtype=torch.float32, scale=1.0):
    return (torch.randn(size, dtype=torch.float64, generator=G) * scale).to(dtype)


def special(size, dtype=torch.float32):
    """Ordinary numbers with special ones at irregular places."""
    x = real(size, dtype=dtype, scale=3.0)
    places = torch.randperm(size, generator=G)[: max(size // 3, min(size, 3))]
    choice = torch.randint(len(SPECIAL), (len(places),), generator=G)
    x[places] = torch.tensor(SPECIAL, dtype=torch.float64)[choice].to(dtype)
    return x


def whole(*size, dtype=torch.int64, low=-100, high=100):
    if dtype == torch.bool:
        return torch.randint(2, size, generator=G) == 1
    if dtype == torch.uint8:
        low, high = 0, min(high, 256) if high > 0 else 256
    return torch.randint(low, high, size, generator=G).to(dtype)


def numbers(*size, dtype=torch.float32):
    return real(*size, dtype=dtype) if dtype.is_floating_point else whole(*size, dtype=dtype)


def ties(*size, dtype=torch.float32):
    """Many equal numbers, and NaN among real ones."""
    x = whole(*size, low=-3, high=4).to(dtype)
    if dtype.is_floating_point:
        x[whole(*size, low=0, high=20) == 0] = NAN
    return x


# --- Describing calls


def storage_of(tensor):
    base = torch.empty(0, dtype=tensor.dtype)
    return base.set_(tensor.untyped_storage(), 0, (tensor.untyped_storage().nbytes() // tensor.itemsize,))


class Call:
    """``checks`` says how to compare the results if not with the usual tolerance.

    ``ulps`` is the largest difference in units in the last place. ``in_float64`` computes the expected
    results from arguments in ``float64``, for operators that are not exact enough in ``float32``. ``values_only`` leaves out the places,
    which PyTorch does not define for equal elements. ``only_on_mac`` marks results that depend on the
    processor. ``rounding`` has a tensor for each result with what its elements may differ in addition to the
    usual tolerance. These tensors follow the results of the call.
    """

    def __init__(self, op, arguments, checks):
        self.op, self.arguments, self.checks = op, arguments, checks
        name, _, overload = op.partition(".")
        self.function = getattr(getattr(torch.ops.aten, name), overload or "default")

    def tensors(self):
        for value in self.arguments.values():
            for item in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(item, torch.Tensor):
                    yield item

    def run(self, replace):
        """Calls the operator with other tensors in place of the own ones."""
        if self.checks.get("in_float64"):
            single, replace = replace, lambda tensor: single(tensor).double()
            return [r.float() for r in self.run_as_it_is(replace)]
        return self.run_as_it_is(replace)

    def run_as_it_is(self, replace):
        convert = lambda v: replace(v) if isinstance(v, torch.Tensor) else v
        both = lambda v: [convert(i) for i in v] if isinstance(v, (list, tuple)) else convert(v)
        result = self.function(**{n.removesuffix("_"): both(v) for n, v in self.arguments.items()})
        results = [r for r in result if r is not None] if isinstance(result, (list, tuple)) else [result]
        return [r if isinstance(r, torch.Tensor) else torch.tensor(r) for r in results]


def call(op, checks=None, /, **arguments):
    return Call(op, arguments, checks or {})


def storage_key(tensor):
    return tensor.untyped_storage()._cdata, tensor.dtype


class Group:
    """Calls that become one case."""

    def __init__(self):
        self.calls, self.names, self.storages = [], {}, {}

    def size(self):
        return sum(storage.nbytes for storage in self.storages.values())

    def add(self, call):
        self.calls.append(call)
        for tensor in call.tensors():
            if storage_key(tensor) not in self.names:
                name = self.names[storage_key(tensor)] = f"s{len(self.names)}"
                self.storages[name] = storage_of(tensor).clone()

    def describe(self, value):
        if isinstance(value, torch.Tensor):
            view = {"size": list(value.shape), "stride": list(value.stride()), "offset": value.storage_offset()}
            return {"shares": self.names[storage_key(value)], "dtype": str(value.dtype).removeprefix("torch."), **view}
        if isinstance(value, torch.dtype):
            return {"dtype": str(value).removeprefix("torch.")}
        if isinstance(value, (list, tuple)):
            return [self.describe(item) for item in value]
        return str(value) if isinstance(value, float) and not math.isfinite(value) else value

    def case(self, name):
        records, outputs = [], []
        for call in self.calls:
            arguments = {n.removesuffix("_"): self.describe(v) for n, v in call.arguments.items()}
            checks = dict(call.checks)
            allowed = checks.pop("rounding", [])
            record = {"op": call.op, "args": arguments, **checks}
            storages = {}

            def replace(tensor):
                own = self.names[storage_key(tensor)]
                storage = storages.setdefault(own, self.storages[own].clone())
                return storage.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset()).detach()

            try:
                results = [r.contiguous().clone() for r in call.run(replace)]
                record |= {"outputs": len(results), "has_rounding": bool(allowed)}
                outputs += results + allowed
            except Exception as error:  # noqa: BLE001
                record["error"] = type(error).__name__
            records.append(record)
        return Case(name, "calls", lambda *_: outputs, dict(self.storages), {"calls": records})


def views(x):
    """The same elements in other layouts, for a tensor with two dimensions."""
    n, m = x.shape
    gaps = torch.zeros(n, 2 * m + 1, dtype=x.dtype)
    gaps[:, 1::2] = x
    yield x
    yield x.t().contiguous().t()
    yield gaps[:, 1::2]
    yield x[:1].expand(n, m)
    yield x[:, :1].expand(n, m)


# --- The calls


def unary():
    functions = ["exp", "log", "log1p", "sin", "cos", "tanh", "sigmoid", "gelu", "silu", "sqrt", "rsqrt",
                 "reciprocal", "abs", "neg", "sign", "floor", "ceil", "round", "relu", "leaky_relu", "square",
                 "log_sigmoid_forward", "logical_not", "isnan", "isfinite"]  # fmt: skip
    for name in functions:
        for dtype in FLOATS:
            for size in SIZES:
                yield call(name, self=special(size, dtype))
            for x in views(real(37, 300, dtype=dtype)):
                yield call(name, self=x)
        # Numbers of every size, compared more strictly than by the usual tolerance.
        if name in ["exp", "log", "log1p", "sin", "cos", "tanh"]:
            bits = torch.arange(-(2**31), 2**31, 30_011, dtype=torch.int64).to(torch.int32)
            yield call(name, {"ulps": 2}, self=bits.view(torch.float32))
    for size in SIZES:
        yield call("gelu", self=special(size), approximate="tanh")
        yield call("exp_", self=special(size))
        yield call("round.decimals", self=real(size, scale=100.0), decimals=2)
        yield call("round.decimals", self=real(size, scale=1000.0), decimals=-2)
    for name, dtype in itertools.product(["abs", "neg", "sign", "relu", "square", "logical_not"], INTS + [torch.bool]):
        for size in [1, 17, 129, 40_003]:
            yield call(name, self=whole(size, dtype=dtype))
    for dtype in [torch.int32, torch.int64]:
        limits = torch.iinfo(dtype)
        extreme = torch.tensor([limits.min, limits.max, 0, -1, 1, limits.min + 1], dtype=dtype)
        for name in ["abs", "neg", "sign", "square"]:
            yield call(name, self=extreme)


def binary():
    names = ["add", "sub", "mul", "div", "maximum", "minimum", "eq", "ne", "lt", "le", "gt", "ge"]
    overload = lambda name: name if name in ("maximum", "minimum") else f"{name}.Tensor"
    for name in names:
        for dtype in ALL:
            for size in [1, 3, 17, 129, 40_003]:
                make = special if dtype.is_floating_point else lambda n, d: whole(n, dtype=d)
                a, b = make(size, dtype), make(size, dtype)
                yield call(overload(name), self=a, other=b)
                yield call(overload(name), self=a, other=make(1, dtype)[0])
                yield call(overload(name), self=make(1, dtype)[0], other=b)
        for dtype in [torch.float32, torch.float64, torch.int64, torch.uint8]:
            a, b = numbers(70, 301, dtype=dtype), numbers(70, 301, dtype=dtype)
            for x, y in [(a, b[0]), (a, b[:, :1]), (a[:, :1], b[0]), (a[1:].t(), b[:301, :69].t()[:, :69])]:
                if x.dim() == 2 and y.dim() == 2 and x.shape[0] != y.shape[0]:
                    continue
                yield call(overload(name), self=x, other=y)
            for x, y in zip(views(a), itertools.islice(views(b), 1, None)):
                yield call(overload(name), self=x, other=y)
    # The output is one of the inputs, or a view of the same memory.
    for dtype in [torch.float32, torch.int64]:
        for size in [1, 5, 130, 40_003]:
            a, b = numbers(size, dtype=dtype), numbers(size, dtype=dtype)
            yield call("add_.Tensor", self=a, other=a)
            yield call("add_.Tensor", self=a, other=b, alpha=3)
            yield call("mul_.Tensor", self=a, other=a[0])
            yield call("sub.out", self=a, other=b, out=b)
        x = numbers(300, 300, dtype=dtype)
        yield call("add_.Tensor", self=x, other=x.t())
        yield call("add_.Tensor", self=x[1:], other=x[:-1])
        yield call("add_.Tensor", self=x[:, ::2], other=x[:, ::2])
        y = numbers(40_010, dtype=dtype)
        yield call("add_.Tensor", self=y[4::2], other=y[::2][:-2])
        yield call("add_.Tensor", self=y[1::2], other=y[::2])
        yield call("mul_.Tensor", self=y[::2], other=y[4::2][:1])
    for dtype in FLOATS:
        for alpha in [1, -1, 0.3]:
            yield call("add.Tensor", self=real(LARGE, dtype=dtype), other=real(LARGE, dtype=dtype), alpha=alpha)
        for mode in ["trunc", "floor", None]:
            for size in [1, 5, 129, 40_003]:
                # Quotients as large as a number of 32 bits holds exactly, both signs, zeros and infinities.
                a, b = special(size, dtype), special(size, dtype)
                small = a.abs().lt(1e5) & b.abs().gt(1e-3) | ~a.isfinite() | b.eq(0)
                yield call("div.Tensor_mode", self=torch.where(small, a, 7.5), other=torch.where(small, b, -2.0), rounding_mode=mode)
            yield call("div.Scalar_mode", self=real(1000, dtype=dtype, scale=10.0), other=3, rounding_mode=mode)
        for name in ["sigmoid_backward", "tanh_backward"]:
            yield call(name, grad_output=real(4099, dtype=dtype), output=real(4099, dtype=dtype))
        for name, more in [("silu_backward", {}), ("gelu_backward", {"approximate": "none"}), ("gelu_backward", {"approximate": "tanh"}),
                           ("threshold_backward", {"threshold": 0}), ("leaky_relu_backward", {"negative_slope": 0.1, "self_is_result": False})]:  # fmt: skip
            yield call(name, grad_output=real(4099, dtype=dtype), self=real(4099, dtype=dtype, scale=3.0), **more)
        yield call("mse_loss", self=real(4099, dtype=dtype), target=real(4099, dtype=dtype), reduction=0)
        yield call("mse_loss", self=real(LARGE, dtype=dtype), target=real(LARGE, dtype=dtype), reduction=1)
        x, y = real(5000, dtype=dtype).abs(), real(5000, dtype=dtype, scale=3.0)
        yield call("pow.Tensor_Tensor", self=x, exponent=y)
        yield call("pow.Tensor_Tensor", self=torch.cat([-x[:50], x[:50]]), exponent=whole(100, low=-4, high=5).to(dtype))
        yield call("pow.Tensor_Tensor", self=special(1000, dtype), exponent=torch.zeros(1, dtype=dtype))
        for exponent in [2, 3, -1, -2, 0.5, -0.5, 0, 1, 1.7, -2.3, 5, INF, NAN]:
            yield call("pow.Tensor_Scalar", self=special(200, dtype), exponent=exponent)
        yield call("pow.Scalar", self=2, exponent=real(300, dtype=dtype, scale=5.0))
    # PyTorch does not check a division of the lowest integer by -1, which ends the process on x86.
    for dtype in INTS:
        a, b = whole(5000, dtype=dtype, high=128), whole(5000, dtype=dtype, high=128)
        b[b == 0] = 7
        for mode in ["trunc", "floor", None]:
            yield call("div.Tensor_mode", self=a, other=b, rounding_mode=mode)
        yield call("div.Tensor_mode", self=a, other=torch.where(b == 7, 0, b), rounding_mode="floor")
        yield call("pow.Tensor_Tensor", self=whole(500, dtype=dtype, low=-5, high=6), exponent=whole(500, dtype=dtype, low=-3, high=9))
        if dtype != torch.uint8:
            limits = torch.iinfo(dtype)
            extreme = torch.tensor([limits.min, limits.max, -1, 1, 0, limits.max], dtype=dtype)
            for name in ["add", "sub", "mul"]:
                yield call(f"{name}.Tensor", self=extreme, other=extreme.flip(0))
                yield call(f"{name}.Tensor", self=extreme, other=extreme)


def ternary():
    for dtype in [torch.float32, torch.float64, torch.int64]:
        for size in [1, 6, 131, 40_003]:
            a, b, c = (numbers(size, dtype=dtype) for _ in range(3))
            yield call("addcmul", self=a, tensor1=b, tensor2=c, value=3)
            yield call("addcmul_", self=a, tensor1=b, tensor2=b, value=-2)
            yield call("clamp.Tensor", self=a, min=torch.minimum(b, c), max=torch.maximum(b, c))
            yield call("clamp.Tensor", self=a, min=b, max=c)
            yield call("where.self", condition=whole(size, dtype=torch.bool), self=a, other=b)
            yield call("where.self", condition=whole(size, dtype=torch.bool), self=a, other=b[0])
            yield call("masked_fill_.Scalar", self=a, mask=whole(size, dtype=torch.bool), value=5)
            if dtype.is_floating_point:
                yield call("addcdiv_", self=a, tensor1=b, tensor2=c, value=0.7)
                for weight in [0.3, 0.5, 0.9, 1.0]:
                    yield call("lerp_.Scalar", self=a, end=b, weight=weight)
                yield call("lerp.Tensor", self=a, end=b, weight=c)
    for size in [1, 17, 300]:
        for low, high in [(-1, 1), (None, 0.5), (0.5, None), (1, -1), (NAN, 1.0), (-INF, INF)]:
            yield call("clamp", self=special(size), min=low, max=high)
        yield call("clamp", self=whole(size, dtype=torch.int32), min=-7, max=20)
        yield call("clamp", self=whole(size, dtype=torch.uint8), min=3, max=None)
    x = real(60, 400)
    for view in views(x):
        yield call("addcmul", self=view, tensor1=x, tensor2=x[:, :1], value=0.5)
        yield call("where.self", condition=view > 0, self=view, other=x)
    yield call("masked_fill_.Scalar", self=x[:, ::3], mask=x[:, ::3] > 0, value=1)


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
            for dim in dims:
                keep = len(dim) == 1
                yield call("sum.dim_IntList", self=y, dim=dim, keepdim=keep)
                yield call("amax", self=y, dim=dim, keepdim=keep)
                yield call("amin", self=y, dim=dim, keepdim=keep)
                if dtype.is_floating_point:
                    yield call("mean.dim", self=y, dim=dim, keepdim=keep)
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
            for name in ["sum", "max", "min", "argmax", "argmin"]:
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


def losses():
    for dtype in FLOATS:
        for rows, classes in [(1, 1), (5, 3), (64, 10), (20_011, 7)]:
            x, target = real(rows, classes, dtype=dtype), whole(rows, low=0, high=classes)
            weight = real(classes, dtype=dtype).abs() + 0.1
            for reduction, w in itertools.product([0, 1, 2], [None, weight]):
                more = {"weight": w, "reduction": reduction, "ignore_index": 1}
                yield call("nll_loss_forward", self=x, target=target, **more)
                yield call("cross_entropy_loss", self=x, target=target, weight=w, reduction=reduction, label_smoothing=0.1)
                grad = real(rows, dtype=dtype) if reduction == 0 else real(1, dtype=dtype)[0]
                total = torch.tensor(3.0, dtype=dtype)
                yield call("nll_loss_backward", grad_output=grad, self=x, target=target, total_weight=total, **more)
        x, target = real(3, 5, 40, 50, dtype=dtype), whole(3, 40, 50, low=0, high=5)
        for reduction in [0, 1, 2]:
            more = {"weight": None, "reduction": reduction, "ignore_index": 2}
            yield call("nll_loss2d_forward", self=x, target=target, **more)
            yield call("nll_loss2d_forward", self=x.permute(0, 1, 3, 2), target=target.permute(0, 2, 1), **more)
            grad = real(3, 40, 50, dtype=dtype) if reduction == 0 else real(1, dtype=dtype)[0]
            total = torch.tensor(9.0, dtype=dtype)
            yield call("nll_loss2d_backward", grad_output=grad, self=x, target=target, total_weight=total, **more)
        for reduction, ignored in itertools.product([0, 1, 2], [-100, 1]):
            more = {"weight": torch.tensor([0.5, 0.7, 2], dtype=dtype), "reduction": reduction, "ignore_index": ignored}
            yield call("nll_loss_forward", self=torch.tensor([-3, 1.3, 9], dtype=dtype), target=torch.tensor(1), **more)
        yield call("nll_loss_forward", self=real(4, 3), target=torch.tensor([0, 1, 3, 2]), weight=None, reduction=1, ignore_index=-100)
        yield call("binary_cross_entropy_with_logits", self=real(4099, dtype=dtype, scale=9.0), target=real(4099, dtype=dtype).sigmoid())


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


def copies():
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
CONVOLUTIONS = [
    (1, 1, 1, 1, (3, 3), (5, 5), {}),
    (2, 3, 5, 1, (3, 3), (8, 9), {"padding": 1}),
    (3, 16, 17, 1, (3, 2), (9, 23), {"stride": 2, "padding": (1, 0)}),
    (17, 1, 32, 1, (3, 3), (28, 28), {}),
    (18, 32, 33, 1, (3, 3), (12, 13), {}),
    (2, 65, 70, 1, (1, 1), (11, 17), {}),
    (2, 6, 40, 1, (1, 1), (9, 9), {"stride": 3, "padding": 0}),
    (1, 130, 20, 1, (3, 3), (10, 40), {"padding": 2, "dilation": 2}),
    (1, 3, 24, 1, (7, 7), (64, 65), {"stride": 2, "padding": 3}),
    (1, 4, 1030, 1, (2, 2), (6, 5), {}),
    (2, 5, 7, 1, (4, 5), (17, 70), {"stride": (3, 1), "padding": (1, 2), "dilation": (1, 3)}),
    (3, 8, 12, 2, (3, 3), (15, 14), {"padding": 1}),
    (2, 30, 20, 10, (2, 3), (9, 20), {"stride": (1, 2)}),
    (20, 24, 24, 24, (3, 3), (14, 15), {"padding": 1}),
    (2, 7, 14, 7, (5, 3), (20, 33), {"stride": 2, "padding": (2, 1)}),
    (3, 9, 9, 9, (3, 3), (12, 11), {"dilation": 3, "padding": 3}),
    (2, 5, 40, 5, (3, 3), (9, 10), {}),
    (2, 3, 20, 1, (1, 9), (1, 3000), {"padding": (0, 4)}),
    (2, 33, 8, 1, (1, 5), (1, 700), {"stride": (1, 5)}),
    (2, 6, 6, 6, (1, 4), (1, 2500), {}),
    # Rows of channels that lie a power of two apart, which are not read in place.
    (2, 40, 70, 1, (3, 3), (32, 32), {"padding": 1}),
    (2, 140, 45, 1, (1, 1), (16, 64), {}),
]  # fmt: skip


def exact(dtype):
    """PyTorch adds up the products of a convolution and of a batch norm in ``float32``, and gives batches from
    16 images on to NNPACK, which computes them by the method of Winograd. For 64 images of 32x26x26 its
    results are up to 48 times as far from the exact ones as the usual tolerance allows, and the gradient of
    the weight 160 times. So the expected results are computed in ``float64``."""
    return {"in_float64": True} if dtype == torch.float32 else {}


def rounding(function, tensors, counts, **options):
    """How far a sum of products in ``float32`` may be from the exact one, for each result of a function that
    is linear in each of the tensors. ``counts`` has the number of products of a sum.

    The sum after ``j`` of ``k`` products is about ``q * sqrt(j / k)``, where ``q`` is the root of the sum of
    their squares, and adding the next one changes it by up to ``2**-24`` of that. Such errors add up to about
    ``2**-24 * q * sqrt(k / 6)`` if their signs are random. Five times as much is allowed, as there are up to
    100,000 results."""
    squares = {name: t.double().square() if isinstance(t, torch.Tensor) else t for name, t in tensors.items()}
    sums = function(**squares, **options)
    sums = [q for q in (sums if isinstance(sums, tuple) else [sums]) if q is not None]
    return [(q.sqrt() * 2**-24 * 5 * math.sqrt(count / 6)).float() for q, count in zip(sums, counts, strict=True)]


def convolutions():
    for (n, c, o, groups, kernel, image, more), dtype in itertools.product(CONVOLUTIONS, FLOATS):
        settings = {"stride": 1, "padding": 0, "dilation": 1} | more
        options = {name: [value, value] if isinstance(value, int) else list(value) for name, value in settings.items()}
        x, weight = real(n, c, *image, dtype=dtype), real(o, c // groups, *kernel, dtype=dtype)
        places = c // groups * math.prod(kernel)

        def both(op, tensors, counts, **options):
            function = getattr(torch.ops.aten, op).default
            checks = exact(dtype)
            if checks:
                checks["rounding"] = rounding(function, tensors, counts, **options)
            return call(op, checks, **tensors, **options)

        for bias in [real(o, dtype=dtype), None]:
            tensors = {"input": x, "weight": weight, "bias": bias}
            yield both("conv2d", tensors, [places + 1], groups=groups, **options)
        out = torch.conv2d(x, weight, groups=groups, **options)
        options |= {"transposed": False, "output_padding": [0, 0], "groups": groups, "bias_sizes": [o]}
        tensors = {"grad_output": real(*out.shape, dtype=dtype), "input": x, "weight": weight}
        positions = n * math.prod(out.shape[2:])
        counts = [o // groups * math.prod(kernel), positions, positions]
        for mask in [[True, True, True], [True, False, False], [False, True, False]]:
            wanted = [count for count, is_wanted in zip(counts, mask) if is_wanted]
            yield both("convolution_backward", tensors, wanted, output_mask=mask, **options)
    # Elements that are not finite reach every sum in which they are.
    x = real(2, 3, 20, 20)
    x[0, 1, 5, 7], x[1, 2, 0, 0] = INF, NAN
    weight = real(18, 3, 3, 3)
    weight[2, 1, 1, 1], weight[17] = NAN, 0.0
    yield call("conv2d", input=x, weight=weight, bias=None, padding=[1, 1])
    # Pixels at the border depend on few elements of the output, so not on every weight.
    small = lambda *size: (torch.arange(math.prod(size)) * 7 % 11 - 4.5).view(size)
    x, weight = small(2, 3, 9, 10), small(3, 1, 3, 3)
    weight[0, 0, 0, 0], weight[1, 0, 2, 1] = NAN, INF
    options = {"padding": [1, 1], "stride": [1, 1], "dilation": [1, 1], "groups": 3}
    more = {"transposed": False, "output_padding": [0, 0], "bias_sizes": [3], "output_mask": [True, True, True]}
    yield call("convolution_backward", grad_output=x + 0.25, input=x, weight=weight, **options, **more)


def poolings():
    for dtype, size in itertools.product(FLOATS, [(1, 1, 5, 5), (3, 40, 24, 24), (2, 17, 31, 9), (5, 64, 65)]):
        for kernel, stride, padding, ceil in [(2, 2, 0, False), (3, 2, 1, True), (3, 1, 1, False), ((5, 2), (1, 3), (2, 1), True)]:
            pair = lambda value: [value, value] if isinstance(value, int) else list(value)
            options = {"kernel_size": pair(kernel), "stride": pair(stride), "padding": pair(padding), "ceil_mode": ceil}
            for x in [real(*size, dtype=dtype), ties(*size, dtype=dtype)]:
                for dilation in [1, 2] if min(size[-2:]) > 8 else [1]:
                    more = options | {"dilation": [dilation, dilation]}
                    yield call("max_pool2d_with_indices", self=x, **more)
                    out, indices = torch.nn.functional.max_pool2d_with_indices(x, **more)
                    grad = real(*out.shape, dtype=dtype)
                    yield call("max_pool2d_with_indices_backward", grad_output=grad, self=x, indices=indices, **more)
            x = real(*size, dtype=dtype)
            for include in [True, False]:
                more = options | {"count_include_pad": include, "divisor_override": None}
                yield call("avg_pool2d", self=x, **more)
                grad = real(*torch.nn.functional.avg_pool2d(x, **more).shape, dtype=dtype)
                yield call("avg_pool2d_backward", grad_output=grad, self=x, **more)
        for target in [(1, 1), (3, 4), (7, 7), (30, 11)]:
            x = real(*size, dtype=dtype)
            yield call("_adaptive_avg_pool2d", self=x, output_size=list(target))
            grad = real(*size[:-2], *target, dtype=dtype)
            yield call("_adaptive_avg_pool2d_backward", grad_output=grad, self=x)
    for dtype in INTS:
        yield call("max_pool2d", self=whole(3, 20, 21, dtype=dtype), kernel_size=[3, 3], padding=[1, 1])
    x = torch.full((1, 4, 4), -INF)
    yield call("max_pool2d_with_indices", self=x, kernel_size=[2, 2])


def batch_norms():
    for dtype, size in itertools.product(FLOATS, [(2, 1), (64, 100), (7, 3, 5), (20, 33, 9, 11), (2, 5, 70, 65)]):
        # A mean that is much larger than the deviations, as pixels and activations have it.
        x, channels = real(*size, dtype=dtype) + 3, size[1]
        weight, bias, mean = (real(channels, dtype=dtype) for _ in range(3))
        var = real(channels, dtype=dtype).abs() + 0.1
        grad = real(*size, dtype=dtype)
        for training, affine in itertools.product([True, False], [True, False]):
            some = {"weight": weight, "bias": bias} if affine else {"weight": None, "bias": None}
            options = {"input": x, "running_mean": mean, "running_var": var}
            yield call("native_batch_norm", exact(dtype), **options, **some, training=training, momentum=0.1, eps=1e-5)
            _, save_mean, save_invstd = torch.native_batch_norm(x, some["weight"], some["bias"], mean.clone(), var.clone(), training, 0.1, 1e-5)
            saved = {"save_mean": save_mean, "save_invstd": save_invstd}
            yield call("native_batch_norm_backward", exact(dtype), grad_out=grad, **options, **saved, weight=some["weight"], train=training, eps=1e-5, output_mask=[True] * 3)


def normalizations():
    # Lengths around the size of vectors and of the parts of a sum, and enough rows for several threads.
    shapes = [(3, 1), (5, 7), (2, 17), (90, 128), (3, 1025), (2, 5000), (1000, 9)]
    for dtype, (rows, length) in itertools.product(FLOATS, shapes):
        for shift in [0.0, 100.0]:
            # Far from zero, few digits are left for the distance from the mean.
            exactly = {"in_float64": True} if dtype == torch.float32 else {}
            checks = exactly if shift else {}
            x = real(rows, length, dtype=dtype) + shift
            weight, bias = real(length, dtype=dtype), real(length, dtype=dtype)
            for w, b in [(None, None), (weight, bias)] if shift else itertools.product([None, weight], [None, bias]):
                options = {"normalized_shape": [length], "weight": w, "bias": b}
                yield call("native_layer_norm", checks, input=x, **options, eps=1e-5)
                if shift:
                    continue
                _, mean, rstd = torch.native_layer_norm(x, [length], w, b, 1e-5)
                grad = {"grad_out": real(rows, length, dtype=dtype), "input": x, "mean": mean, "rstd": rstd}
                wanted = [True, w is not None, b is not None]
                # The original adds up the rows in the type of the elements.
                yield call("native_layer_norm_backward", exactly, **grad, **options, output_mask=wanted)
    for dtype, (n, c, h, w) in itertools.product(FLOATS, [(2, 8, 5, 7), (3, 6, 33, 10), (16, 32, 3, 3), (1, 2, 90, 111), (64, 12, 1, 1)]):
        for groups, order in itertools.product([1, 2, c], [torch.contiguous_format, torch.channels_last]):
            x = real(n, c, h, w, dtype=dtype).contiguous(memory_format=order)
            weight, bias = real(c, dtype=dtype), real(c, dtype=dtype)
            sizes = {"N": n, "C": c, "HxW": h * w, "group": groups}
            # See `aten_ops`: one element for each group is where the original loses digits.
            exactly = {"in_float64": True} if dtype == torch.float32 else {}
            checks = exactly if groups * h * w == c else {}
            for one, other in [(None, None), (weight, bias), (weight, None), (None, bias)]:
                yield call("native_group_norm", checks, input=x, weight=one, bias=other, **sizes, eps=1e-5)
            _, mean, rstd = torch.native_group_norm(x, weight, bias, n, c, h * w, groups, 1e-5)
            grad = real(n, c, h, w, dtype=dtype).contiguous(memory_format=order)
            grads = {"grad_out": grad, "input": x, "mean": mean, "rstd": rstd, "weight": weight}
            # The original adds the elements of a channel one after the other.
            yield call("native_group_norm_backward", exactly, **grads, **sizes, output_mask=[True, True, True])


def embeddings():
    for dtype, (rows, width) in itertools.product(FLOATS, [(7, 3), (65, 128), (3000, 5), (20, 1000)]):
        weight = real(rows, width, dtype=dtype)
        for size, kind in [((5,), torch.int64), ((4, 60), torch.int64), ((3, 100), torch.int32)]:
            indices = whole(*size, dtype=torch.int64, low=0, high=rows).to(kind)
            yield call("embedding", weight=weight, indices=indices)
            grad = real(*size, width, dtype=dtype)
            for padding, by_frequency in [(-1, False), (3, False), (-1, True), (3, True)]:
                options = {"num_weights": rows, "padding_idx": padding, "scale_grad_by_freq": by_frequency}
                yield call("embedding_dense_backward", grad_output=grad, indices=indices, **options)


def attentions():
    # The kernel divides the query into blocks of 64 and the key into blocks of 512.
    shapes = [(2, 3, 5, 7, 8), (3, 4, 64, 64, 32), (1, 2, 65, 63, 5), (1, 1, 130, 1030, 4), (1, 4, 1, 600, 16)]
    for dtype, (batch, heads, length, places, width) in itertools.product(FLOATS, shapes):
        q = real(batch, heads, length, width, dtype=dtype)
        k, v = (real(batch, heads, places, width, dtype=dtype) for _ in range(2))
        # As a module makes them: the heads are neighbours in memory.
        folded = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k, v)]
        mask = whole(length, places, dtype=torch.bool)
        mask[length // 2] = False
        added = real(batch, 1, length, places, dtype=dtype)
        for (query, key, value), options in itertools.product(
            [(q, k, v), folded], [{}, {"is_causal": True}, {"attn_mask": mask}, {"attn_mask": added, "scale": 0.3}, {"attn_mask": mask[:, :1]}]
        ):
            yield call("scaled_dot_product_attention", query=query, key=key, value=value, **options)
            if "attn_mask" in options and mask.dtype == torch.bool:
                chosen = options["attn_mask"]
                chosen = torch.zeros(chosen.shape, dtype=dtype).masked_fill(~chosen, -INF) if chosen.dtype == torch.bool else chosen
                options = options | {"attn_mask": chosen}
            out, sums = torch._scaled_dot_product_flash_attention_for_cpu(query, key, value, **options)
            grad = real(*q.shape, dtype=dtype)
            arguments = {"grad_out": grad, "query": query, "key": key, "value": value, "out": out, "logsumexp": sums}
            options = {"is_causal": False} | options
            yield call("_scaled_dot_product_flash_attention_for_cpu_backward", **arguments, dropout_p=0.0, **options)
        if heads == 4:
            shared = {"key": k[:, :2], "value": v[:, :2], "enable_gqa": True}
            yield call("scaled_dot_product_attention", query=q, **shared)
    # Scores that only an exact maximum keeps finite, and numbers that are none. ``float32`` holds these scores
    # exactly. If they were rounded, the exponentials would enlarge the error beyond the tolerance, in PyTorch
    # as well.
    q, k = (whole(1, 1, count, 20, dtype=torch.float32, low=-9, high=10) for count in (70, 600))
    v = real(1, 1, 600, 20)
    yield call("scaled_dot_product_attention", {"in_float64": True}, query=q, key=k, value=v, scale=0.25)
    k[0, 0, 550, 3] = NAN
    yield call("scaled_dot_product_attention", query=q, key=k, value=v, scale=0.25)


def cases():
    warnings.simplefilter("ignore")
    families = [unary, binary, ternary, reductions, softmaxes, losses, indexing, sorting, copies, matrices]
    for family in families + [normalizations, embeddings, attentions, convolutions, poolings, batch_norms]:
        group, count = Group(), 0
        for one in family():
            group.add(one)
            if len(group.calls) == 200 or group.size() > 8e6:
                yield group.case(f"{family.__name__} {count}")
                group, count = Group(), count + 1
        if group.calls:
            yield group.case(f"{family.__name__} {count}")
