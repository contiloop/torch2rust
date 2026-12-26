# SPDX-License-Identifier: BSD-3-Clause

import torch
import itertools
from suites.cpu_ops import ALL, FLOATS, INF, INTS, LARGE, NAN, SIZES, call, numbers, real, special, views, whole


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


def reduced_pointwise():
    for dtype in (torch.float16, torch.bfloat16):
        tiny = torch.finfo(dtype).tiny
        edge = torch.tensor([0., -0., tiny, tiny / 2, 2**-24, 2**-133, float("inf"), -float("inf"), float("nan")], dtype=dtype)
        for x in (edge, torch.linspace(-1, 1, 263).to(dtype), torch.linspace(-1, 1, 526).to(dtype)[::2]):
            for name in ("abs", "neg", "sign", "ceil", "floor", "round", "sigmoid", "exp", "log", "log1p",
                         "sin", "cos", "tanh", "sqrt", "rsqrt", "reciprocal", "silu", "gelu", "relu"):
                yield call(name, self=x)
            y = torch.full_like(x, 0.5)
            for name in ("add.Tensor", "sub.Tensor", "mul.Tensor", "div.Tensor", "maximum", "minimum", "eq.Tensor", "lt.Tensor"):
                yield call(name, self=x, other=y)
            yield call("clamp", self=x, min=-0.5, max=0.5)
            yield call("leaky_relu", self=x, negative_slope=0.25)
            yield call("addcmul", self=x, tensor1=y, tensor2=y, value=2)
            yield call("addcdiv", self=x, tensor1=y, tensor2=y, value=2)
            yield call("lerp.Scalar", self=x, end=y, weight=0.25)
            yield call("pow.Tensor_Scalar", self=x, exponent=2)
