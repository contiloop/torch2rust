# SPDX-License-Identifier: BSD-3-Clause
"""Many calls of the operators, by name, with what PyTorch returns for them.

A case holds the calls of one family of operators. ``args["calls"]`` is a list of
``{"op": "add.Tensor", "device": "meta", "args": {...}}``, and the output is a tensor of bytes with a
JSON list that has, for each call, the results or the name of the exception.

A tensor among the arguments is described by its size, stride, offset and type. Its storage is filled
with a fixed pattern (``pattern``), or with ``"value"`` when the numbers matter. ``"storage"`` gives
the length of the storage if it is longer than needed, and ``"shares"`` names an earlier argument whose
storage the tensor uses. Results on the CPU include their elements. ``"changes"`` names arguments that an
operator changes although its schema does not say so; they are described after the results. ``"in_float64"`` marks a call
for which PyTorch is not exact enough in ``float32``.

Calls on the meta device run the shape functions that the kernels of the CPU use as well. By default
PyTorch replaces many of them by rewrites in Python, whose errors and strides differ from what a user
gets with real tensors, so the suite removes those. An operator without a shape function of its own
runs on the CPU instead.
"""

import functools
import itertools
import json
import random
import warnings

import torch
import torch._meta_registrations as python_shape_functions
from parity import Case

INF = float("inf")
R = random.Random(0)
FLOATS = ["float32", "float64"]
INTS = ["int64", "int32", "uint8"]
COMPUTED = FLOATS + INTS + ["bool"]
STORED = COMPUTED + ["float16", "bfloat16"]
SHAPES = [[], [0], [1], [3], [2, 3], [3, 1], [1, 3], [2, 0], [2, 3, 4], [2, 1, 4], [3, 4], [4], [1, 1],
          [2, 3, 4, 5], [2, 3, 1, 1], [5, 1, 4, 1], [3, 1, 2]]  # fmt: skip


# --- Describing and making tensors


def strides_of(size):
    strides, step = [], 1
    for length in reversed(size):
        strides.insert(0, step)
        step *= max(length, 1)
    return strides


def T(size, dtype="float32", layout="contiguous", value=None):
    """A description of a tensor. ``layout`` says how a program could have made it."""
    size = list(size)
    stride, offset = strides_of(size), 0
    if layout == "permuted" and len(size) > 1:
        order = list(range(len(size)))
        R.shuffle(order)
        inner = strides_of([size[d] for d in order])
        stride = [inner[order.index(d)] for d in range(len(size))]
    elif layout == "channels_last" and len(size) == 4:
        n, c, h, w = size
        stride = [max(h, 1) * max(w, 1) * max(c, 1), 1, max(w, 1) * max(c, 1), max(c, 1)]
    elif layout == "expanded" and size:
        dim = R.randrange(len(size))
        inner = strides_of([1 if d == dim else s for d, s in enumerate(size)])
        stride = [0 if d == dim else s for d, s in enumerate(inner)]
    elif layout == "stepped" and size:
        dim = R.randrange(len(size))
        inner = strides_of([2 * s + 1 if d == dim else s for d, s in enumerate(size)])
        stride = [2 * s if d == dim else s for d, s in enumerate(inner)]
        offset = inner[dim]
    spec = {"size": size, "stride": stride, "offset": offset, "dtype": dtype}
    if value is not None:
        spec["value"] = value
    return spec


LAYOUTS = ["contiguous"] * 5 + ["permuted"] * 3 + ["stepped", "expanded", "channels_last"]


def any_layout():
    return R.choice(LAYOUTS)


def V(value, dtype="int64"):
    """A contiguous tensor with the given elements."""
    tensor = torch.tensor(value, dtype=getattr(torch, dtype))
    return T(tensor.shape, dtype, value=tensor.flatten().tolist())


def pattern(count, dtype, period=17):
    """The elements of a tensor without values. Suites with large tensors choose another period."""
    base = (torch.arange(count) * 37 + 11) % period
    half = period // 2
    if dtype == torch.bool:
        return base % 2 == 0
    if dtype == torch.uint8:
        return (base % 256).to(dtype)
    if not dtype.is_floating_point:
        return (base - half).to(dtype)
    return ((base - half).to(torch.float64) / (half / 2)).to(dtype)


def is_tensor(value):
    return isinstance(value, dict) and "size" in value


def make(spec, device):
    dtype = getattr(torch, spec["dtype"])
    size, stride, offset = spec["size"], spec["stride"], spec["offset"]
    count = 0 if 0 in size else 1 + offset + sum((n - 1) * s for n, s in zip(size, stride))
    count = max(count, spec.get("storage", 0))
    if "value" in spec:
        storage = torch.tensor([float(v) if v in ("inf", "-inf") else v for v in spec["value"]], dtype=dtype)
    else:
        storage = pattern(count, dtype, spec.get("period", 17))
    tensor = storage.to(device).as_strided(size, stride, offset if count else 0)
    # A view of a tensor that nobody else has; `detach` makes it a tensor of its own.
    return tensor.detach()


def json_number(value):
    """JSON has no word for infinity and NaN."""
    is_special = isinstance(value, float) and (value != value or value in (INF, -INF))
    return str(value) if is_special else value


def convert(value, device):
    if value in ("inf", "-inf"):
        return float(value)
    if is_tensor(value):
        return make(value, device)
    if isinstance(value, dict):  # a type and the like
        ((kind, name),) = value.items()
        return torch.device(name) if kind == "device" else getattr(torch, name)
    if isinstance(value, list):
        return [convert(item, device) for item in value]
    return value


def describe(result, arguments, with_values):
    if isinstance(result, torch.Tensor):
        record = {
            "size": list(result.shape),
            "stride": list(result.stride()),
            "offset": result.storage_offset(),
            "dtype": str(result.dtype).removeprefix("torch."),
            "alias": next((n for n, a in arguments if shares(a, result)), None),
            "is_same": any(a is result for _, a in arguments),
        }
        if with_values:
            flat = result.detach().contiguous().reshape(-1).cpu()
            flat = flat.to(torch.float64) if flat.dtype.is_floating_point else flat.to(torch.int64)
            record["values"] = [json_number(v) for v in flat.tolist()]
        return record
    return {"value": json_number(result)}


def shares(a, b):
    return a.untyped_storage()._cdata == b.untyped_storage()._cdata


def flat_tensors(arguments):
    for name, value in arguments.items():
        for item in value if isinstance(value, (list, tuple)) else [value]:
            if isinstance(item, torch.Tensor):
                yield name, item


def run_call(call):
    result = run_on(call, call["device"])
    if "attempted to run this operator with Meta tensors" in result.get("message", ""):
        result = run_on(call, "cpu")
        if "not implemented for" in result.get("message", ""):
            return {"skipped": result["message"]}  # The kernel misses, not the shape function.
        result["ran_on"] = "cpu"
    return result


def run_on(call, device):
    result = run_as_it_is(call, device)
    if call.get("in_float64") and "results" in result and device == "cpu":
        # The elements are those of a computation in `float64`, as far as `float32` holds them.
        arguments = {n: in_float64(value) for n, value in call["args"].items()}
        exact = run_as_it_is(dict(call, args=arguments), device)
        for ours, theirs in zip(result["results"], exact["results"]):
            if ours.get("dtype") == "float32" and "values" in ours:
                exact_values = torch.tensor([float(v) for v in theirs["values"]], dtype=torch.float32)
                ours["values"] = [json_number(v) for v in exact_values.tolist()]
    return result


def in_float64(value):
    return dict(value, dtype="float64") if is_tensor(value) and value["dtype"] == "float32" else value


def run_as_it_is(call, device):
    name, _, overload = call["op"].partition(".")
    function = getattr(getattr(torch.ops.aten, name), overload or "default")
    arguments = {}
    for n, value in call["args"].items():
        if is_tensor(value) and "shares" in value:
            owner = arguments[value["shares"]]
            arguments[n] = owner.as_strided(value["size"], value["stride"], value["offset"]).detach()
        else:
            arguments[n] = convert(value, device)
    torch.manual_seed(1)
    try:
        results = function(**arguments)
    except Exception as error:  # noqa: BLE001
        return {"error": type(error).__name__, "message": str(error).split("\n")[0][:200]}
    results = results if isinstance(results, (list, tuple)) else [results]
    results = [*results, *(arguments[name] for name in call.get("changes", []))]
    tensors = list(flat_tensors(arguments))
    with_values = call["device"] == "cpu" and not call.get("without_values")
    return {"results": [describe(r, tensors, with_values) for r in results]}


def family(name, calls):
    calls = list(calls)

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = json.dumps([run_call(call) for call in calls]).encode()
        return torch.frombuffer(bytearray(text), dtype=torch.uint8)

    return Case(name, "calls", run, args={"calls": calls})


def call(op, device="meta", without_values=False, /, **arguments):
    # Names that Python reserves end with an underscore.
    arguments = {n.removesuffix("_"): json_number(v) for n, v in arguments.items()}
    result = {"op": op, "device": device, "args": arguments}
    if without_values:
        result["without_values"] = True
    return result


def dtype(name):
    return {"dtype": name}


# --- The calls


def pairs(count, dtypes=COMPUTED, layouts=True):
    """Two tensors, most of which broadcast."""
    for _ in range(count):
        a = R.choice(SHAPES)
        b = list(a)
        kind = R.random()
        if kind < 0.35:
            b = [1 if R.random() < 0.4 else s for s in a][R.randrange(len(a) + 1) :]
        elif kind < 0.55:
            b = R.choice(SHAPES)
        if R.random() < 0.3:
            a, b = b, a
        first = R.choice(dtypes)
        second = first if R.random() < 0.5 else R.choice(dtypes)
        layout = any_layout if layouts else (lambda: "contiguous")
        yield T(a, first, layout()), T(b, second, layout())


def out_for(size, dtypes):
    size = R.choice([size, size, [0], R.choice(SHAPES)])
    return T(size, R.choice(dtypes), R.choice(["contiguous", "contiguous", "permuted", "stepped"]))


def broadcast(a, b):
    try:
        return list(torch.broadcast_shapes(a["size"], b["size"]))
    except RuntimeError:
        return a["size"]


SCALARS = [2, -1, 0, 2.5, True, 300]


def binary():
    names = ["add", "sub", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge"]
    for name in names:
        extra = lambda: {"alpha": R.choice(SCALARS)} if name in ("add", "sub") and R.random() < 0.4 else {}
        for a, b in pairs(60, STORED):
            yield call(f"{name}.Tensor", self=a, other=b, **extra())
        for a, b in pairs(25):
            yield call(f"{name}_.Tensor", self=a, other=b, **extra())
            out = "out" if name in ("add", "sub", "mul", "div") else "Tensor_out"
            yield call(f"{name}.{out}", self=a, other=b, out=out_for(broadcast(a, b), COMPUTED), **extra())
        for a, _ in pairs(20, STORED):
            scalar = R.choice(SCALARS)
            yield call(f"{name}.Scalar", self=a, other=scalar)
            yield call(f"{name}_.Scalar", self=a, other=scalar)
            if out == "Tensor_out":
                yield call(f"{name}.Scalar_out", self=a, other=scalar, out=out_for(a["size"], COMPUTED))
    for name in ["maximum", "minimum"]:
        for a, b in pairs(25, STORED):
            yield call(name, self=a, other=b)
            yield call(f"{name}.out", self=a, other=b, out=out_for(broadcast(a, b), COMPUTED))
        for a, b in pairs(10):
            yield call({"maximum": "max", "minimum": "min"}[name] + ".other", self=a, other=b)
    for a, b in pairs(30):
        mode = R.choice(["trunc", "floor", None, "up"])
        yield call("div.Tensor_mode", self=a, other=b, rounding_mode=mode)
        yield call("div_.Tensor_mode", self=a, other=b, rounding_mode=mode)
        yield call("div.Scalar_mode", self=a, other=2, rounding_mode=mode)
    for name in ["sigmoid_backward", "tanh_backward"]:
        for a, b in pairs(20, FLOATS):
            yield call(name, grad_output=a, output=b)
    for a, b in pairs(20, FLOATS):
        yield call("silu_backward", grad_output=a, self=b)
        yield call("gelu_backward", grad_output=a, self=b, approximate=R.choice(["none", "tanh"]))
        yield call("leaky_relu_backward", grad_output=a, self=b, negative_slope=0.1, self_is_result=False)
        yield call("leaky_relu_backward", grad_output=a, self=b, negative_slope=-0.1, self_is_result=True)
        yield call("threshold_backward", grad_output=a, self=b, threshold=0)
    for name in ["logical_and", "logical_or"]:
        for a, b in pairs(25):
            yield call(name, "cpu", self=a, other=b)
            yield call(f"{name}_", "cpu", self=a, other=b)
            yield call(f"{name}.out", "cpu", self=a, other=b, out=out_for(broadcast(a, b), COMPUTED))
    for a, b in pairs(40):
        yield call("pow.Tensor_Tensor", self=a, exponent=b)
        yield call("pow_.Tensor", self=a, exponent=b)
        yield call("pow.Tensor_Scalar", self=a, exponent=R.choice(SCALARS))
        yield call("pow_.Scalar", self=a, exponent=R.choice(SCALARS))
        yield call("pow.Scalar", self=R.choice(SCALARS), exponent=a)


def unary():
    promoting = ["cos", "exp", "log", "log1p", "reciprocal", "rsqrt", "sigmoid", "sin", "sqrt", "tanh"]
    keeping = ["ceil", "floor", "round", "neg", "sign", "sgn", "silu", "gelu", "leaky_relu"]
    for name in promoting + keeping:
        for a, _ in pairs(25, STORED):
            yield call(name, self=a)
            if name != "sgn":
                yield call(f"{name}_", self=a)
            yield call(f"{name}.out", self=a, out=out_for(a["size"], COMPUTED))
    for a, _ in pairs(25):
        for name in ["abs", "abs_", "logical_not", "logical_not_", "relu", "relu_", "square", "isnan", "isfinite"]:
            yield call(name, "cpu", self=a)
        yield call("abs.out", "cpu", self=a, out=out_for(a["size"], COMPUTED))
        yield call("logical_not.out", "cpu", self=a, out=out_for(a["size"], COMPUTED))
        yield call("round.decimals", self=a, decimals=1)


def clamps():
    choices = [None, 1, 0.5, True, -3]
    for a, b in pairs(60):
        low, high = R.choice(choices), R.choice(choices)
        yield call("clamp", self=a, min=low, max=high)
        yield call("clamp_", self=a, min=low, max=high)
        yield call("clamp_min", self=a, min=R.choice(choices[1:]))
        yield call("clamp_max_", self=a, max=R.choice(choices[1:]))
        yield call("clamp_max", self=a, max=R.choice(choices[1:]))
        third = T(R.choice([a["size"], b["size"], []]), R.choice(COMPUTED))
        yield call("clamp.Tensor", self=a, min=b, max=R.choice([None, third]))
        yield call("clamp.Tensor", self=a, min=None, max=R.choice([None, third]))
        yield call("clamp_min.Tensor", self=a, min=b)
        yield call("clamp_max.Tensor", self=a, max=b)


def ternary():
    for a, b in pairs(60):
        c = T(R.choice([a["size"], b["size"], []]), R.choice(COMPUTED), any_layout())
        yield call("addcmul", self=a, tensor1=b, tensor2=c, value=R.choice(SCALARS))
        yield call("addcdiv", self=a, tensor1=b, tensor2=c)
        yield call("addcmul_", self=a, tensor1=b, tensor2=c)
        same = dict(b, dtype=a["dtype"])
        yield call("lerp.Scalar", self=a, end=R.choice([b, same]), weight=0.5)
        yield call("lerp.Tensor", self=a, end=same, weight=R.choice([c, dict(c, dtype=a["dtype"])]))
        yield call("lerp_.Tensor", self=a, end=same, weight=dict(c, dtype=a["dtype"]))
        condition = T(c["size"], R.choice(["bool", "bool", "bool", "uint8", "float32"]))
        yield call("where.self", "cpu", condition=condition, self=a, other=b)
        yield call("where.ScalarOther", "cpu", condition=condition, self=a, other=R.choice(SCALARS))
        yield call("where.ScalarSelf", "cpu", condition=condition, self=R.choice(SCALARS), other=b)
        yield call("where.Scalar", "cpu", condition=condition, self=R.choice(SCALARS), other=R.choice(SCALARS))
        mask = T(b["size"], R.choice(["bool", "bool", "bool", "uint8"]))
        plain = T(a["size"], a["dtype"], R.choice(["contiguous", "permuted", "stepped"]))
        for suffix in ["", "_"]:
            yield call(f"masked_fill{suffix}.Scalar", "cpu", self=plain, mask=mask, value=R.choice([1, 0.5]))
            value = T(R.choice([[], [], [1]]), a["dtype"])
            yield call(f"masked_fill{suffix}.Tensor", "cpu", self=plain, mask=mask, value=value)


def some_dims(rank):
    if R.random() < 0.15:
        return [R.randrange(-rank - 1, rank + 2)]
    count = R.randrange(rank + 1)
    return [d - rank if R.random() < 0.3 else d for d in R.sample(range(rank), count)]


def a_dim(rank):
    return R.randrange(-rank - 1, rank + 1) if R.random() < 0.15 else R.randrange(-max(rank, 1), max(rank, 1))


def reductions():
    for _ in range(90):
        a = T(R.choice(SHAPES), R.choice(STORED), any_layout())
        rank, keep = len(a["size"]), R.random() < 0.5
        dims = some_dims(rank)
        to = R.choice([None, None, dtype("float64"), dtype("int64"), dtype("float32")])
        yield call("sum.dim_IntList", self=a, dim=R.choice([None, dims, dims]), keepdim=keep, dtype=to)
        yield call("sum", self=a, dtype=to)
        yield call("mean.dim", self=a, dim=R.choice([None, dims]), keepdim=keep, dtype=to)
        yield call("mean", self=a, dtype=to)
        yield call("prod.dim_int", self=a, dim=a_dim(rank), keepdim=keep, dtype=to)
        yield call("cumsum", self=a, dim=a_dim(rank), dtype=to)
        yield call("cumsum_", self=a, dim=a_dim(rank), dtype=to)
        yield call("cumprod", self=a, dim=a_dim(rank))
        for name in ["amax", "amin"]:
            yield call(name, self=a, dim=dims, keepdim=keep)
        for name in ["argmax", "argmin"]:
            yield call(name, self=a, dim=R.choice([None, a_dim(rank)]), keepdim=keep)
        for name in ["max", "min"]:
            yield call(f"{name}.dim", self=a, dim=a_dim(rank), keepdim=keep)
        for name in ["all", "any"]:
            yield call(f"{name}.dim", self=a, dim=a_dim(rank), keepdim=keep)
            yield call(name, self=a)
            yield call(f"{name}.dims", self=a, dim=R.choice([None, dims]), keepdim=keep)
        for name in ["norm.ScalarOpt_dim", "linalg_vector_norm"]:
            order = {"p" if name[0] == "n" else "ord": R.choice([2, 1, 0, INF, -INF, 3])}
            yield call(name, self=a, dim=dims, keepdim=keep, **order)
        yield call("linalg_vector_norm", self=a, ord=2, dim=None, dtype=to)
        out = out_for([], COMPUTED)
        yield call("sum.IntList_out", self=a, dim=dims, keepdim=keep, dtype=to, out=out)
        yield call("mean.out", self=a, dim=dims, keepdim=keep, dtype=to, out=out)
        yield call("amax.out", self=a, dim=dims, keepdim=keep, out=out)
        yield call("all.out", self=a, dim=a_dim(rank), keepdim=keep, out=out)
        plain = T(a["size"], R.choice(COMPUTED))
        options = {"dim": R.choice([None, dims]), "keepdim": keep}
        for name in ["std", "var"]:
            yield call(f"{name}.correction", "cpu", True, self=plain, correction=R.choice([None, 0, 1, 2]), **options)
            yield call(f"{name}.dim", "cpu", True, self=plain, unbiased=R.random() < 0.5, **options)
            yield call(name, "cpu", True, self=plain, unbiased=True)
        for name in ["max", "min", "prod"]:
            yield call(name, "cpu", True, self=plain)
        yield call("max.unary_out", "cpu", True, self=plain, out=out)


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


def views():
    for _ in range(140):
        device = R.choice(["meta", "cpu"])
        a = T(R.choice(SHAPES), R.choice(STORED), any_layout())
        size, rank = a["size"], len(a["size"])
        count = 1
        for length in size:
            count *= length
        d0, d1 = a_dim(rank), a_dim(rank)
        order = R.sample(range(rank), rank)
        if R.random() < 0.15 and rank:
            order[0] = order[-1]
        targets = [[-1], [count], [count, 1], [1, -1, 1], size[::-1], [2, -1], [-1, 3], [-1, -1], [-2], [0], [0, -1], [], size]
        for target in R.sample(targets, 4):
            yield call("view", device, self=a, size=target)
            yield call("reshape", device, self=a, shape=target)
            yield call("_unsafe_view", device, self=a, size=target)
        for suffix in ["", "_"]:
            yield call(f"transpose{suffix}" + ("" if suffix else ".int"), device, self=a, dim0=d0, dim1=d1)
            yield call(f"unsqueeze{suffix}", device, self=a, dim=R.randrange(-rank - 2, rank + 2))
            yield call(f"squeeze{suffix}", device, self=a)
            yield call(f"squeeze{suffix}.dim", device, self=a, dim=d0)
            yield call(f"squeeze{suffix}.dims", device, self=a, dim=some_dims(rank))
            yield call(f"t{suffix}", device, self=a)
        yield call("permute", device, self=a, dims=order)
        wide = [R.choice([-1, 1, 2, 3]) for _ in range(R.randrange(3))] + [s if s != 1 or R.random() < 0.5 else 4 for s in size]
        yield call("expand", device, self=a, size=wide)
        yield call("expand_as", device, self=a, other=T(R.choice([size, [2, *size], [3]])))
        index = R.choice([0, -1, 1, 5, -4])
        yield call("select.int", device, self=a, dim=d0, index=index)
        start, end = R.choice([None, 0, 1, -2, 9]), R.choice([None, 2, -1, 0, 9])
        yield call("slice.Tensor", device, self=a, dim=d0, start=start, end=end, step=R.choice([1, 1, 2, 0]))
        yield call("narrow", device, self=a, dim=d0, start=R.choice([0, 1, -1, 7]), length=R.choice([0, 1, 2, -1]))
        yield call("narrow.Tensor", "cpu", self=a, dim=d0, start=V(R.choice([0, 1])), length=1)
        yield call("split.Tensor", device, self=a, split_size=R.choice([1, 2, 0, -1, 5]), dim=d0)
        yield call("split_with_sizes", device, self=a, split_sizes=R.choice([[1, 2], [3], [0, 3], [1, 1], [-1, 4]]), dim=d0)
        yield call("chunk", device, self=a, chunks=R.choice([1, 2, 3, 0, 7]), dim=d0)
        yield call("tensor_split.sections", device, self=a, sections=R.choice([1, 2, 3, 0, 7]), dim=d0)
        yield call("tensor_split.indices", device, self=a, indices=R.choice([[1], [1, 2], [2, 1], [], [0, 9]]), dim=d0)
        sections = R.choice([V(2), V([1, 2]), V(2.0, "float32"), V([[1]])])
        yield call("tensor_split.tensor_indices_or_sections", "cpu", self=a, tensor_indices_or_sections=sections, dim=d0)
        yield call("unbind.int", device, self=a, dim=d0)
        yield call("movedim.int", device, self=a, source=d0, destination=d1)
        yield call("movedim.intlist", device, self=a, source=[d0, 0], destination=[d1, -1])
        yield call("flatten.using_ints", device, self=a, start_dim=d0, end_dim=d1)
        yield call("diagonal", device, self=a, offset=R.choice([0, 1, -1, 5]), dim1=d0, dim2=d1)
        yield call("unfold", device, self=a, dimension=d0, size=R.choice([0, 1, 2, 9, -1]), step=R.choice([1, 2, 0]))
        yield call("detach", device, self=a)
        yield call("alias", device, self=a)
        shape = [R.choice([0, 1, 2]) for _ in range(R.randrange(3))]
        steps = [R.choice([0, 1, 2, -1]) if R.random() < 0.3 else 1 for _ in shape]
        for suffix in ["", "_"]:
            offset = R.choice([None, 0, 1, 500, -1])
            yield call(f"as_strided{suffix}", "cpu", self=a, size=shape, stride=steps, storage_offset=offset)
        yield call("contiguous", device, self=a, memory_format={"format": R.choice(["contiguous_format", "channels_last"])})
        for suffix in [{}, {"memory_format": {"format": R.choice(["preserve_format", "contiguous_format", "channels_last"])}}]:
            yield call("clone", device, self=a, **suffix)
            yield call("empty_like", device, True, self=a, **suffix)
            yield call("zeros_like", device, self=a, **suffix)
        yield call("view.dtype", device, self=a, dtype=dtype(R.choice(STORED)))
        yield call("resize_", "cpu", True, self=T(size, a["dtype"]), size=R.choice([[], [2], [3, 7], [0], [2, -1]]))
        yield call("repeat", device, self=a, repeats=[R.choice([0, 1, 2, 3]) for _ in range(max(rank + R.choice([0, 0, 1, -1]), 0))])
        yield call("flip", "cpu", self=a, dims=some_dims(rank))
        rolled = some_dims(rank)
        yield call("roll", "cpu", self=a, shifts=[R.choice([-1, 1, 2, 7]) for _ in rolled] or [1], dims=rolled)
        for name in ["triu", "tril"]:
            yield call(name, self=a, diagonal=R.choice([-1, 0, 1]))


def concatenations():
    for _ in range(80):
        device = R.choice(["meta", "cpu"])
        base, kind = R.choice(SHAPES), R.choice(COMPUTED)
        rank = len(base)
        dim = a_dim(rank)
        parts = []
        for _ in range(R.randrange(1, 4)):
            size = list(base)
            if size and R.random() < 0.5:
                size[dim if -rank <= dim < rank else 0] = R.choice([0, 1, 2])
            if R.random() < 0.1:
                size = R.choice([[0], [2, 2]])
            parts.append(T(size, kind if R.random() < 0.7 else R.choice(COMPUTED), any_layout()))
        yield call("cat", device, tensors=parts, dim=dim)
        yield call("cat.out", tensors=parts, dim=dim, out=out_for(base, COMPUTED))
        yield call("stack", device, tensors=parts, dim=a_dim(rank + 1))
        same = [T(base, kind, any_layout()) for _ in range(3)]
        yield call("stack", device, tensors=same, dim=a_dim(rank + 1))
        yield call("stack.out", device, tensors=same, dim=a_dim(rank + 1), out=T([0], kind))
    yield call("cat", tensors=[], dim=0)
    yield call("stack", tensors=[], dim=0)


def an_index(length, size, kind="int64"):
    count = 1
    for s in size:
        count *= s
    flat = [R.randrange(-length, length) if kind == "int64" and length else 0 for _ in range(count)]
    return T(size, kind, value=flat)


def indexing():
    for _ in range(120):
        size = R.choice([[4], [3, 4], [2, 3, 4], [2, 0, 3], [2, 3, 4, 5], []])
        a = T(size, R.choice(COMPUTED), R.choice(["contiguous", "permuted", "stepped"]))
        rank = len(size)
        dim = a_dim(rank)
        length = size[dim] if -rank <= dim < rank else 1
        shape = R.choice([[2], [2, 2], [1], [], [0], [3]])
        indices = []
        d = 0
        while d < rank:
            kind = R.random()
            if kind < 0.45:
                indices.append(None)
            elif kind < 0.9 or d + 1 >= rank:
                fits = shape if R.random() < 0.8 else R.choice([[1], [2, 1], [3]])
                indices.append(an_index(size[d], fits))
            else:
                mask = size[d : d + 2] if R.random() < 0.9 else [1, 1]
                indices.append(T(mask, "bool"))
                d += 1
            d += 1
        if R.random() < 0.05:
            indices += [an_index(1, [1])] * 2
        if any(i is not None for i in indices):
            yield call("index.Tensor", "cpu", self=a, indices=indices)
            if not any(i and i["dtype"] == "bool" for i in indices):
                yield call("index.Tensor", self=a, indices=indices)
            values = T(R.choice([[], [1], shape]), a["dtype"] if R.random() < 0.9 else "float32")
            repeated = {"accumulate": R.random() < 0.5}
            yield call("index_put", "cpu", self=a, indices=indices, values=values, **repeated)
            yield call("index_put_", "cpu", self=a, indices=indices, values=values, **repeated)
        # The index of these must not be negative.
        length = max(length, 1)
        inner = [R.randrange(s + 1) if R.random() < 0.3 else s for s in size] or [1]
        if R.random() < 0.1:
            inner = [2, 2]
        count = 1
        for s in inner:
            count *= s
        index = T(inner, R.choice(["int64", "int64", "int64", "int32", "float32"]), value=[R.randrange(length) for _ in range(count)])
        same = T(inner, a["dtype"])
        yield call("gather", "cpu" if 0 not in size else "meta", self=a, dim=dim, index=index)
        yield call("scatter.src", self=a, dim=dim, index=index, src=R.choice([same, T([1], a["dtype"])]))
        yield call("scatter.value", self=a, dim=dim, index=index, value=1)
        yield call("scatter.reduce", self=a, dim=dim, index=index, src=same, reduce=R.choice(["add", "multiply", "max"]))
        yield call("scatter_add_", self=a, dim=dim, index=index, src=R.choice([same, T(inner, "float32")]))
        picks = V([R.randrange(length) for _ in range(R.randrange(4))] or [0], R.choice(["int64", "int32", "int64", "float32"]))
        if 0 not in size:
            yield call("index_select", "cpu", self=a, dim=dim, index=picks)
        source = list(size)
        if source and -rank <= dim < rank:
            source[dim] = len(picks["value"])
        yield call("index_add", self=a, dim=dim, index=picks, source=T(source, a["dtype"] if R.random() < 0.9 else "int64"))
        yield call("nonzero", "cpu", self=a)
        yield call("nonzero_numpy", "cpu", self=a)
        if rank and 0 not in size and -rank <= dim < rank:
            start, step, position = R.randrange(length), R.choice([1, 2]), R.randrange(-length, length)
            part = T([s for i, s in enumerate(size) if i != dim % rank], a["dtype"])
            yield call("select_backward", "cpu", grad_output=part, input_sizes=size, dim=dim, index=position)
            cut = list(size)
            cut[dim] = (length - start + step - 1) // step
            yield call("slice_backward", "cpu", grad_output=T(cut, a["dtype"]), input_sizes=size, dim=dim, start=start, end=length, step=step)
            cut[dim] = 1
            zeros = T(cut, value=[0] * torch.Size(cut).numel(), dtype="int64")
            yield call("value_selecting_reduction_backward", "cpu", grad=T(cut, a["dtype"]), dim=dim, indices=zeros, sizes=size, keepdim=True)


    yield from indexing_nothing()


def indexing_nothing():
    """A tensor without elements whose places an index names. What the original says to that depends on
    the operator and on the number of dimensions."""

    def places(size, value):
        return T(size, "int64", value=[value] * torch.Size(size).numel())

    def ones(size, kind="float32"):
        return T(size, kind, value=[1] * torch.Size(size).numel())

    for picks in [V([0]), V([0], "int32"), V([5, -1]), V([], "int64")]:
        count = len(picks["value"])
        for name in ["index_add", "index_add_"]:
            yield call(name, "cpu", self=ones([0]), dim=0, index=picks, source=ones([count]))
            yield call(name, "cpu", self=ones([0, 3]), dim=0, index=picks, source=ones([count, 3]))
            yield call(name, "cpu", self=ones([0, 3]), dim=1, index=picks, source=ones([0, count]))
            yield call(name, "cpu", self=ones([2, 0, 3]), dim=-2, index=picks, source=ones([2, count, 3]), alpha=2)
    # These are checked before.
    for index, source in [
        (T([1], "float32", value=[0]), ones([1, 3])),
        (places([1, 1], 0), ones([1, 3])),
        (V([0]), ones([1, 3], "float64")),
        (V([0, 0]), ones([1, 3])),
        (V([0]), ones([1, 4])),
        (V([0]), ones([3])),
    ]:
        yield call("index_add", "cpu", self=ones([0, 3]), dim=0, index=index, source=source)
    for size, picked in [([0], [1]), ([0, 3], [1, 3]), ([0, 3], [1, 0])]:
        a, index, source = ones(size), places(picked, 0), ones(picked)
        yield call("gather", "cpu", self=a, dim=0, index=index)
        yield call("scatter.src", "cpu", self=a, dim=0, index=index, src=source)
        yield call("scatter.value", "cpu", self=a, dim=0, index=index, value=1)
        yield call("scatter_add_", "cpu", self=a, dim=0, index=index, src=source)


def softmaxes():
    for _ in range(40):
        a = T(R.choice(SHAPES), R.choice(FLOATS + ["int64", "float16"]), any_layout())
        dim = a_dim(len(a["size"]))
        for name in ["softmax.int", "log_softmax.int"]:
            yield call(name, self=a, dim=dim, dtype=R.choice([None, dtype("float64")]))
        for name in ["_softmax", "_log_softmax"]:
            yield call(name, self=a, dim=dim, half_to_float=False)
        for name in ["_softmax_backward_data", "_log_softmax_backward_data"]:
            yield call(name, grad_output=a, output=a, dim=dim, input_dtype=dtype(a["dtype"]))


def losses():
    for _ in range(60):
        n, c = R.choice([1, 3]), R.choice([2, 4])
        reduction = R.choice([0, 1, 2])
        lead = R.choice([[], [n], [n], [n], [n, 2], [n, 2, 3], [n, 2, 2, 2]])
        size = [lead[0], c, *lead[1:]] if lead else [c]
        target = T(lead if R.random() < 0.9 else [2], "int64", value=None)
        labels = [R.randrange(c) for _ in range(torch.Size(target["size"]).numel())]
        if labels and R.random() < 0.4:
            labels[0] = -100
        target["value"] = labels
        weight = R.choice([None, None, T([c], "float64", value=[0.5 + i for i in range(c)]), T([c + 1], "float64")])
        logits = T(size, "float64", R.choice(["contiguous", "contiguous", "permuted"]))
        shared = dict(target=target, weight=weight, reduction=reduction)
        for smoothing in [0.0, 0.1]:
            yield call("cross_entropy_loss", "cpu", self=logits, label_smoothing=smoothing, **shared)
        yield call("cross_entropy_loss", "cpu", self=logits, ignore_index=1, **shared)
        soft = dict(shared, target=T(size, "float64", value=[0.1 * (i % 7) for i in range(torch.Size(size).numel())]))
        yield call("cross_entropy_loss", "cpu", self=logits, label_smoothing=R.choice([0.0, 0.1]), **soft)
        yield call("nll_loss_nd", "cpu", self=logits, **shared)
        if len(size) <= 2:
            yield call("nll_loss_forward", self=logits, ignore_index=-100, **shared)
            grad = T([] if reduction or len(size) == 1 else [size[0]], "float64")
            yield call("nll_loss_backward", grad_output=grad, self=logits, ignore_index=-100, total_weight=T([], "float64"), **shared)
            yield call("nll_loss", "cpu", self=logits, **shared)
        if len(size) == 4:
            yield call("nll_loss2d", "cpu", self=logits, **shared)
    for a, b in pairs(40, FLOATS):
        reduction = R.choice([0, 1, 2])
        for device in ["meta", "cpu"]:
            yield call("mse_loss", device, self=a, target=b, reduction=reduction)
            yield call("l1_loss", device, self=a, target=b, reduction=reduction)
        third = R.choice([None, T(b["size"], "float64")])
        options = dict(weight=third, pos_weight=R.choice([None, third]), reduction=reduction)
        yield call("binary_cross_entropy_with_logits", "cpu", self=a, target=b, **options)
        yield call("mse_loss_backward", "cpu", grad_output=T([], a["dtype"]), self=a, target=b, reduction=reduction)


def with_own_choices(make_calls):
    """Leaves the random choices of all other families as they are without this one."""

    def calls():
        state = R.getstate()
        R.seed(make_calls.__name__)
        result = list(make_calls())
        R.setstate(state)
        return result

    calls.__name__ = make_calls.__name__
    return calls


def an_image_size(batch=True):
    n, c, h, w = R.choice([1, 2, 3]), R.choice([1, 2, 4, 6]), R.randrange(3, 9), R.randrange(3, 9)
    return [n, c, h, w] if batch else [c, h, w]


def an_image_layout():
    return R.choice(["contiguous", "contiguous", "channels_last", "permuted", "stepped", "expanded"])


def one_or_each(choices, dims):
    """A number for all dimensions, or one for each."""
    return [R.choice(choices) for _ in range(R.choice([1, dims, dims]))]


@with_own_choices
def convolutions():
    for _ in range(260):
        dims = R.choice([1, 2, 2])
        kind = R.choice(FLOATS)
        groups = R.choice([1, 1, 2, 3])
        per_group, out_per_group = R.choice([1, 1, 2, 3]), R.choice([1, 2, 3])
        weight = [groups * out_per_group, per_group] + [R.randrange(1, 4) for _ in range(dims)]
        size = [R.choice([1, 2, 3]), groups * per_group] + [R.randrange(3, 9) for _ in range(dims)]
        options = {
            "stride": one_or_each([1, 1, 2, 3], dims),
            "padding": one_or_each([0, 0, 1, 2], dims),
            "dilation": one_or_each([1, 1, 2], dims),
            "groups": groups,
        }
        mistake = R.random()
        if mistake < 0.03:
            size[1] += 1
        elif mistake < 0.05:
            options["stride"] = [0]
        elif mistake < 0.07:
            options["padding"] = [-1]
        elif mistake < 0.09:
            options["dilation"] = R.choice([[0], [-1], [1] * 4])
        elif mistake < 0.11:
            options["groups"] = R.choice([0, -1, 5])
        elif mistake < 0.14:
            weight[-1] = 0
        elif mistake < 0.18:
            size[R.choice([0, 1])] = 0
        elif mistake < 0.20:
            size[-1] = 0
        elif mistake < 0.23:
            size = R.choice([size[2:], [1] + size])
        layout = an_image_layout if dims == 2 else any_layout
        x, w = T(size, kind, layout()), T(weight, R.choice([kind] * 20 + ["float32"]), layout())
        bias = R.choice([None, T([weight[0]], kind), T([weight[0]], kind, "stepped")])
        if bias and R.random() < 0.04:
            bias = R.choice([T([weight[0] + 1], kind), T([weight[0], 1], kind), T([weight[0]], "float64")])
        name = f"conv{dims}d"
        without_batch = dict(x, size=x["size"][1:], stride=x["stride"][1:])
        given = R.choice([x, x, without_batch])
        yield call(name, "cpu", input=given, weight=w, bias=bias, **options)
        for padding in ["same", "valid", R.choice(["same", "full"])]:
            stride = R.choice([[1], [1], options["stride"]])
            settings = dict(options, padding=padding, stride=stride)
            yield call(f"{name}.padding", "cpu", input=given, weight=w, bias=bias, **settings)
        yield call("_convolution_mode", "cpu", input=x, weight=w, bias=bias, **dict(options, padding="same", stride=[1]))
        full = dict(options, transposed=False, output_padding=[0])
        yield call("convolution", "cpu", input=x, weight=w, bias=bias, **full)
        cudnn = dict(benchmark=False, deterministic=False, cudnn_enabled=True)
        yield call("_convolution", "cpu", input=x, weight=w, bias=bias, **full, **cudnn, allow_tf32=True)
        yield call("_convolution.deprecated", "cpu", input=x, weight=w, bias=bias, **full, **cudnn)
        try:
            shape = lambda spec: torch.zeros(spec["size"], dtype=torch.float32)
            grad = list(torch.convolution(shape(x), shape(w), None, **full).shape)
        except RuntimeError:
            grad = size
        any_grad = lambda size: T(size, kind, layout() if len(size) == dims + 2 else "contiguous")
        grad, wrong = any_grad(grad), any_grad([length + (R.random() < 0.01) for length in grad])
        mask = [R.random() < 0.8 for _ in range(3)]
        backward = dict(full, bias_sizes=[weight[0]], output_mask=mask)
        # The original does not look at the size for the gradient of the bias alone, or with groups.
        given = wrong if any(mask[:2]) and groups == 1 else grad
        yield call("convolution_backward", "cpu", grad_output=given, input=x, weight=w, **backward)
        ggs = {"ggI": R.choice([None, x, x]), "ggW": R.choice([None, w, w]), "ggb": R.choice([None, T([weight[0]], kind)])}
        yield call("_convolution_double_backward", "cpu", **ggs, gO=grad, weight=w, self=x, **full, output_mask=[True] * 3)


@with_own_choices
def poolings():
    for _ in range(200):
        size = an_image_size(R.random() < 0.8)
        kind = R.choice(FLOATS)
        kernel = one_or_each([1, 2, 2, 3], 2)
        largest = min(kernel) // 2
        stride = R.choice([[], [], one_or_each([1, 2, 3], 2)])
        padding = one_or_each([0, largest], 2)
        dilation = one_or_each([1, 1, 2], 2)
        mistake = R.random()
        if mistake < 0.03:
            kernel = R.choice([[0], [2, 2, 2], [9], []])
        elif mistake < 0.06:
            stride = R.choice([[0], [-1], [1, 1, 1]])
        elif mistake < 0.09:
            padding = R.choice([[-1], [5], [0, 0, 0]])
        elif mistake < 0.11:
            dilation = R.choice([[0], [-1], [1, 1, 1]])
        elif mistake < 0.17:
            size[R.randrange(len(size))] = 0
        elif mistake < 0.19:
            size = R.choice([size[1:], [1, *size], size[2:]])
        layout = an_image_layout() if len(size) == 4 else any_layout()
        x = T(size, kind, layout)
        ceil = R.random() < 0.4
        options = dict(kernel_size=kernel, stride=stride, padding=padding, ceil_mode=ceil)
        average = dict(options, count_include_pad=R.random() < 0.5, divisor_override=R.choice([None, None, 3, -2, 0]))
        largest = dict(options, dilation=dilation)
        yield call("max_pool2d", "cpu", self=x, **largest)
        for device in ["meta", "cpu"]:
            yield call("max_pool2d_with_indices", device, self=x, **largest)
            yield call("avg_pool2d", device, self=x, **average)
        # Every element is another one, so that there is only one largest.
        elements = R.sample(range(200), max(torch.Size(size).numel(), 1)) if torch.Size(size).numel() < 200 else None
        if elements:
            yield call("max_pool2d_with_indices", "cpu", self=T(size, kind, value=elements), **largest)
        # The gradients, for sizes and places that PyTorch has found.
        for name, settings in [("max_pool2d_with_indices", largest), ("avg_pool2d", average)]:
            result = run_call(call(name, "cpu", self=x, **settings)).get("results")
            shape = result[0]["size"] if result else size
            if R.random() < 0.05:
                shape = [*shape[:-1], shape[-1] + 1]
            grad = T(shape, kind if R.random() < 0.95 else "float32", an_image_layout() if len(shape) == 4 else any_layout())
            settings = dict(settings, grad_output=grad, self=x)
            if name == "avg_pool2d":
                for device in ["meta", "cpu"]:
                    yield call("avg_pool2d_backward", device, **settings)
            elif result:
                places = result[1]["values"]
                for device in ["meta", "cpu"]:
                    indices = T(result[1]["size"], "int64", value=places)
                    yield call("max_pool2d_with_indices_backward", device, **settings, indices=indices)
        target = R.choice([[1, 1], [2, 3], [3, 1], [7, 5], [1], [0, 2], [2, 2, 2], [-1, 2], size[-2:]])
        for name in ["adaptive_avg_pool2d", "_adaptive_avg_pool2d"]:
            if name[0] == "a" or min(target) >= 0:
                yield call(name, "cpu", self=x, output_size=target)
        if len(target) == 2 and min(target) >= 0:
            yield call("adaptive_avg_pool2d.out", "cpu", self=x, output_size=target, out=out_for(size, [kind, kind, "float32"]))
            grad = T([*size[:-2], *target], kind, any_layout())
            # Without elements in the input, the original writes outside its memory.
            if len(size) in (3, 4) and 0 not in size:
                yield call("_adaptive_avg_pool2d_backward", "cpu", grad_output=grad, self=x)


@with_own_choices
def batch_norms():
    for _ in range(200):
        n, c = R.choice([1, 2, 3, 5]), R.choice([1, 2, 3, 6])
        size = [n, c, *R.choice([[], [4], [3, 4], [3, 4], [2, 3, 2]])]
        kind = R.choice(FLOATS)
        if R.random() < 0.08:
            size[R.randrange(len(size))] = 0
            c = size[1]
        layout = an_image_layout() if len(size) == 4 else any_layout()
        x = T(size, kind, layout)

        def each(first, layouts=("contiguous", "contiguous", "stepped"), count=c):
            count += R.random() < 0.02
            return T([count], kind, R.choice(layouts)) if first is None else T([count], kind, value=[first + 0.25 * i for i in range(count)])

        weight, bias = R.choice([None, each(None), each(None)]), R.choice([None, each(None), each(None)])
        training = R.random() < 0.6
        has_running = R.random() < (0.7 if training else 0.95)
        mean, var = (each(-0.5), each(0.5)) if has_running else (None, None)
        settings = dict(training=training, momentum=R.choice([0.1, 0.0, 1.0, 0.7]), eps=R.choice([1e-5, 1e-3, 0.5]))
        inputs = dict(input=x, weight=weight, bias=bias, running_mean=mean, running_var=var)

        def changing(name, **arguments):
            result = call(name, "cpu", **arguments)
            return result | ({"changes": ["running_mean", "running_var"]} if has_running else {})

        yield changing("batch_norm", **inputs, **settings, cudnn_enabled=True)
        index = changing("_batch_norm_impl_index", **inputs, **settings, cudnn_enabled=True)
        # Without elements, nobody writes to the statistics.
        yield index | ({"without_values": True} if 0 in size else {})
        # The original does not check the sizes in these.
        if any(t and t["size"] != [c] for t in (weight, bias, mean, var)) or (c == 0 or (not training and not has_running)):
            continue
        yield changing("native_batch_norm", **inputs, **settings)
        outs = {name: out_for([c], [kind]) if training else T([0], kind) for name in ["save_mean", "save_invstd"]}
        yield changing("native_batch_norm.out", **inputs, **settings, out=out_for(size, [kind]), **outs)
        if 0 in size:
            continue
        saved = dict(save_mean=each(-0.25), save_invstd=each(0.75)) if training else dict(save_mean=T([0], kind), save_invstd=T([0], kind))
        if any(t["size"] not in ([c], [0]) for t in saved.values()):
            continue
        del inputs["bias"]
        mask = [R.random() < 0.8 for _ in range(3)]
        grad = T(size, kind, R.choice([layout, "contiguous"]))
        yield call("native_batch_norm_backward", "cpu", grad_out=grad, **inputs, **saved, train=training, eps=settings["eps"], output_mask=mask)


def sorting():
    for _ in range(50):
        a = T(R.choice(SHAPES), R.choice(STORED), any_layout())
        dim = a_dim(len(a["size"]))
        yield call("sort", self=a, dim=dim, descending=True)
        yield call("sort.stable", self=a, stable=True, dim=dim)
        yield call("topk", self=a, k=R.choice([0, 1, 2, 4]), dim=dim)


def factories():
    kinds = [None] + [dtype(name) for name in STORED]
    for size in SHAPES + [[2, -1]]:
        for device in ["cpu", "meta"]:
            kind = R.choice(kinds)
            place = {"device": {"device": device}}
            for name in ["zeros", "ones"]:
                yield call(name, device, size=size, dtype=kind, **place)
            yield call("empty.memory_format", device, True, size=size, dtype=kind, memory_format={"format": "channels_last"}, **place)
            yield call("empty.memory_format", device, True, size=size, dtype=kind, **place)
            for fill in [1, 1.5, True, -1]:
                yield call("full", device, size=size, fill_value=fill, dtype=R.choice([None, kind]), **place)
            yield call("rand", device, True, size=size, **place)
            yield call("randn", device, True, size=size, dtype=dtype("float64"), **place)
            yield call("randint", device, True, high=5, size=size, **place)
            yield call("randint.low", device, True, low=R.choice([0, 7]), high=5, size=size, **place)
            yield call("normal.float_float", device, True, mean=0.0, std=R.choice([1.0, -1.0]), size=size, **place)
        a = T(size, R.choice(STORED), any_layout()) if -1 not in size else T([2])
        for name in ["zeros_like", "ones_like", "rand_like", "randn_like", "empty_like"]:
            yield call(name, self=a, dtype=R.choice([None, dtype("float64")]))
        yield call("full_like", self=a, fill_value=3)
        for name in ["new_empty", "new_zeros"]:
            yield call(name, self=a, size=[2, 3])
        yield call("fill.Scalar", "cpu", self=a, value=3)
        yield call("fill_.Tensor", "cpu", self=T(a["size"], a["dtype"]), value=T(R.choice([[], [1]]), "float32"))
        yield call("zero_", "cpu", self=T(a["size"], a["dtype"], R.choice(["contiguous", "stepped"])))
        for p in [0.3, 1.5]:
            yield call("bernoulli.p", "cpu", True, self=a, p=p)
            yield call("bernoulli_.float", "cpu", True, self=T(a["size"], a["dtype"]), p=p)
        yield call("uniform_", "cpu", True, self=T(a["size"], a["dtype"]), from_=R.choice([0.0, 2.0]), to=1.0)
        yield call("random_.from", "cpu", True, self=T(a["size"], a["dtype"]), from_=R.choice([0, 9, -3]), to=R.choice([5, None, 300]))
        yield call("dropout", input=a, p=R.choice([0.0, 0.5, 1.0, 1.5]), train=R.random() < 0.8)
    for start, end, step in [(0, 5, 1), (1, 5, 2), (5, 0, -1), (0, 1, 0.3), (0, 5, 0), (0, 5, -1), (0.5, 3, 1), (2, 2, 1), (0, INF, 1)]:
        for kind in [None, dtype("float32"), dtype("int64"), dtype("int32")]:
            if kind == dtype("int64") and 0 < abs(step) < 1:
                continue  # The step becomes 0 and PyTorch divides by it, which ends the process on x86.
            for device in ["cpu", "meta"]:
                yield call("arange.start_step", device, start=start, end=end, step=step, dtype=kind, device={"device": device})
    for n in [0, 1, 4, -1]:
        yield call("randperm", "cpu", True, n=n)
        for device in ["cpu", "meta"]:
            place = {"device": {"device": device}}
            yield call("arange", device, end=n, **place)
            yield call("eye", device, n=n, **place)
            yield call("eye.m", device, n=n, m=3, dtype=dtype("int64"), **place)
            yield call("linspace", device, start=0, end=1, steps=n, **place)
            yield call("scalar_tensor", device, s=n, **place)


def conversions():
    for _ in range(60):
        a = T(R.choice(SHAPES), R.choice(STORED), any_layout())
        format = R.choice([None, {"format": R.choice(["preserve_format", "contiguous_format", "channels_last"])}])
        options = dict(copy=R.random() < 0.3, memory_format=format)
        yield call("to.dtype", "cpu", self=a, dtype=dtype(R.choice(STORED)), **options)
        yield call("to.dtype_layout", "cpu", self=a, dtype=R.choice([None, dtype("float64")]), **options)
        yield call("to.other", "cpu", self=a, other=T([1], R.choice(STORED)), **options)
        yield call("to.device", "cpu", True, self=a, device={"device": R.choice(["cpu", "meta"])}, dtype=dtype("float32"), **options)
        yield call("_to_copy", "cpu", self=a, dtype=R.choice([None, dtype("int32")]), memory_format=format)
        yield call("item", "cpu", self=a)
        yield call("copy", "cpu", self=a, src=T(R.choice([a["size"], [], [1], [2]]), R.choice(STORED)))
        plain = T(a["size"], a["dtype"], R.choice(["contiguous", "permuted", "stepped", "expanded"]))
        for device in ["cpu", "meta"]:
            yield call("copy_", device, self=plain, src=T(R.choice([a["size"], [], [1], [2]]), R.choice(STORED)))
    for a, b in pairs(40):
        yield call("equal", "cpu", self=a, other=dict(a) if R.random() < 0.5 else b)
        yield call("isclose", "cpu", self=a, other=dict(b, dtype=a["dtype"]), rtol=R.choice([0.5, 0.0, -1.0]), equal_nan=R.random() < 0.5)
        yield call("allclose", "cpu", self=a, other=R.choice([a, b]))
    for _ in range(20):
        classes = R.choice([-1, 5, 2])
        yield call("one_hot", "cpu", self=V(R.choice([[0, 1, 4], [[0], [3]], 2])), num_classes=classes)
        yield call("multinomial", "cpu", True, self=T(R.choice([[4], [2, 4], [2, 2, 2], []]), "float32", value=None) | {"value": [0.25] * 8, "offset": 0},
                   num_samples=R.choice([1, 3, 5, 0]), replacement=R.random() < 0.5)  # fmt: skip


def backwards():
    for _ in range(30):
        size = R.choice([[3], [2, 3], [2, 3, 4]])
        dim = R.randrange(-len(size), len(size))
        a = T(size, "float64")
        yield call("cumprod_backward", "cpu", grad=a, input=T(size, "float64", value=[1.0 + 0.1 * (i % 5) for i in range(torch.Size(size).numel())]),
                   dim=dim, output=a)  # fmt: skip
        index = V([R.randrange(size[dim]) for _ in range(2)])
        part = list(size)
        part[dim] = 2
        yield call("index_select_backward", "cpu", grad=T(part, "float64"), self_sizes=size, dim=dim, index=index)
        full = T(size, "int64", value=[R.randrange(size[dim]) for _ in range(torch.Size(size).numel())])
        yield call("gather_backward", "cpu", grad=a, self=a, dim=dim, index=full, sparse_grad=False)
        square = [3, 4]
        yield call("diagonal_backward", "cpu", grad_output=T([3], "float64"), input_sizes=square, offset=0, dim1=0, dim2=1)


def others():
    """Operators that the families above miss."""
    for _ in range(12):
        size = R.choice([[3], [2, 3], [2, 3, 4], [], [0]])
        a = T(size, R.choice(FLOATS), any_layout())
        yield call("log_sigmoid", "cpu", self=a)
        yield call("log_sigmoid_forward", "cpu", self=a)
        same = T(size, a["dtype"])
        yield call("log_sigmoid_backward", grad_output=same, self=a, buffer=same)
        yield call("conj", self=a)
        yield call("ger", self=T([3]), vec2=T([2]))
        yield call("where", "cpu", condition=T(size, "bool"))
        yield call("norm.Scalar", self=a, p=R.choice([1, 2, INF]))
        yield call("norm.ScalarOpt_dtype", self=a, p=2, dtype=dtype("float64"))
        yield call("norm.ScalarOpt_dim_dtype", self=a, p=2, dim=some_dims(len(size)), keepdim=False, dtype=dtype("float64"))
        yield call("arange.start", "cpu", start=1, end=4)
        yield call("split.sizes", "cpu", self=T([3, 2]), split_size=R.choice([[1, 2], [3], [1]]), dim=0)
        yield call("fill.Tensor", "cpu", self=a, value=V(2.0, "float32"))
        yield call("bernoulli", "cpu", True, self=T(size, value=[0.5] * 100))
        yield call("bernoulli_.Tensor", "cpu", True, self=T(size, "int64"), p=T(size, value=[0.5] * 100))
        for n in ["Tensor_Tensor", "Tensor_Scalar", "Scalar_Tensor"]:
            low, high = [V(1.0, "float32") if part == "Tensor" else 1.0 for part in n.split("_")]
            yield call(f"linspace.{n}", "cpu", start=low, end=high, steps=3)
            yield call(f"linspace.{n}_out", "cpu", start=low, end=high, steps=3, out=T([0]))
        yield call("linspace.Tensor_Scalar", "cpu", start=T([1]), end=1, steps=3)
        positive = T(size, a["dtype"], value=[0.5] * 100)
        for device in ["cpu", "meta"]:
            yield call("normal.Tensor_float", device, True, mean=a, std=R.choice([1.0, -1.0]))
            yield call("normal.float_Tensor", device, True, mean=1.0, std=positive)
            yield call("normal.Tensor_Tensor", device, True, mean=a, std=R.choice([positive, T([1], value=[0.5])]))
        yield call("normal.float_Tensor", "cpu", True, mean=1.0, std=T([3], value=[0.5, -0.5, 1.0]))
        yield call("empty_strided", "cpu", True, size=[2, 3], stride=R.choice([[3, 1], [1, 2], [4, 2], [1]]))
        yield call("random_", "cpu", True, self=T(size, R.choice(COMPUTED)))
        yield call("random_.to", "cpu", True, self=T(size, R.choice(COMPUTED)), to=R.choice([0, 1, 7, 300]))
        yield call("detach_", "cpu", self=T(size))
        yield call("dropout_", "cpu", True, self=T(size), p=0.5, train=True)
        n, c, h, w = R.choice([1, 2]), 3, 2, R.choice([1, 2])
        image, places = T([n, c, h, w], "float64", any_layout()), [n, h, w + R.choice([0, 0, 0, 1])]
        target = T(places, "int64", value=[R.randrange(c) for _ in range(torch.Size(places).numel())])
        reduction = R.choice([0, 1, 2])
        options = dict(target=target, weight=R.choice([None, T([c], "float64")]), reduction=reduction, ignore_index=-100)
        yield call("nll_loss2d_forward", "cpu", self=image, **options)
        grad = T(R.choice([places if reduction == 0 else [], [1, 2]]), "float64")
        yield call("nll_loss2d_backward", grad_output=grad, self=image, total_weight=T([], "float64"), **options)
        length, size_, step = R.choice([4, 7]), R.choice([1, 2, 3]), R.choice([1, 2])
        windows = (length - size_) // step + 1
        yield call("unfold_backward", "cpu", grad_in=T([2, windows, 3, size_], "float64"), input_sizes=[2, length, 3], dim=R.choice([1, -2]), size=size_, step=step)
        for name in ["scatter.value_reduce", "scatter.reduce"]:
            source = {"value": 2} if "value" in name else {"src": T([2, 2])}
            index = T([2, 2], "int64", value=[0, 1, 1, 0])
            yield call(name, "cpu", self=T([3, 2]), dim=0, index=index, reduce=R.choice(["add", "multiply"]), **source)
        yield call("_index_put_impl_", "cpu", self=T([3, 2]), indices=[V([0, 2])], values=T([2]))
        yield call("scatter_add", "cpu", self=T([3, 2]), dim=0, index=V([[0, 1], [1, 0]]), src=T([2, 2]))
        yield call("_reshape_alias", self=T([2, 3]), size=[3, 2], stride=[2, 1])
        for device in ["cpu", "meta"]:
            out = lambda: T(R.choice([[0], [2, 3], [4]]), R.choice(COMPUTED), any_layout())
            shape = R.choice([[2, 3], [0], []])
            yield call("arange.out", device, end=R.choice([4, 2.5, 0]), out=out())
            yield call("arange.start_out", device, start=1, end=R.choice([4, 2.5]), step=R.choice([1, 0.5]), out=T([0], "float32"))
            yield call("eye.out", device, n=R.choice([3, 0]), out=out())
            yield call("eye.m_out", device, n=R.choice([3, -1]), m=2, out=out())
            yield call("full.out", device, size=shape, fill_value=R.choice([1, 2.5]), out=T([0], "float32"))
            yield call("linspace.out", device, start=0, end=1, steps=R.choice([4, 1, 0]), out=T([0], "float32"))
            yield call("empty.out", device, True, size=shape, out=out())
            for name in ["ones.out", "zeros.out"]:
                yield call(name, device, size=shape, out=out())
            for name in ["rand.out", "randn.out"]:
                yield call(name, device, True, size=shape, out=T([0], R.choice(FLOATS)))
            yield call("randint.out", device, True, high=5, size=shape, out=out())
            yield call("randint.low_out", device, True, low=1, high=5, size=shape, out=out())
            yield call("normal.float_float_out", device, True, mean=0.0, std=1.0, size=shape, out=T([0], R.choice(FLOATS)))
        yield call("randperm.out", "cpu", True, n=R.choice([4, 0, -1]), out=T([0], R.choice(["int64", "int32", "uint8"])))


def with_own_numbers(seed):
    """Lets a family choose its calls without changing the choices of the others."""

    def decorate(make_calls):
        @functools.wraps(make_calls)
        def calls():
            state = R.getstate()
            R.seed(seed)
            result = list(make_calls())
            R.setstate(state)
            return result

        return calls

    return decorate


def a_mask(count):
    return [R.random() < 0.7 for _ in range(count)]


@with_own_numbers(15)
def normalizations():
    shapes = [[2, 3, 4], [2, 3], [4], [2, 1, 4], [5, 1], [1, 7], [2, 0, 3], [0, 3], [3, 0], [2, 3, 2, 3]]
    for _ in range(110):
        size, kind = R.choice(shapes), R.choice(FLOATS * 4 + ["int64"])
        over = size[R.randrange(len(size)) :]
        x = T(size, kind, any_layout())
        other = kind if R.random() < 0.95 else R.choice(FLOATS)
        weight = T(over, other, any_layout()) if R.random() < 0.7 else None
        bias = T(over if R.random() < 0.95 else [2], kind, any_layout()) if R.random() < 0.7 else None
        options = {"normalized_shape": over, "weight": weight, "bias": bias, "eps": R.choice([1e-5, 1e-5, 0.1])}
        yield call("layer_norm", "cpu", input=x, **options)
        yield call("native_layer_norm", "cpu", input=x, **options)
        ones = size[: len(size) - len(over)] + [1] * len(over)
        # The first operator returns them contiguous, and the original does not look.
        statistics = {"mean": T(ones, kind), "rstd": T(ones, kind)}
        grad = {"grad_out": T(size, kind, any_layout()), "input": x, "normalized_shape": over}
        wanted = [R.random() < 0.8, weight is not None and R.random() < 0.8, bias is not None and R.random() < 0.8]
        yield call("native_layer_norm_backward", "cpu", **grad, **statistics, weight=weight, bias=bias, output_mask=wanted)
    x = T([2, 3])
    for wrong in [[], [2], [3, 2], [1, 2, 3], [2, 3, 1]]:
        yield call("layer_norm", "cpu", input=x, normalized_shape=wrong)
    yield call("layer_norm", "cpu", input=T([]), normalized_shape=[1])
    yield call("layer_norm", "cpu", input=T([2, 3], "float16"), normalized_shape=[3], weight=T([3], "float64"))

    shapes = [[2, 4, 3], [2, 4], [1, 4, 2, 3], [2, 4, 3, 2], [2, 6, 2, 2], [3, 4, 1], [0, 4, 2], [2, 4, 0], [2, 0, 3], [1, 6, 1, 1]]
    for _ in range(110):
        size, kind = R.choice(shapes), R.choice(FLOATS * 4 + ["int64"])
        n, c, rest = size[0], size[1], torch.Size(size[2:]).numel()
        groups = R.choice([g for g in [1, 2, 3, 4, 6] if c % g == 0] * 4 + [0, 5, -1])
        x = T(size, kind, any_layout())
        other = kind if R.random() < 0.95 else R.choice(FLOATS)
        weight = T([c if R.random() < 0.95 else c + 1], other, any_layout()) if R.random() < 0.7 else None
        bias = T([c], kind, any_layout()) if R.random() < 0.7 else None
        options = {"weight": weight, "bias": bias, "eps": R.choice([1e-5, 1e-5, 0.1])}
        # The original computes `scale * x + (bias - scale * mean)`. If all elements of a group are the same, the
        # scale is large, and digits get lost: a weight of 1 and a bias of 0.75 give 0.74999.
        exactly = {"in_float64": True}
        yield call("group_norm", "cpu", input=x, num_groups=groups, **options) | exactly
        if groups < 1 or c % groups:
            continue
        x = T(size, kind, R.choice(["contiguous", "contiguous", "channels_last"]))
        numbers = {"N": n, "C": c, "HxW": rest, "group": groups}
        # Its caller has made the parameters contiguous, and the original does not look.
        plain = {"weight": weight and T(weight["size"], other), "bias": bias and T([c], kind), "eps": options["eps"]}
        yield call("native_group_norm", "cpu", input=x, **plain, **numbers) | exactly
        statistics = {"mean": T([n, groups], kind), "rstd": T([n, groups], kind)}
        weight = T([c], kind)  # Without it, the original has no model for the other gradients.
        grad = {"grad_out": dict(x), "input": x, **statistics, "weight": weight}
        # With channels last, the original writes the gradient of the input in any case, and crashes without one.
        wanted = [len(size) == 4 or R.random() < 0.7, *a_mask(2)]
        yield call("native_group_norm_backward", "cpu", **grad, **numbers, output_mask=wanted)
    yield call("group_norm", "cpu", input=T([4]), num_groups=1)
    yield call("native_group_norm", "cpu", input=T([2, 4, 3]), weight=None, bias=None, N=2, C=4, HxW=2, group=2, eps=1e-5)


@with_own_numbers(16)
def embeddings():
    for _ in range(120):
        rows, width, kind = R.choice([1, 4, 7]), R.choice([1, 3, 5, 0]), R.choice(FLOATS * 3 + ["int64", "bool"])
        size = R.choice([[], [1], [3], [6], [2, 3], [2, 2, 2], [0], [2, 0]])
        count = torch.Size(size).numel()
        index_type = R.choice(["int64"] * 6 + ["int32"] * 2 + ["float32", "uint8"])
        low, high = R.choice([(0, rows)] * 12 + [(-1, 1), (rows, rows + 1)])
        numbers = [R.randrange(low, high) for _ in range(count)]
        numbers = numbers if index_type != "uint8" else [abs(number) for number in numbers]
        indices = T(size, index_type, value=numbers)
        by_frequency, padding = R.random() < 0.3, R.choice([-1, -1, 0, rows - 1, rows])
        shared = {"indices": indices, "padding_idx": padding, "scale_grad_by_freq": by_frequency}
        yield call("embedding", "cpu", weight=T([rows, width], kind, any_layout()), **shared)
        # With numbers outside the table and `scale_grad_by_freq`, the original writes outside its memory.
        if by_frequency and (low, high) != (0, rows):
            continue
        grad = T([*size, width], R.choice(FLOATS), any_layout())
        yield call("embedding_dense_backward", "cpu", grad_output=grad, num_weights=rows, **shared)
        yield call("embedding_backward", "cpu", grad=grad, num_weights=rows, **shared, sparse=False)
    for wrong in [[4], [2, 3, 4], []]:
        yield call("embedding", "cpu", weight=T(wrong), indices=V([0, 1]))
    yield call("embedding_dense_backward", "cpu", grad_output=T([2, 3]), indices=V([0, 1, 1]), num_weights=4, padding_idx=-1, scale_grad_by_freq=False)


def an_attention():
    """The arguments of ``scaled_dot_product_attention``, most of which fit."""
    batch, heads, length, places, width = R.choice([1, 2]), R.choice([1, 2, 4]), R.choice([1, 3, 5]), R.choice([1, 4, 5]), R.choice([1, 2, 5])
    lead = R.choice([[batch, heads]] * 5 + [[heads], [], [1, batch, heads]])
    kind = R.choice(["float32", "float64"])
    layout = lambda: R.choice(["contiguous", "contiguous", "permuted", "stepped", "expanded"])
    options = {}
    key_lead = list(lead)
    if len(lead) == 2 and R.random() < 0.15:
        options["enable_gqa"] = True
        key_lead[1] = R.choice([1, 2, 4])
    values = width if R.random() < 0.9 else width + 1
    arguments = {
        "query": T([*lead, length, width], kind, layout()),
        "key": T([*key_lead, places, width], kind, layout()),
        "value": T([*key_lead, places, values], kind, layout()),
    }
    draw = R.random()
    if draw < 0.2:
        options["is_causal"] = True
    elif draw < 0.75:
        shape = R.choice([[length, places], [length, places], [1, places], [length, 1], [*lead, length, places], [*lead[:1], *[1] * len(lead[1:]), length, places]])
        mask = T(shape, R.choice(["bool", "bool", kind, "float32"]), layout())
        if mask["dtype"] == "bool" and R.random() < 0.5:
            # Some places of the query see nothing.
            seen = [R.random() < 0.6 and row % 3 != 1 for row in range(torch.Size(shape[:-1]).numel()) for _ in range(shape[-1])]
            mask = T(shape, "bool", value=seen)
        options["attn_mask"] = mask
    if R.random() < 0.3:
        options["scale"] = R.choice([0.5, 1.0, -0.7, 0.0])
    return arguments, options


@with_own_numbers(17)
def attentions():
    for _ in range(260):
        arguments, options = an_attention()
        yield call("scaled_dot_product_attention", "cpu", **arguments, **options, dropout_p=R.choice([0.0] * 5 + [0.3]))
        if R.random() < 0.3 or ("is_causal" in options and options.get("scale", 1.0) <= 0):
            yield call("_scaled_dot_product_attention_math", "cpu", **arguments, **options)
        if R.random() < 0.5 and arguments["query"]["size"][-1] == arguments["value"]["size"][-1] and "enable_gqa" not in options:
            mask = options.get("attn_mask", {"dtype": "float32"})
            size = arguments["query"]["size"]
            strides = [arguments[name]["stride"][-1:] for name in arguments]
            fits = len(size) == 4 and len(mask.get("size", size)) in (2, 4) and strides == [[1]] * 3
            if not fits or mask["dtype"] == "bool" or mask.get("stride", [1])[-1:] == [2]:
                continue
            yield call("_scaled_dot_product_flash_attention_for_cpu", "cpu", **arguments, **options)
            grads = {"grad_out": T(size, arguments["query"]["dtype"], any_layout()), "out": T(size, arguments["query"]["dtype"])}
            sums = T(size[:3], arguments["query"]["dtype"], value=[9.0 + i % 3 for i in range(torch.Size(size[:3]).numel())])
            options.setdefault("is_causal", False)
            yield call("_scaled_dot_product_flash_attention_for_cpu_backward", "cpu", **grads, **arguments, logsumexp=sums, dropout_p=0.0, **options)
    # What does not fit.
    q, k = T([2, 2, 3, 4]), T([2, 2, 5, 4])
    three = [T(x["size"][1:]) for x in (q, k)]
    seen = T([3, 5], "bool")
    good = {"query": q, "key": k, "value": k}
    for wrong in [
        good | {"attn_mask": T([2, 5], "bool")},
        good | {"attn_mask": T([5], "bool")},
        good | {"attn_mask": T([3, 5], "int64")},
        good | {"attn_mask": T([3, 5], "float64")},
        good | {"attn_mask": seen, "is_causal": True},
        good | {"attn_mask": T([2, 3, 5], "bool")},
        good | {"attn_mask": T([3, 2, 3, 5], "bool")},
        good | {"key": T([2, 2, 5, 3])},
        good | {"key": T([2, 2, 5, 4], "float64")},
        good | {"key": T([2, 1, 5, 4]), "value": T([2, 1, 5, 4])},
        good | {"key": T([2, 1, 5, 4]), "value": T([2, 2, 5, 4]), "enable_gqa": True},
        good | {"key": T([2, 3, 5, 4]), "value": T([2, 3, 5, 4]), "enable_gqa": True},
        good | {"key": T([1, 2, 5, 4]), "value": T([1, 2, 5, 4])},
        good | {"key": T([3, 2, 5, 4]), "value": T([3, 2, 5, 4])},
        good | {"dropout_p": 1.5},
        good | {"dropout_p": -0.5},
        good | {"dropout_p": 1.0},
        {"query": three[0], "key": three[1], "value": three[1], "attn_mask": seen, "is_causal": True},
        {"query": three[0], "key": three[1], "value": T([2, 4, 4])},
        {"query": T([4]), "key": T([4]), "value": T([4])},
        {"query": T([3, 4]), "key": T([5, 4]), "value": T([5, 4]), "enable_gqa": True},
        {"query": T([2, 2, 0, 4]), "key": k, "value": k},
        {"query": q, "key": T([2, 2, 0, 4]), "value": T([2, 2, 0, 6])},
        {name: T([2, 2, 3, 4], "int64") for name in ["query", "key", "value"]},
    ]:
        yield call("scaled_dot_product_attention", "cpu", **wrong)
    for size, dim in itertools.product([[4], [2, 3], [2, 3, 4], [2, 0]], [0, -1]):
        value = [R.choice(["-inf", "-inf", 0.5, 2.0]) for _ in range(torch.Size(size).numel())]
        value = [float(number) for number in value]
        yield call("_safe_softmax", "cpu", self=T(size, R.choice(FLOATS), value=[json_number(v) for v in value]), dim=dim)


def overlaps():
    """Tensors that share memory with another one or with themselves."""
    places = [([3, 4], [4, 1], 0), ([3, 4], [4, 1], 1), ([3, 4], [4, 1], 4), ([3, 4], [4, 1], 20),
              ([4, 3], [1, 4], 0), ([3, 4], [0, 1], 0), ([3, 4], [4, 0], 0), ([3, 4], [1, 1], 0),
              ([3, 4], [8, 2], 0), ([3, 4], [8, 2], 1), ([4], [1], 0), ([4], [1], 4), ([1], [1], 0),
              ([12], [1], 0), ([3, 1], [4, 1], 0), ([3, 4], [16, 1], 2), ([0], [1], 0)]  # fmt: skip

    def tensor(place, dtype, shares=None):
        size, stride, offset = place
        spec = {"size": size, "stride": stride, "offset": offset, "dtype": dtype}
        return spec | ({"shares": shares} if shares else {"storage": 60})

    unary = ["neg", "exp", "abs", "logical_not", "floor", "sqrt", "relu", "zero", "tril", "triu"]
    for own, other in itertools.product(places, places):
        d = R.choice(FLOATS)
        a, b = tensor(own, d), tensor(other, d, "self")
        device = R.choice(["meta", "meta", "cpu"])
        # What a kernel makes of memory that it reads and writes in one loop depends on the order of the
        # elements. For the operators that are not elementwise, that holds for the same place as well.
        unclear = own != other
        name = R.choice(unary)
        if hasattr(torch.ops.aten, name) and "out" in getattr(torch.ops.aten, name).overloads() and name not in ("zero", "relu"):
            yield call(f"{name}.out", R.choice(["meta", "cpu"]) if name in ("neg", "exp", "abs", "logical_not") else "meta", unclear, self=a, out=b)
        yield call("copy_", device, unclear, self=a, src=b)
        yield call("add_.Tensor", device, unclear, self=a, other=b)
        yield call("add.out", device, True, self=a, other=tensor(places[0], d, "self"), out=b)
        yield call("mul.out", device, unclear, self=tensor(own, d), other=V([2.0], d), out=b)
        yield call("lerp_.Scalar", self=a, end=b, weight=0.5)
        yield call("addcmul_", self=a, tensor1=b, tensor2=b)
        yield call("where.self_out", device, unclear, condition=V([True], "bool"), self=a, other=a, out=b)
        yield call("masked_fill_.Scalar", "cpu", unclear, self=tensor(own, "bool"), mask=tensor(other, "bool", "self"), value=True)
        yield call("cumsum.out", self=a, dim=0, out=b)
        yield call("sum.IntList_out", device, True, self=a, dim=[0], out=b)
        yield call("amax.out", self=a, dim=[-1], out=b)
        yield call("clamp.out", self=a, min=0.0, max=None, out=b)
        yield call("gather.out", self=a, dim=0, index=V([[0, 1, 0, 1]] if len(own[0]) == 2 else [0]), out=b)
        yield call("scatter_.src", device, True, self=a, dim=0, index=V([[0, 1, 0, 0]] if len(own[0]) == 2 else [0]), src=b)
        yield call("index_add_", self=a, dim=0, index=V(list(range(max(other[0][0], 1)))[:3]), source=b)
        yield call("index_put_", "cpu", True, self=a, indices=[V([0])], values=b)
        yield call("index.Tensor_out", device, True, self=a, indices=[V([0, 1])], out=b)
        yield call("index_select.out", device, True, self=a, dim=0, index=V(list(range(min(own[0][0], 2)))), out=b)
        yield call("topk.values", self=a, k=1, values=b, indices=T([0], "int64"))
        yield call("sort.values_stable", self=a, stable=True, dim=-1, descending=False, values=b, indices=T([0], "int64"))
        yield call("std.correction_out", self=a, dim=[0], out=b)
        yield call("softmax.int_out", self=a, dim=0, out=b)
        yield call("nll_loss.out", self=a, target=V([0, 1, 2]), out=b)
        square = tensor(([3, 3], [4, 1], R.choice([0, 1, 20])), d)
        result = tensor(([3, 3], *R.choice([([4, 1], 0), ([4, 1], 1), ([3, 1], 30), ([1, 4], 0), ([0, 1], 40)])), d, "self")
        yield call("mm.out", device, True, self=square, mat2=T([3, 3], d), out=result)
        yield call("addmm.out", device, True, self=square, mat1=T([3, 3], d), mat2=T([3, 3], d), out=result)
    for size, stride, offset in places:
        for name in ["fill_.Scalar", "zero_", "neg_", "exp_", "add_.Scalar", "relu_", "uniform_", "normal_", "random_",
                     "bernoulli_.float", "tril_", "masked_fill_.Tensor", "clamp_", "abs_", "sigmoid_", "detach_"]:  # fmt: skip
            device = "meta" if name in ("tril_", "clamp_") else "cpu"
            options = {"fill_.Scalar": {"value": 1}, "add_.Scalar": {"other": 1}, "clamp_": {"min": 0.0},
                       "masked_fill_.Tensor": {"mask": V([True], "bool"), "value": V(1.0, "float32")}}  # fmt: skip
            random_ = name in ("uniform_", "normal_", "random_", "bernoulli_.float")
            yield call(name, device, random_, self=tensor((size, stride, offset), "float32"), **options.get(name, {}))


def variants(calls):
    """The same calls with ``out`` arguments and in place, a few for each operator."""
    seen = {}
    for original in calls:
        op, arguments = original["op"], original["args"]
        seen[op] = seen.get(op, 0) + 1
        name, _, overload = op.partition(".")
        if seen[op] > 12 or name.endswith("_") or "out" in arguments:
            continue
        schema = getattr(getattr(torch.ops.aten, name), overload or "default")._schema
        types = [(a.name, str(a.type)) for a in schema.arguments]
        packet = getattr(torch.ops.aten, name)
        for other in packet.overloads():
            if torch.Tag.generated in getattr(packet, other).tags:
                continue  # Not in native_functions.yaml.
            theirs = getattr(packet, other)._schema.arguments
            outs = [a.name for a in theirs if a.is_out]
            if not outs or [(a.name, str(a.type)) for a in theirs if not a.is_out] != types:
                continue
            result = run_call(original).get("results", [])
            if len(result) != len(outs) or "size" not in result[0]:
                continue
            given = {out: out_for(r["size"], [r["dtype"], r["dtype"], R.choice(COMPUTED)]) for out, r in zip(outs, result)}
            yield dict(original, op=f"{name}.{other}", args=arguments | given)
        inplace = getattr(torch.ops.aten, name + "_", None)
        for other in inplace.overloads() if inplace and "self" in arguments else []:
            if [(a.name, str(a.type)) for a in getattr(inplace, other)._schema.arguments] == types:
                yield dict(original, op=f"{name}_.{other}")


ON_CPU = """_log_softmax_backward_data _softmax_backward_data addcdiv addcmul all.dim all.dims amax amin any.dim any.dims
argmax argmin ceil clamp clamp_max clamp_max.Tensor clamp_min clamp_min.Tensor clamp.Tensor cos cumprod cumsum floor
ge.Scalar gelu gelu_backward gt.Tensor le.Scalar leaky_relu leaky_relu_backward lerp.Scalar lerp.Tensor
linalg_vector_norm log log1p log_sigmoid_backward lt.Scalar lt.Tensor max.dim maximum mean.dim min.dim minimum
mse_loss nll_loss2d_backward nll_loss_backward norm.ScalarOpt_dim norm.ScalarOpt_dim_dtype prod.dim_int
reciprocal round round.decimals rsqrt sgn sigmoid_backward sign silu silu_backward sin sort.stable sqrt std.correction
sum.dim_IntList tanh tanh_backward threshold_backward topk tril triu var.correction""".split()


def computed(calls):
    """Calls of which only the shape was compared so far, a few for each operator, for their values."""
    seen = {}
    for original in calls:
        op = original["op"]
        if op not in ON_CPU or not (original["device"] == "meta" or original.get("without_values")):
            continue
        seen[op] = seen.get(op, 0) + 1
        if seen[op] > 40:
            continue
        again = {k: v for k, v in original.items() if k != "without_values"} | {"device": "cpu"}
        if op == "topk":  # Which of several equal elements it finds is not defined.
            size = original["args"]["self"]["size"]
            values = list(range(torch.Size(size).numel()))
            R.shuffle(values)
            again["args"] = again["args"] | {"self": T(size, "float32", value=values)}
        yield again
    assert sorted(seen) == sorted(ON_CPU), set(ON_CPU) - set(seen)


def cases():
    python_shape_functions._meta_lib_dont_use_me_use_register_meta._destroy()
    everything = []
    for make_calls in [binary, unary, clamps, ternary, reductions, matrices, einsums, views, concatenations, indexing,
                       softmaxes, losses, sorting, factories, conversions, backwards, others, overlaps,
                       normalizations, embeddings, attentions, convolutions, poolings, batch_norms]:  # fmt: skip
        calls = list(make_calls())
        everything += calls
        yield family(make_calls.__name__, calls)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield family("variants", variants(everything))
        yield family("computed", computed(everything))
