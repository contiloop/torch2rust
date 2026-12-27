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
import json
import random
import warnings
from fractions import Fraction
from math import factorial

import torch
import torch._meta_registrations as python_shape_functions
from parity import Case
from suites import operators

# Depends on tests/parity/suites/aten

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


def storage_span(size, stride):
    """Elements from the first address of a view through its last, including gaps."""
    return 0 if 0 in size else 1 + sum((n - 1) * s for n, s in zip(size, stride, strict=True))


def make(spec, device):
    dtype = getattr(torch, spec["dtype"])
    size, stride, offset = spec["size"], spec["stride"], spec["offset"]
    span = storage_span(size, stride)
    count = offset + span if span else 0
    count = max(count, spec.get("storage", 0))
    if "value" in spec:
        if dtype.is_complex:
            values = [complex(*v) if isinstance(v, list) else v for v in spec["value"]]
            storage = torch.tensor(values, dtype=dtype)
        else:
            storage = torch.tensor([float(v) if v in ("inf", "-inf") else v for v in spec["value"]], dtype=dtype)
    else:
        storage = pattern(count, dtype, spec.get("period", 17))
    tensor = storage.to("cpu" if spec.get("host") else device).as_strided(size, stride, offset if count else 0)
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


def flat_results(results):
    """Match boxed.rs, including tensor lists inside tuples such as histogramdd."""
    if isinstance(results, (list, tuple)):
        for result in results:
            yield from flat_results(result)
    else:
        yield results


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
            if flat.is_complex():
                flat = torch.view_as_real(flat.resolve_conj().resolve_neg()).flatten()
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


def closer_atan2(y, x, candidate, raw):
    # For 0 < y/x <= 1/2 consecutive partial sums enclose atan(y/x).
    if not 0 < 2 * y <= x:
        return False
    t = Fraction(y, x)
    lo = sum((-1) ** k * t ** (2 * k + 1) / (2 * k + 1) for k in range(16))
    hi = lo + t**33 / 33
    midpoint = (Fraction(candidate) + Fraction(raw)) / 2
    return hi < midpoint if candidate < raw else lo > midpoint


def closer_asinh(x, candidate, raw):
    # Compare x with sinh of the exact midpoint. For 0 < m < 7 the
    # ratios after m^21/21! are below 49/(22*23) < 1/10. Bound the
    # remaining positive terms by a geometric series. sinh is increasing.
    m = (Fraction(candidate) + Fraction(raw)) / 2
    if not 0 < m < 7:
        return False
    lo = sum(m**k / factorial(k) for k in range(1, 21, 2))
    hi = lo + m**21 / factorial(21) * Fraction(10, 9)
    return x < lo if candidate < raw else x > hi


def check_uint8_rounding(call, values):
    # TensorIterator computes in float32 before copying to double. Linux
    # libm can miss by one float32 step (test_atan_precision.py). Keep the
    # original unless exact arithmetic proves PyTorch's double path closer.
    args = call["args"]
    binary = call["op"].endswith("2.out")
    inputs = [args["self"], args["other"]] if binary else [args["self"]]
    if any(t["dtype"] != "uint8" or "shares" in t for t in inputs) or torch.get_default_dtype() != torch.float32:
        return
    operands = torch.broadcast_tensors(*(make(t, "cpu").double() for t in inputs))
    result = torch.atan2(*operands) if binary else torch.asinh(*operands)
    candidate = result.float().flatten()
    raw = torch.tensor(values, dtype=torch.float64)
    adjacent = torch.nextafter(candidate, raw.float()).double() == raw
    closer = closer_atan2 if binary else closer_asinh
    for i in (adjacent & (candidate.double() != raw)).nonzero().flatten().tolist():
        numbers = [int(t.flatten()[i]) for t in operands]
        if closer(*numbers, candidate[i].item(), values[i]):
            values[i] = candidate[i].item()


def run_on(call, device):
    result = run_as_it_is(call, device)
    if (device == "cpu" and call["op"] == "atan.out" and call["args"]["self"]["dtype"] in ("int64", "bool")
            and call["args"]["out"]["dtype"] == "float64" and "results" in result and "values" in result["results"][0]):
        # Integral and boolean inputs promote to float32 before copying into a double out.
        # tests/parity/test_atan_precision.py proves which adjacent value is closer.
        # atan(1) = pi/4. The CPU vector result 0.7853981256484985 is
        # 3.77e-8 below it, whereas the nearest float32 is 2.19e-8 above.
        # Use PyTorch's double calculation rounded once to float32 at ±1.
        x = make(call["args"]["self"], "cpu").reshape(-1)
        exact = x.double().atan().float()
        values = result["results"][0]["values"]
        for i in (x.double().abs() == 1).nonzero().flatten().tolist():
            values[i] = exact[i].item()
    if (device == "cpu" and call["op"] in ("atan2.out", "arctan2.out", "asinh.out", "arcsinh.out")
            and call["args"]["out"]["dtype"] == "float64" and "results" in result and "values" in result["results"][0]):
        check_uint8_rounding(call, result["results"][0]["values"])
    if call.get("in_float64") and "results" in result and (device == "cpu" or (device == "cuda" and call["op"] == "convolution_backward")):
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


# Loss.cpp and cuda/Loss.cu pass a squeezed view to TensorIterator.
# Resizing the view can write outside the caller's logical output. Even a
# reduced loss first writes every element. Keep mismatched buffers in Rust.
_BCE_OUTPUTS = {
    "binary_cross_entropy.out": "out",
    "binary_cross_entropy_backward.grad_input": "grad_input",
}


def check_reference_buffers(call):
    """Reject unsafe examples before dispatch, outside the operator error comparison."""
    op = call["op"]
    if op in _BCE_OUTPUTS:
        args = call["args"]
        key = _BCE_OUTPUTS[op]
        shape = args["self"]["size"]
        if args[key]["size"] != shape or args["target"]["size"] != shape:
            raise ValueError(f"{op}: {key} and target must match input shape {shape} before reduction")
        return
    if op.partition(".")[0] not in ("rrelu_with_noise", "rrelu_with_noise_"):
        return
    args = call["args"]
    if not args.get("training", False):
        return
    # PyTorch 2.12.1 _rrelu_with_noise_train in Activation.cpp writes input.numel()
    # elements into output.contiguous() without resizing it, and uses a raw noise
    # pointer starting at the view's offset. Expanded noise can have too few slots.
    count = torch.Size(args["self"]["size"]).numel()
    if "out" in args and torch.Size(args["out"]["size"]).numel() < count:
        raise ValueError(f"{op}: out is too small for {count} training values")
    noise = args["noise"]
    shape = torch.Size(noise["size"])
    if min(storage_span(shape, noise["stride"]), shape.numel()) < count:
        raise ValueError(f"{op}: noise is too small for {count} training values")


def cuda_reference(op, function, arguments):
    # PyTorch 2.12.1 UpSampleNearest1d.cu addresses output as a flat array.
    # A strided destination can share its gaps with a different tensor. Never
    # pass that view to the kernel. Keep the original view for alias and
    # layout checks, copying the same CUDA operator's packed result into it.
    if op in ("upsample_nearest1d.out", "_upsample_nearest_exact1d.out"):
        key = "out"
    elif op in ("upsample_nearest1d_backward.grad_input", "_upsample_nearest_exact1d_backward.grad_input"):
        key = "grad_input"
    else:
        return function(**arguments)
    out = arguments[key]
    if out.is_contiguous():
        return function(**arguments)
    packed = torch.empty_like(out, memory_format=torch.contiguous_format)
    result = function(**(arguments | {key: packed}))
    if out.shape != result.shape:
        out.resize_(result.shape)
    return out.copy_(result)


def run_as_it_is(call, device):
    check_reference_buffers(call)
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
        results = cuda_reference(call["op"], function, arguments) if device == "cuda" else function(**arguments)
    except Exception as error:  # noqa: BLE001
        return {"error": type(error).__name__, "message": str(error).split("\n")[0][:200]}
    results = list(flat_results(results))
    if not function._schema.returns:
        results = []
    for name in call.get("changes", []):
        arg, _, index = name.partition(".")
        results.append(arguments[arg][int(index)] if index else arguments[arg])
    tensors = list(flat_tensors(arguments))
    with_values = call["device"] == "cpu" and not call.get("without_values")
    return {"results": [describe(r, tensors, with_values) for r in results]}


def family(name, calls):
    calls = list(calls)
    # Python and GPU tests also consume these descriptions without running this case.
    for example in calls:
        check_reference_buffers(example)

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


def some_dims(rank):
    if R.random() < 0.15:
        return [R.randrange(-rank - 1, rank + 2)]
    count = R.randrange(rank + 1)
    return [d - rank if R.random() < 0.3 else d for d in R.sample(range(rank), count)]


def a_dim(rank):
    return R.randrange(-rank - 1, rank + 1) if R.random() < 0.15 else R.randrange(-max(rank, 1), max(rank, 1))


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
            # PyTorch 2.12.1 casts the output pointer to the input type in cpu_cum_base_kernel.
            # A narrower output corrupts the heap. Test rejection in Rust alone (aten/tests/ops.rs).
            if name == "_logcumsumexp" and given["out"]["dtype"] != arguments["self"]["dtype"]:
                continue
            # PyTorch 2.12.1 CPU training writes self.numel() elements without resizing.
            # Draw out_for as usual so later variants keep their seeded layouts and types.
            if name == "rrelu_with_noise" and arguments.get("training") and given["out"]["size"] != arguments["self"]["size"]:
                given["out"] = T(arguments["self"]["size"], given["out"]["dtype"])
            variant = f"{name}.{other}"
            # Preserve the original draw and dtype, including wrong dtypes.
            if variant in _BCE_OUTPUTS:
                key = _BCE_OUTPUTS[variant]
                if given[key]["size"] != arguments["self"]["size"]:
                    given[key] = T(arguments["self"]["size"], given[key]["dtype"])
            yield dict(original, op=variant, args=arguments | given)
        inplace = getattr(torch.ops.aten, name + "_", None)
        for other in inplace.overloads() if inplace and "self" in arguments else []:
            if [(a.name, str(a.type)) for a in getattr(inplace, other)._schema.arguments] == types:
                yield dict(original, op=f"{name}_.{other}")


def computed(calls):
    """Calls of which only the shape was compared so far, a few for each operator, for their values."""
    on_cpu = {op for names in operators.contributions("aten", "ON_CPU") for op in names}
    seen = {}
    for original in calls:
        op = original["op"]
        if op not in on_cpu or not (original["device"] == "meta" or original.get("without_values")):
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
    assert sorted(seen) == sorted(on_cpu), set(on_cpu) - set(seen)


def cases(*, cpu=False):
    python_shape_functions._meta_lib_dont_use_me_use_register_meta._destroy()
    everything = []
    for make_calls in operators.makers("aten", "metadata", "late"):
        calls = list(make_calls())
        # Backends with storage kernels compare conversions for all real types.
        if cpu and make_calls.__name__ == "conversions":
            from suites.aten.core import numeric_conversions

            calls.extend(numeric_conversions())
        everything += calls
        yield family(make_calls.__name__, calls)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield family("variants", variants(everything))
        yield family("computed", computed(everything))
