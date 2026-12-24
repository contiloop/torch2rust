# SPDX-License-Identifier: BSD-3-Clause
"""The gradients of the calls in ``aten_ops``.

A case holds the calls of one family. ``args["calls"]`` lists them as ``aten_ops`` does, with the names
of the arguments that require a gradient in ``"requires_grad"``. The first output is a tensor of bytes
with a JSON list that has for each call

- ``"outputs"``: whether each result requires a gradient, the name of its node and its number there,
- ``"first"``: the gradient that ``backward`` leaves in each of these arguments, as a number of an output
  with its stride, or ``null``, or the error,
- ``"second"``: the same for the gradients of these gradients,
- or ``"error"``, when the call fails only because a gradient is wanted.

What ``backward`` starts with is a fixed pattern (``weight``). An operator that changes its first argument
gets a copy of the leaf. Calls that fail without gradients as well are in ``aten_ops`` and left out here.
"""

import json
import random
import warnings

import torch
from parity import Case
from suites import aten_ops
from suites.aten_ops import T, V, call, pairs

R = random.Random(7)

FAMILIES = ["binary", "unary", "clamps", "ternary", "reductions", "matrices", "einsums", "views", "concatenations",
            "indexing", "softmaxes", "losses", "sorting", "factories", "conversions", "backwards", "others"]  # fmt: skip
# These come last, so that they do not change which calls the others choose.
LATER_FAMILIES = ["normalizations", "embeddings", "attentions", "convolutions", "poolings", "batch_norms"]

# Successful calls of each operator. Most have more in `aten_ops`, which differ in what they reject.
CALLS = 24
MORE_CALLS = {"scaled_dot_product_attention": 120}
# Arguments whose gradient is an error, with which most calls would only show that.
WITHOUT_FORMULA = {"native_layer_norm_backward": ["mean", "rstd"]}


def is_float(value):
    return aten_ops.is_tensor(value) and value["dtype"] in ("float32", "float64")


def tensors(arguments):
    """The descriptions of all tensors with the name of their argument. Those in a list count up."""
    for name, value in arguments.items():
        if isinstance(value, list):
            yield from ((f"{name}.{i}", item) for i, item in enumerate(value) if aten_ops.is_tensor(item))
        elif aten_ops.is_tensor(value):
            yield name, value


def is_wanted(call):
    arguments = call["args"]
    if any(name in arguments for name in ("out", "values", "indices", "grad_input")) and "out" in call["op"]:
        return False
    if {"device": "meta"} in arguments.values():
        return False
    if "16" in json.dumps([value["dtype"] for _, value in tensors(arguments)]):
        return False
    return any(is_float(value) for _, value in tensors(arguments))


def weight(output, period):
    return aten_ops.pattern(output.numel(), output.dtype, period).reshape(output.shape)


def forward(call, wants_grad):
    """The leaves by name, and the results."""
    name, _, overload = call["op"].partition(".")
    function = getattr(getattr(torch.ops.aten, name), overload or "default")
    leaves, arguments = {}, {}

    def make(name, spec):
        tensor = aten_ops.make(spec, "cpu")
        if wants_grad and name in call["requires_grad"]:
            leaves[name] = tensor.requires_grad_()
            if call["op"].partition(".")[0].endswith("_") and name == "self":
                return tensor.clone()
        return tensor

    for n, value in call["args"].items():
        if aten_ops.is_tensor(value):
            arguments[n] = make(n, value)
        elif isinstance(value, list) and any(aten_ops.is_tensor(item) for item in value):
            arguments[n] = [make(f"{n}.{i}", item) if item else None for i, item in enumerate(value)]
        else:
            arguments[n] = aten_ops.convert(value, "cpu")
    torch.manual_seed(1)
    results = function(**arguments)
    results = results if isinstance(results, (list, tuple)) else [results]
    return leaves, [result for result in results if isinstance(result, torch.Tensor)]


def node(tensor):
    name = type(tensor.grad_fn).__name__ if tensor.grad_fn is not None else None
    return [tensor.requires_grad, name, tensor.output_nr]


def failure(error):
    return {"error": type(error).__name__, "message": str(error).split("\n")[0][:200]}


def gradients(call, store):
    """What the call yields, or ``None`` when it is of no interest."""
    try:
        leaves, results = forward(call, True)
    except Exception as error:  # noqa: BLE001
        try:
            forward(call, False)
        except Exception:  # noqa: BLE001
            return None
        return failure(error)
    record = {"outputs": [node(result) for result in results]}
    roots = [result for result in results if result.requires_grad]
    if not roots:
        return record
    try:
        torch.autograd.backward(roots, [weight(root, 19) for root in roots])
    except Exception as error:  # noqa: BLE001
        record["first"] = failure(error)
        return record
    record["first"] = {name: store(leaf.grad) for name, leaf in leaves.items()}
    leaves, results = forward(call, True)
    roots = [result for result in results if result.requires_grad]
    try:
        first = torch.autograd.grad(
            roots, list(leaves.values()), [weight(r, 19) for r in roots], create_graph=True, allow_unused=True
        )
        roots = [grad for grad in first if grad is not None and grad.requires_grad]
        second = [None] * len(leaves)
        if roots:
            weights = [weight(root, 23) for root in roots]
            second = torch.autograd.grad(roots, list(leaves.values()), weights, allow_unused=True)
        record["second"] = {name: store(grad) for name, grad in zip(leaves, second)}
    except Exception as error:  # noqa: BLE001
        record["second"] = failure(error)
    return record


def crashes(call, names):
    """The original ends the program in the backward pass of ``group_norm`` if the input has channels last and
    needs no gradient. ``group_norm_of_a_frozen_input`` in the tests has this case."""
    has_groups = call["op"] in ["group_norm", "native_group_norm"]
    return has_groups and len(call["args"]["input"]["size"]) == 4 and "input" not in names


def choose(calls):
    """Calls that give a gradient, a few for each operator, and one for each way to fail."""
    seen, count, errors = set(), {}, set()
    for call in calls:
        call = {"op": call["op"], "args": call["args"]}
        text = json.dumps(call)
        if not is_wanted(call) or text in seen or count.get(call["op"], 0) >= MORE_CALLS.get(call["op"], CALLS):
            continue
        seen.add(text)
        names = sorted(name for name, value in tensors(call["args"]) if is_float(value))
        if count.get(call["op"], 0) % 8:
            names = [name for name in names if name not in WITHOUT_FORMULA.get(call["op"], [])]
        if count.get(call["op"], 0) > 2 and R.random() < 0.4:
            names = sorted(R.sample(names, R.randrange(1, len(names) + 1)))
        if crashes(call, names):
            names = sorted([*names, "input"])
        while names:
            attempt = call | {"requires_grad": names}
            record = gradients(attempt, lambda grad: None)
            if record is None:
                break
            # The backward pass may lack the formula for one of the arguments.
            message = record.get("first", {}).get("message", "")
            missing = [name for name in names if f" {name}' is not implemented" in message]
            if "error" not in record and not missing:
                count[call["op"]] = count.get(call["op"], 0) + 1
                yield attempt
                break
            if (record.get("error", str(missing)), call["op"]) not in errors:
                errors.add((record.get("error", str(missing)), call["op"]))
                yield attempt
            if missing:
                names = [name for name in names if name not in missing]
                continue
            # Some arguments cannot have a gradient, which says nothing about the others.
            names = [name for name in names if f"with respect to argument '{name}'" not in record["message"]]
            if names == attempt["requires_grad"]:
                break


def family(name, calls):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calls = list(choose(calls))

    def run():
        outputs = []

        def store(grad):
            if grad is None:
                return None
            # The copy has elements even if the gradient only says that it is zero.
            outputs.append(torch.empty(grad.shape, dtype=grad.dtype).copy_(grad.detach()))
            return [len(outputs), list(grad.stride())]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            records = json.dumps([gradients(call, store) for call in calls]).encode()
        return [torch.frombuffer(bytearray(records), dtype=torch.uint8), *outputs]

    return Case(name, "calls", run, args={"calls": calls})


def more():
    """Calls that `aten_ops` makes only with integers, or only to compare their shapes."""
    for a, b in pairs(40, aten_ops.FLOATS):
        yield call("addcdiv_", self=a, tensor1=b, tensor2=T(R.choice([a["size"], []]), a["dtype"]), value=0.5)
        yield call("normal_", self=a, mean=0.0, std=1.0)
        yield call("bernoulli_.Tensor", self=a, p=T([], a["dtype"], value=[0.5]))
    for size, indices, values in [([4], [V([0, 2])], [2]), ([3, 2], [V([0, 2])], [2]), ([3, 2], [None, V([1, 0])], [3, 2])]:
        for accumulate in [False, True]:
            options = {"values": T(values, "float64"), "accumulate": accumulate}
            yield call("_index_put_impl_", self=T(size, "float64"), indices=indices, **options)
    for reduction, weight in [(0, None), (1, None), (2, T([3], "float64")), (1, T([3], "float64"))]:
        target = T([2, 2, 3], "int64", value=[0, 1, 2, 1, 0, 2, 2, 0, 1, 1, 0, 2])
        grad = T([] if reduction else [2, 2, 3], "float64")
        options = dict(target=target, weight=weight, reduction=reduction, ignore_index=-100)
        image = T([2, 3, 2, 3], "float64")
        yield call("nll_loss2d_backward", grad_output=grad, self=image, total_weight=T([], "float64", value=[9.0]), **options)


def cases(change=lambda call: call):
    """``change`` can replace the tensors of a call."""
    everything = []
    for name in FAMILIES:
        calls = [change(call) for call in getattr(aten_ops, name)()]
        everything += calls
        yield family(name, calls)
    yield family("more", map(change, more()))
    # In place, as far as the families do not make these calls themselves.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield family("variants", aten_ops.variants([call for call in everything if is_wanted(call)]))
    for name in LATER_FAMILIES:
        yield family(name, [change(call) for call in getattr(aten_ops, name)()])
