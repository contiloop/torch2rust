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
from suites import aten_ops, operators
from suites.aten_ops import pairs

# Depends on tests/parity/suites/autograd

R = random.Random(7)

# Successful calls of each operator. Most have more in `aten_ops`, which differ in what they reject.
CALLS = 24
MORE_CALLS = {op: n for limits in operators.contributions("autograd", "MORE_CALLS") for op, n in limits.items()}
WITHOUT_FORMULA = {
    op: args for entries in operators.contributions("autograd", "WITHOUT_FORMULA") for op, args in entries.items()
}
CRASHES = tuple(operators.contributions("autograd", "crashes"))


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
    values = aten_ops.pattern(output.numel(), output.dtype, period).reshape(output.shape)
    return values.to(output.device)


def forward(call, wants_grad, device="cpu"):
    """The leaves by name, and the results."""
    name, _, overload = call["op"].partition(".")
    function = getattr(getattr(torch.ops.aten, name), overload or "default")
    leaves, arguments = {}, {}

    def make(name, spec):
        tensor = aten_ops.make(spec, "cpu" if name == "tensor_indices_or_sections" else device)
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
            arguments[n] = aten_ops.convert(value, device)
    torch.manual_seed(1)
    results = function(**arguments)
    results = results if isinstance(results, (list, tuple)) else [results]
    return leaves, [result for result in results if isinstance(result, torch.Tensor)]


def node(tensor):
    name = type(tensor.grad_fn).__name__ if tensor.grad_fn is not None else None
    return [tensor.requires_grad, name, tensor.output_nr]


def failure(error):
    return {"error": type(error).__name__, "message": str(error).split("\n")[0][:200]}


def gradients(call, store, device="cpu"):
    """What the call yields, or ``None`` when it is of no interest."""
    try:
        leaves, results = forward(call, True, device)
    except Exception as error:  # noqa: BLE001
        if device == "cuda":
            return failure(error)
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
    leaves, results = forward(call, True, device)
    roots = [result for result in results if result.requires_grad]
    try:
        first = torch.autograd.grad(
            roots, list(leaves.values()), [weight(r, 19) for r in roots], create_graph=True, allow_unused=True
        )
        # SiLU in bfloat16 gives -0.00140380859375 without the graph and
        # -0.0013580322265625 with it (shape [2,1,4], element 3). The
        # differentiable formula stores sigmoid and each product separately.
        if any(x.dtype in (torch.half, torch.bfloat16) for x in leaves.values()):
            record["graph_first"] = {name: store(grad) for name, grad in zip(leaves, first)}
        roots = [grad for grad in first if grad is not None and grad.requires_grad]
        second = [None] * len(leaves)
        if roots:
            weights = [weight(root, 23) for root in roots]
            second = torch.autograd.grad(roots, list(leaves.values()), weights, allow_unused=True)
        record["second"] = {name: store(grad) for name, grad in zip(leaves, second)}
    except Exception as error:  # noqa: BLE001
        record["second"] = failure(error)
    return record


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
        if any(crashes(call, names) for crashes in CRASHES):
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


def reduced_calls(calls):
    """One small gradient graph per overload and reduced type."""
    import copy

    seen = set()
    for call in calls:
        if call["op"] in seen:
            continue
        inputs = list(tensors(call["args"]))
        if not any(is_float(value) for _, value in inputs):
            continue
        if any(0 in v["size"] or any(d > 128 for d in v["size"]) for _, v in inputs):
            continue
        seen.add(call["op"])
        for dtype in ("float16", "bfloat16"):
            reduced = copy.deepcopy(call)
            for _, value in tensors(reduced["args"]):
                if is_float(value):
                    value["dtype"] = dtype
            if gradients(reduced, lambda grad: None) is not None:
                yield reduced


def family(name, calls, *, reduced=False, on_mps=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calls = list(choose(calls))
        if reduced:
            calls.extend(list(reduced_calls(calls)))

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
            def record(call):
                if on_mps and any(t["dtype"] in ("float16", "bfloat16") for _, t in tensors(call["args"])):
                    from suites.gpu_aten_ops import aborts_on_mps

                    # The graph uses the shared ATen decomposition. Keep its node names
                    # even where MPS has a fused forward (linear and max_pool2d).
                    cpu = gradients(call, lambda _: None)
                    args = call["args"]
                    # The derivative of an embedding w.r.t. its padding row is zero.
                    # MPS counts all six padding indices when scaling by frequency.
                    padding = (call["op"] == "embedding" and args.get("scale_grad_by_freq")
                               and args.get("indices", {}).get("value")
                               and all(i == args.get("padding_idx") for i in args["indices"]["value"]))
                    if not padding and not aborts_on_mps(call):
                        result = gradients(call, store, device="mps")
                        if result is not None and "error" not in result:
                            if cpu is not None and "outputs" in cpu:
                                result["outputs"] = cpu["outputs"]
                            return result
                return gradients(call, store)

            records = json.dumps([record(call) for call in calls]).encode()
        return [torch.frombuffer(bytearray(records), dtype=torch.uint8), *outputs]

    return Case(name, "calls", run, args={"calls": calls})


def more():
    """Calls that `aten_ops` makes only with integers, or only to compare their shapes."""
    paired = tuple(operators.contributions("autograd", "for_pair"))
    for a, b in pairs(40, aten_ops.FLOATS):
        for make in paired:
            yield from make(a, b, R)
    for make in operators.contributions("autograd", "more", first=("shapes", "layers")):
        yield from make()


def cases(change=None):
    # Choose the same small reduced graphs before backend-specific execution.
    on_mps = change is not None and torch.backends.mps.is_available()
    if change is None:
        change = lambda call: call
    everything = []
    for make in operators.makers("aten"):
        name = make.__name__
        calls = [change(call) for call in make()]
        everything += calls
        yield family(name, calls, reduced=True, on_mps=on_mps)
    yield family("more", map(change, more()), reduced=True, on_mps=on_mps)
    # In place, as far as the families do not make these calls themselves.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield family("variants", aten_ops.variants([call for call in everything if is_wanted(call)]))
    for make in operators.makers("late"):
        name = make.__name__
        yield family(name, [change(call) for call in make()], reduced=True, on_mps=on_mps)
