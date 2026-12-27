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


def forward(call, wants_grad, device="cpu", *, dual=False):
    """The leaves by name, and the results."""
    name, _, overload = call["op"].partition(".")
    function = getattr(getattr(torch.ops.aten, name), overload or "default")
    leaves, arguments = {}, {}

    def make(name, spec):
        tensor = aten_ops.make(spec, "cpu" if name == "tensor_indices_or_sections" else device)
        if dual and name in call["requires_grad"]:
            return torch.autograd.forward_ad.make_dual(tensor, weight(tensor, 29))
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
    if name == "binary_cross_entropy_with_logits":
        arguments = with_full_size(arguments)
    torch.manual_seed(1)
    results = function(**arguments)
    results = aten_ops.flat_results(results)
    return leaves, [result for result in results if isinstance(result, torch.Tensor)]


def with_full_size(arguments):
    """The arguments of `binary_cross_entropy_with_logits` with `self` and `target` expanded.

    For the mean, its formula divides by the size of `self` or `target` and not by that of the result, and
    fails for a smaller `self`. With the full size in both, PyTorch gives the derivative of the loss."""
    try:
        with torch.no_grad():
            shape = torch.binary_cross_entropy_with_logits(
                *(arguments.get(n) for n in ("self", "target", "weight", "pos_weight")), reduction=0
            ).shape
    except RuntimeError:
        return arguments  # The operator itself refuses these shapes.
    small = [n for n in ("self", "target") if arguments[n].shape != shape]
    return arguments | {n: arguments[n].expand(shape) for n in small}


def node(tensor):
    name = type(tensor.grad_fn).__name__ if tensor.grad_fn is not None else None
    return [tensor.requires_grad, name, tensor.output_nr]


def failure(error):
    return {"error": type(error).__name__, "message": str(error).split("\n")[0][:200]}


def scatter_gradient_reference(call, leaves, results):
    """Differentiate the actual slice replacement. PyTorch 2.12.1 reverses
    the base mask in as_strided_scatter_backward. The exact finite difference
    is tested in python/tests/test_rearrangements.py."""
    if call["op"] != "as_strided_scatter" or "self" not in leaves:
        return results
    args = call["args"]
    result = leaves["self"].clone()
    source = leaves.get("src")
    if source is None:
        source = aten_ops.make(args["src"], result.device)
    result.as_strided(args["size"], args["stride"], args["storage_offset"]).copy_(source)
    assert torch.equal(result, results[0])
    return [result]


def gradients(call, store, device="cpu"):
    """What the call yields, or ``None`` when it is of no interest."""
    # Gradient selection also calls the original operators directly, before
    # the corresponding aten_ops family has necessarily been constructed.
    aten_ops.check_reference_buffers(call)
    try:
        leaves, results = forward(call, True, device)
        if device == "cuda":
            torch.cuda.synchronize()
    except Exception as error:  # noqa: BLE001
        if device == "cuda":
            return failure(error)
        try:
            forward(call, False)
        except Exception:  # noqa: BLE001
            return None
        return failure(error)
    record = {"outputs": [node(result) for result in results]}
    results = scatter_gradient_reference(call, leaves, results)
    roots = [result for result in results if result.requires_grad]
    if not roots:
        return record
    try:
        torch.autograd.backward(roots, [weight(root, 19) for root in roots])
        if device == "cuda":
            # A negative index can wrap in index_fill but fail in the
            # index_select used for its value gradient.
            torch.cuda.synchronize()
    except Exception as error:  # noqa: BLE001
        record["first"] = failure(error)
        return record
    record["first"] = {name: store(leaf.grad) for name, leaf in leaves.items()}
    leaves, results = forward(call, True, device)
    results = scatter_gradient_reference(call, leaves, results)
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
        if device == "cuda":
            torch.cuda.synchronize()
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
        if call["op"] in ("_embedding_bag_backward", "_embedding_bag_dense_backward"):
            # Verify the declared error separately for each unsupported derivative.
            for argument in names:
                yield call | {"requires_grad": [argument]}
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


def scalar_tensor_calls(calls):
    """Exercise promotion between a zero-dimensional tensor and an array for each applicable overload."""
    seen = set()
    for call in calls:
        op = call["op"]
        if op in seen or op.split(".")[0].endswith("_"):
            continue
        args = call["args"]
        names = [name for name in call["requires_grad"] if name in args and is_float(args[name])]
        base, _, overload = op.partition(".")
        function = getattr(getattr(torch.ops.aten, base), overload or "default")
        for name in names:
            # Preserve required ranks in structured kernels. PyTorch's _convolution_double_backward
            # can segfault on an invalid scalar input before checking the dimensions.
            if args[name]["size"] and torch.Tag.pointwise not in function.tags:
                continue
            others = [key for key in names if key != name and args[key]["size"] and args[key]["dtype"] == "float32"]
            if not others:
                continue
            trial = call | {"args": args | {name: aten_ops.V(1.0004, "float64")}}
            record = gradients(trial, lambda grad: grad is not None)
            if record and any(record.get("first", {}).get(key) is True for key in others):
                seen.add(op)
                yield trial
                break

    # A scalar base rounds to one before log in reduced precision. In float32 it can round to zero.
    if any(call["op"] == "pow.Tensor_Tensor" for call in calls):
        for dtype, base in (("float16", 1.0004), ("bfloat16", 1.003), ("float32", 1e-46)):
            yield {
                "op": "pow.Tensor_Tensor",
                "args": {"self": aten_ops.V(base, "float64"), "exponent": aten_ops.V([1, 2, 3], dtype)},
                "requires_grad": ["exponent"],
            }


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


def reduced_loss_tangent(call, original):
    """Keep the rounding of log_softmax, then check the NLL reduction with exact products.

    PyTorch adds in the input dtype. In the half cases the exact sums are -905/128 and
    -8921/206848 (after division). PyTorch returns -7.0625 and -0.043304443359375,
    whereas accumulating in double gives the nearest halves -7.0703125 and -0.043121337890625.
    """
    from fractions import Fraction

    args = call["args"]
    x, labels, w = (aten_ops.make(args[k], "cpu") for k in ("self", "target", "weight"))
    tangent = weight(x, 29)
    if call["op"] == "cross_entropy_loss":
        dual = torch.autograd.forward_ad.make_dual(x, tangent)
        tangent = torch.autograd.forward_ad.unpack_dual(dual.log_softmax(1)).tangent
    rows = tangent.movedim(1, -1).reshape(-1, x.size(1))
    loss, total = Fraction(), Fraction()
    for row, label in zip(rows, labels.flatten().tolist()):
        if label != args.get("ignore_index", -100):
            factor = Fraction(w[label].item())
            loss -= factor * Fraction(row[label].item())
            total += factor
    exact = loss / total if args["reduction"] == 1 else loss
    reference = torch.nn.functional.nll_loss(
        tangent.double(), labels, w.double(), reduction="mean" if args["reduction"] == 1 else "sum"
    ).to(x.dtype)
    assert abs(Fraction(reference.item()) - exact) <= abs(Fraction(original.item()) - exact)
    return reference


def tangents(call, store):
    with torch.autograd.forward_ad.dual_level():
        try:
            _, results = forward(call, False, dual=True)
            values = [torch.autograd.forward_ad.unpack_dual(y).tangent for y in results]
        except Exception as error:  # noqa: BLE001
            return failure(error)
        args = call["args"]
        if (call["op"] in ("cross_entropy_loss", "nll_loss2d")
                and args["self"]["dtype"] in ("float16", "bfloat16")
                and args.get("weight") is not None and args.get("label_smoothing", 0) == 0
                and args.get("reduction") in (1, 2) and call["requires_grad"] == ["self", "weight"]
                and args["target"]["dtype"] == "int64"):
            values[0] = reduced_loss_tangent(call, values[0])
        return [store(value) for value in values]


def family(name, calls, *, reduced=False, on_mps=False, forward_ad=False):
    if name == "vendor_convolutions":
        from suites.autograd.convolution import vendor_gradients

        return vendor_gradients(calls, "mps" if on_mps else "cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "backend_convolutions":
            # Selection on the CPU would discard every Metal-only operator.
            calls = [dict(op=c["op"], args=c["args"],
                          requires_grad=sorted(k for k, t in tensors(c["args"]) if is_float(t)))
                     for c in calls if c["op"] != "mps_convolution_transpose_backward"]
        else:
            calls = list(choose(calls))
        if name == "distances":
            # A single failure for a whole argument list cannot establish which
            # partial derivatives PyTorch refuses. Check each input on its own.
            for call in calls.copy():
                if call["op"] in ("_cdist_backward", "_pdist_backward"):
                    calls.extend(call | {"requires_grad": [arg]} for arg in call["requires_grad"])
        if reduced and name != "backend_convolutions":
            mixed = list(scalar_tensor_calls(calls)) if forward_ad else []
            calls.extend(list(reduced_calls(calls)))
            calls.extend(mixed)
        if name == "losses":
            # Add deterministic partials after sampling, preserving every seeded call.
            from suites.autograd.layers import loss_partials
            calls.extend(loss_partials())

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
                if name == "backend_convolutions":
                    device = "mps" if on_mps else "cpu"
                    try:
                        forward(call, True, device)
                    except (NotImplementedError, RuntimeError) as error:
                        return failure(error)
                    return gradients(call, store, device=device)
                # float_power always produces double precision. The MPS
                # exception must be measured on the device even for float32 inputs.
                if on_mps and call["op"].split(".")[0] in ("float_power", "float_power_"):
                    return gradients(call, store, device="mps")
                if on_mps:
                    from suites.gpu_aten_ops import device_dispatch, mps_input_error
                    if error := mps_input_error(call):
                        return error
                    if device_dispatch(call):
                        return gradients(call, store, device="mps")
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

            records = [record(call) for call in calls]
            if forward_ad:
                for call, result in zip(calls, records):
                    result["tangents"] = tangents(call, store)
            records = json.dumps(records).encode()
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
    # Forward derivatives and mixed types are compared on the CPU.
    cpu = change is None
    on_mps = not cpu and torch.backends.mps.is_available()
    if cpu:
        change = lambda call: call
    everything = []
    for make in operators.makers("aten"):
        name = make.__name__
        calls = [change(call) for call in make()]
        everything += calls
        yield family(name, calls, reduced=True, on_mps=on_mps, forward_ad=cpu)
    yield family("more", map(change, more()), reduced=True, on_mps=on_mps, forward_ad=cpu)
    # In place, as far as the families do not make these calls themselves.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield family("variants", aten_ops.variants([call for call in everything if is_wanted(call)]), on_mps=on_mps, forward_ad=cpu)
    for make in operators.makers("late"):
        name = make.__name__
        calls = make()
        if name == "backend_convolutions" and not cpu:
            calls = [c for c in calls if "mps_convolution" in c["op"]]
        yield family(name, [change(call) for call in calls], reduced=True, on_mps=on_mps, forward_ad=cpu and name != "backend_convolutions")
    if cpu:
        from suites.autograd.linalg import distances, linear_algebra
        from suites.autograd.optim import foreach_gradients

        for make in (linear_algebra, distances, foreach_gradients):
            yield family(make.__name__, make(), forward_ad=True)
