# SPDX-License-Identifier: BSD-3-Clause
"""The calls of the suite ``aten_ops`` through the functions and methods of Python.

The suite names an operator and its arguments. Here each call is made as a program would write it: as a
function and as a method, with the arguments in their order and with their names. So a parameter in the
wrong place shows, and an overload that is chosen by mistake.
"""

import collections
import json

import pytest
import torch
import torch2rust
from compare import check, from_torch, is_tensor, kind, outcome, to_torch
from suites import aten_ops

FAMILIES = [case for case in aten_ops.cases()]

# Results that are not defined: memory that nobody has written, and random numbers of operators whose
# generator PyTorch asks in another order when the call goes through the function with all options.
WITHOUT_VALUES = {"empty", "empty_like", "empty_strided", "new_empty", "resize_"}


def make(module, spec, device):
    """The tensor that a call describes, with its own storage."""
    if module is torch:
        return aten_ops.make(spec, device)
    tensor = aten_ops.make(spec, "cpu")
    size, stride, offset = spec["size"], spec["stride"], spec["offset"]
    whole = torch.empty(0, dtype=tensor.dtype).set_(tensor.untyped_storage())
    return from_torch(whole).to(device).as_strided(size, stride, offset if len(whole) else 0).detach()


def convert(module, value, device):
    if aten_ops.is_tensor(value):
        return make(module, value, device)
    if value in ("inf", "-inf"):
        return float(value)
    if isinstance(value, dict):
        ((kind_, name),) = value.items()
        return module.device(name) if kind_ == "device" else getattr(module, name)
    if isinstance(value, list):
        return [convert(module, item, device) for item in value]
    return value


def arguments_of(module, call, device):
    arguments = {}
    for name, value in call["args"].items():
        if aten_ops.is_tensor(value) and "shares" in value:
            owner = arguments[value["shares"]]
            arguments[name] = owner.as_strided(value["size"], value["stride"], value["offset"]).detach()
        else:
            arguments[name] = convert(module, value, device)
    return arguments


def ways(call):
    """How a program can make the call: pairs of a name and a function of the module and the arguments."""
    name, _, overload = call["op"].partition(".")
    schema = getattr(getattr(torch.ops.aten, name), overload or "default")._schema
    given = [a for a in schema.arguments if a.name in call["args"]]
    outs = [a.name for a in given if a.is_out]
    positional = [a.name for a in given if not a.kwarg_only]
    # An argument after one that is left out needs its name.
    in_schema = [a.name for a in schema.arguments if not a.kwarg_only]
    leading = positional[: next((i for i, n in enumerate(in_schema) if n not in positional), len(in_schema))]

    def split(arguments, leading, self_name):
        rename = {"self": self_name, "from": "from_"}
        args = [arguments[n] for n in leading]
        names = [n for n in arguments if n not in leading and n not in outs]
        kwargs = {("input" if n == "self" else n): arguments[n] for n in names}
        if outs:
            kwargs["out"] = arguments[outs[0]] if len(outs) == 1 else tuple(arguments[n] for n in outs)
        return args, kwargs

    for place in ("_VariableFunctions", "_nn", "_linalg"):
        if hasattr(getattr(torch._C, place), name) and hasattr(getattr(torch2rust._C, place), name):

            def function(module, arguments, leading, place=place):
                args, kwargs = split(arguments, leading, "input")
                return getattr(getattr(module._C, place), name)(*args, **kwargs)

            yield f"{place}.{name}", lambda m, a, f=function: f(m, a, leading)
            yield f"{place}.{name} by name", lambda m, a, f=function: f(m, a, [])
    is_method = hasattr(torch.Tensor, name) and hasattr(torch2rust.Tensor, name) and not outs
    if is_method and in_schema[:1] == ["self"] and "self" in call["args"]:

        def method(module, arguments, leading):
            args, kwargs = split(arguments, leading, "self")
            return getattr(arguments["self"], name)(*args[1:], **kwargs)

        yield f"Tensor.{name}", lambda m, a: method(m, a, leading)
        yield f"Tensor.{name} by name", lambda m, a: method(m, a, ["self"])


def run(way, call, device):
    def with_module(module):
        arguments = arguments_of(module, call, device)
        # `torch.manual_seed` also notes a stack trace for every device, which takes longer than the operator.
        module.default_generator.manual_seed(1)
        result = way(module, arguments)
        # What an operator has changed belongs to its result.
        tensors = [t for a in arguments.values() for t in (a if isinstance(a, list) else [a]) if is_tensor(t)]
        flat = result if isinstance(result, (list, tuple)) else [result]
        identity = [next((i for i, t in enumerate(tensors) if t is r), None) for r in flat]
        return result, tensors, identity

    return with_module


def is_known_difference(call, wrong, error):
    """Calls for which torch2rust differs on purpose. The reasons are with the test of the same calls in
    Rust, in ``is_known_difference`` and ``accepts`` of ``crates/torch2rust-parity/src/calls.rs``."""
    op, args = call["op"], call["args"]

    def neighbours(spec, order):
        step = 1
        for i in reversed(order(range(len(spec["size"])))):
            if spec["size"][i] != 1 and spec["stride"][i] != step:
                return False
            step *= spec["size"][i]
        return True

    types = {str(v["dtype"]) for v in args.values() if aten_ops.is_tensor(v)}
    if "conv" in op and isinstance(error, RuntimeError) and len(types) > 1:
        return True  # PyTorch checks the type of the bias on some paths only.
    if op == "native_batch_norm.out":  # PyTorch gives wrong numbers.
        gaps = not neighbours(args["input"], list)
        last = neighbours(args["input"], lambda dims: [d for d in dims if d != 1] + [1])
        return gaps and (args["training"] or last)
    if args.get("is_causal") and op != "_scaled_dot_product_attention_math":
        return args.get("scale") is not None and args["scale"] <= 0  # PyTorch gives NaN on one of two paths.
    if op == "linear" and call["device"] == "meta":
        return args["bias"] is not None and len(args["bias"]["size"]) > len(args["input"]["size"])
    if op in ("linear.out", "matmul.out"):
        return "must match the size of tensor b" in str(wrong)
    if op in ("to.dtype", "to.other", "copy_", "copy_.default"):  # Negative numbers have no `uint8`.
        return any("float" in t for t in types) and "uint8" in json.dumps(args)
    return False


def in_float64(call):
    return dict(call, args={n: aten_ops.in_float64(v) for n, v in call["args"].items()})


def check_elements(exact, actual):
    """Compares with elements that were computed in ``float64``."""
    pairs = [(exact, actual)]
    while pairs:
        exact, actual = pairs.pop()
        if isinstance(exact, (list, tuple)):
            pairs += zip(exact, actual)
        elif is_tensor(exact):
            actual = to_torch(actual)
            torch.testing.assert_close(actual, exact.to(actual.dtype), equal_nan=True)


def check_strides(expected, actual):
    """With groups, PyTorch puts the results of several convolutions together, each with a memory format
    that it guesses. The strides of a dimension with one element can tell, and they mean nothing."""
    def meaningful(result):
        if isinstance(result, (list, tuple)):
            return [meaningful(item) for item in result]
        if is_tensor(result):
            return [stride for size, stride in zip(result.shape, result.stride()) if size != 1]
        return None

    assert meaningful(expected) == meaningful(actual)


def compare(way, call):
    """Makes the call with both modules. Returns why they differ, or what kind of call it was."""
    device = call["device"]
    expected, wrong = outcome(run(way, call, device), torch)
    if "attempted to run this operator with Meta tensors" in str(wrong):
        # The operator has no shape function of its own, so the suite runs it on the CPU.
        device = "cpu"
        expected, wrong = outcome(run(way, call, device), torch)
        if "not implemented for" in str(wrong):
            return "skipped", None  # The kernel misses, not the shape function.
    actual, error = outcome(run(way, call, device), torch2rust)
    different = "known" if is_known_difference(call, wrong, error) else "different"
    if kind(wrong) != kind(error):
        return different, f"{wrong!r} in PyTorch, {error!r} here"
    if wrong is not None:
        return "errors", None
    # Like the suite, this looks at the elements only where they are defined.
    values = call["device"] == "cpu" and not call.get("without_values")
    values = values and call["op"].partition(".")[0] not in WITHOUT_VALUES
    try:
        if values and call.get("in_float64"):
            # PyTorch is not exact enough in `float32`.
            check(expected, actual, values=False)
            exact, _ = outcome(run(way, in_float64(call), device), torch)
            check_elements(exact, actual)
        elif call["args"].get("groups", 1) != 1:
            check_strides(expected, actual)
            check(expected, actual, values=values, skip=("stride",))
        else:
            check(expected, actual, values=values)
    except AssertionError as difference:
        return different, str(difference)[:400]
    return "results", None


@pytest.mark.parametrize("case", FAMILIES, ids=lambda case: case.name)
def test_calls(case):
    counts, failures = collections.Counter(), []
    for call in json.loads(json.dumps(case.args["calls"])):
        for name, way in ways(call):
            result, why = compare(way, call)
            counts[result] += 1
            if why and result != "known":
                failures.append((name, call, why))
    print(f"{case.name}: {dict(counts)}")
    if not counts:
        pytest.skip("PyTorch has no name in Python for any of these operators")
    if failures:
        by_name = collections.Counter(name for name, _, _ in failures)
        step = max(1, len(failures) // 12)
        shown = [f"{name} {json.dumps(call)[:600]}\n    {why}" for name, call, why in failures[::step]]
        pytest.fail(f"{len(failures)} calls differ: {dict(by_name)}\n" + "\n".join(shown[:12]))


@pytest.mark.parametrize("container", [list, tuple])
def test_foreach_inplace_returns_original_sequence(container):
    for module in (torch, torch2rust):
        tensors = container([module.tensor([-1.0, 2.0]), module.ones(1)])
        first = tensors[0]
        assert module._foreach_abs_(tensors) is tensors
        assert tensors[0] is first
        assert module._foreach_add_(tensors, 2.0) is tensors
        assert tensors[0] is first
        assert module._foreach_copy_(tensors, tensors) is tensors
