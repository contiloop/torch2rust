# SPDX-License-Identifier: BSD-3-Clause
"""The gradients of the calls in the suite ``autograd_ops``, made through Python.

The test of the same suite in Rust compares the second derivatives as well. This one shows that each function
and method passes the right arguments on, and that the results know where they come from.
"""

import collections
import contextlib
import json
import warnings

import pytest
import torch
import torch2rust
from compare import check, from_torch, is_tensor, kind, outcome
from suites import aten_ops, autograd_ops
from test_operators import convert, make, ways

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    FAMILIES = list(autograd_ops.cases())


def known_difference(call, wrong):
    """Why the result differs from PyTorch on purpose, if it does. The reasons are with the test of the same
    calls in Rust, ``crates/torch2rust-autograd/tests/common/gradients.rs``."""
    op, args, message = call["op"], call["args"], str(wrong)
    types = {json.dumps(v["dtype"]) for v in args.values() if aten_ops.is_tensor(v)}
    if op == "clamp.Tensor":
        return "doesn't match the broadcast shape" in message
    if op == "addmv":
        return 0 in args["mat"]["size"]
    if "batch_norm" in op and args["weight"] is None:
        return "proper Tensor" in message or op == "native_batch_norm_backward"
    if "conv" in op:
        return len(types) > 1 and wrong is None
    if op in ("group_norm", "native_group_norm"):
        return args["weight"] is None and args["bias"] is not None and wrong is not None
    if op == "native_layer_norm_backward":
        return args["weight"] is None and args["bias"] is not None
    if args.get("is_causal") and op != "_scaled_dot_product_attention_math":
        return args.get("scale") is not None and args["scale"] <= 0
    return False


# Their formulas are others, so the nodes have other names or numbers.
OTHER_NODES = ["cumprod_backward", "native_group_norm_backward", "_convolution_double_backward"]


def weight(module, root):
    numbers = aten_ops.pattern(root.numel(), getattr(torch, str(root.dtype).removeprefix("torch.")), 19)
    numbers = numbers if module is torch else from_torch(numbers)
    return numbers.reshape(root.shape)


def run(way, call, expands_self=False):
    def with_module(module):
        leaves = {}

        def argument(name, spec):
            tensor = make(module, spec, "cpu")
            if name in call["requires_grad"]:
                leaves[name] = tensor.requires_grad_()
                if name == "self" and call["op"].partition(".")[0].endswith("_"):
                    return tensor.clone()  # A leaf cannot be changed in place.
            return tensor

        arguments = {}
        for name, value in call["args"].items():
            if aten_ops.is_tensor(value):
                arguments[name] = argument(name, value)
            elif isinstance(value, list) and any(aten_ops.is_tensor(item) for item in value):
                arguments[name] = [argument(f"{name}.{i}", item) if item else None for i, item in enumerate(value)]
            else:
                arguments[name] = convert(module, value, "cpu")
        if expands_self:
            arguments["self"] = arguments["self"].expand(arguments["target"].shape)
        # `torch.manual_seed` also notes a stack trace for every device, which takes longer than the operator.
        module.default_generator.manual_seed(1)
        results = way(module, arguments)
        results = results if isinstance(results, (list, tuple)) else [results]
        results = [result for result in results if is_tensor(result)]
        nodes = [(r.requires_grad, type(r.grad_fn).__name__, r.output_nr) for r in results]
        if module is torch:
            results = autograd_ops.scatter_gradient_reference(call, leaves, results)
        roots = [result for result in results if result.requires_grad]
        if roots:
            module.autograd.backward(roots, [weight(module, root) for root in roots])
        return nodes, {name: leaf.grad for name, leaf in leaves.items()}

    return with_module


@pytest.mark.parametrize("case", FAMILIES, ids=lambda case: case.name)
def test_gradients(case):
    counts, failures = collections.Counter(), []
    for call in json.loads(json.dumps(case.args["calls"])):
        for name, way in ways(call):
            # Match generate.py for the new reduced convolution cases. Native
            # col2im adds already rounded patches, which differs from oneDNN
            # even for exactly representable inputs: in bfloat16 adding two
            # 1/256 terms to 1 separately gives 1, together it gives 1 + 1/128.
            native = "conv" in call["op"] and any(
                spec["dtype"] in ("float16", "bfloat16") for _, spec in autograd_ops.tensors(call["args"])
            )
            with torch.backends.mkldnn.flags(enabled=False) if native else contextlib.nullcontext():
                expected, wrong = outcome(run(way, call), torch)
            actual, error = outcome(run(way, call), torch2rust)
            is_too_small = "doesn't match the broadcast shape" in str(wrong)
            if call["op"] == "binary_cross_entropy_with_logits" and is_too_small and error is None:
                # The formula of PyTorch writes the gradient into the memory of a smaller tensor, and so
                # fails if only the target has the full size. This makes the size of both the same before.
                expected, wrong = outcome(run(way, call, expands_self=True), torch)
            why = None
            if kind(wrong) != kind(error):
                why = f"{wrong!r} in PyTorch, {error!r} here"
            elif wrong is None:
                has_float32 = "float32" in json.dumps(call["args"])
                try:
                    if call["op"] not in OTHER_NODES:
                        assert expected[0] == actual[0], "nodes"
                    # A computation is as exact as its least exact argument.
                    tolerance = (1.3e-6, 1e-5) if has_float32 else None
                    check(expected[1], actual[1], "gradient", tolerance=tolerance, skip=("stride",))
                except AssertionError as difference:
                    why = str(difference)[:400]
            if why and known_difference(call, wrong):
                counts["known"] += 1
            elif why:
                failures.append((name, call, why))
            else:
                counts["errors" if wrong else "gradients"] += 1
    print(f"{case.name}: {dict(counts)}")
    if not counts and not failures:
        pytest.skip("PyTorch has no name in Python for any of these operators")
    if failures:
        by_name = collections.Counter(name for name, _, _ in failures)
        shown = [f"{name} {json.dumps(call)[:600]}\n    {why}" for name, call, why in failures[:: max(1, len(failures) // 12)]]
        pytest.fail(f"{len(failures)} calls differ: {dict(by_name)}\n" + "\n".join(shown[:12]))
