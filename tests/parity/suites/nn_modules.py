# SPDX-License-Identifier: BSD-3-Clause
"""Modules and functions of ``torch.nn`` with their options: results, gradients and errors.

A case calls a module (``op`` is ``"module"``) or a function (``"functional"``) of the name ``args["name"]``.
``args["options"]`` has the arguments of the constructor or the function. A string that begins with ``$`` is
one of the inputs. ``args["inputs"]`` names the inputs of ``forward``.

The first output is the result. The parameters of the module follow, then the gradients that ``args["grads"]``
names, and then what the inputs are afterwards if ``args["inplace"]`` is set. ``args["error"]`` is the name of
the exception instead.
"""

import itertools

import torch
from generate import cotangent
from parity import Case
from torch import nn
from torch.nn import functional as F

FLOATS = [torch.float32, torch.float64]
SEED = 11
USES_MKL = torch.backends.mkl.is_available()


def normal(*size, dtype=torch.float32, seed=0, scale=1.0):
    generator = torch.Generator().manual_seed(seed + sum(size))
    return torch.randn(size, dtype=dtype, generator=generator) * scale


def outcome(kind, name, options, tensors, inputs, training):
    leaves = {
        key: t.clone().requires_grad_(t.is_floating_point() and key in inputs) for key, t in tensors.items()
    }
    resolved = {k: leaves[v[1:]] if isinstance(v, str) and v[0] == "$" else v for k, v in options.items()}
    args = {}
    torch.manual_seed(SEED)
    parameters = {}
    inplace = bool(options.get("inplace"))
    # A leaf cannot be changed in place.
    given = [leaves[key].clone() if inplace else leaves[key] for key in inputs]
    if kind == "module":
        module = getattr(nn, name)(**resolved)
        module.to(given[0].dtype).train(training)
        args["repr"] = repr(module)
        parameters = dict(module.named_parameters())
        output = module(*given)
    else:
        output = getattr(F, name)(*given, **resolved)
    results = [output, *parameters.values()]
    args["parameters"] = list(parameters)
    if output.requires_grad:
        output.backward(cotangent(output))
    grads = {k: t.grad for k, t in (leaves | parameters).items() if t.grad is not None}
    args["grads"] = list(grads)
    results += grads.values()
    args["inplace"] = inplace
    if inplace:
        results += given
    return args, [r.detach() for r in results]


COUNT = itertools.count()


def case(kind, name, options, tensors, inputs, training=True):
    args = {"name": name, "options": {k: str(v) if isinstance(v, torch.dtype) else v for k, v in options.items()}}
    args |= {"inputs": inputs, "training": training, "error": None, "seed": SEED}
    results = []
    try:
        more, results = outcome(kind, name, options, tensors, inputs, training)
        args |= more
    except Exception as error:  # noqa: BLE001
        args["error"] = type(error).__name__
    # The numbers come from a generator of Intel then.
    args["from_mkl"] = "ropout" in name and USES_MKL
    label = f"{next(COUNT)} {name} {args['options']} {[list(t.shape) for t in tensors.values()]}"
    return Case(label, kind, lambda *_: results, tensors, args=args)


def unary(kind, name, options_list, sizes=((3, 4), (2, 3, 4), (5,), (), (0, 3)), **more):
    for options, size, dtype in itertools.product(options_list, sizes, FLOATS):
        yield case(kind, name, options, {"input": normal(*size, dtype=dtype, scale=2.0)}, ["input"], **more)


def activations():
    inplace = [{}, {"inplace": True}]
    yield from unary("module", "Identity", [{}])
    for name in ["ReLU", "SiLU"]:
        yield from unary("module", name, inplace)
        yield from unary("functional", name.lower(), inplace)
    slopes = [{}, {"negative_slope": 0.2}, {"negative_slope": 0.3, "inplace": True}, {"negative_slope": -1.0}]
    yield from unary("module", "LeakyReLU", slopes)
    yield from unary("functional", "leaky_relu", slopes)
    yield from unary("module", "GELU", [{}, {"approximate": "tanh"}, {"approximate": "other"}])
    yield from unary("functional", "gelu", [{}, {"approximate": "tanh"}])
    for name in ["Sigmoid", "Tanh"]:
        yield from unary("module", name, [{}])
        yield from unary("functional", name.lower(), [{}])
    sizes = [(3, 4), (2, 3, 4), (5,), (), (0, 3), (2, 3, 2, 2)]
    dims = [{"dim": dim} for dim in [None, 0, 1, -1, 5]]
    for name in ["Softmax", "LogSoftmax"]:
        yield from unary("module", name, dims, sizes)
    for name in ["softmax", "log_softmax"]:
        yield from unary("functional", name, dims, sizes)
        yield from unary("functional", name, [{"dim": 1, "dtype": torch.float64}], [(3, 4)])


def layers():
    for bias, size, dtype in itertools.product([True, False], [(3, 4), (4,), (2, 3, 4), (0, 4), (3, 5), ()], FLOATS):
        options = {"in_features": 4, "out_features": 6, "bias": bias}
        yield case("module", "Linear", options, {"input": normal(*size, dtype=dtype)}, ["input"])
    weight, bias = normal(6, 4, seed=1), normal(6, seed=2)
    for size in [(3, 4), (2, 3, 4)]:
        tensors = {"input": normal(*size), "weight": weight, "bias": bias}
        yield case("functional", "linear", {"bias": "$bias"}, tensors, ["input", "weight"])
        yield case("functional", "linear", {}, tensors, ["input", "weight"])
    for options in [{}, {"start_dim": 0}, {"start_dim": 0, "end_dim": 1}, {"start_dim": -2}, {"start_dim": 2, "end_dim": 1}]:
        for size in [(2, 3, 4), (2, 3, 4, 5), (3,), ()]:
            yield case("module", "Flatten", options, {"input": normal(*size)}, ["input"])


def dropouts():
    options = [{}, {"p": 0.2}, {"p": 0.0}, {"p": 1.0}, {"p": 0.7, "inplace": True}, {"p": -0.1}, {"p": 1.5}]
    for training in [True, False]:
        yield from unary("module", "Dropout", options, [(3, 4), (40, 7), (0, 3)], training=training)
        yield from unary("functional", "dropout", [o | {"training": training} for o in options], [(3, 4), (40, 7)])


def losses():
    reductions = [{}, {"reduction": "none"}, {"reduction": "sum"}, {"reduction": "mean"}]
    for dtype, reduction in itertools.product(FLOATS, reductions):
        for name, function in [("L1Loss", "l1_loss"), ("MSELoss", "mse_loss")]:
            for size, other in [((3, 4), (3, 4)), ((), ()), ((0, 2), (0, 2)), ((3, 4), (4,)), ((3, 4), (3,))]:
                tensors = {"input": normal(*size, dtype=dtype), "target": normal(*other, dtype=dtype, seed=5)}
                yield case("module", name, reduction, tensors, ["input", "target"])
                yield case("functional", function, reduction, tensors, ["input", "target"])
            tensors = {"input": normal(3, 4, dtype=dtype), "target": normal(3, 4, dtype=dtype, seed=5)}
            for size in [(3, 4), (4,)]:
                weighted = tensors | {"weight": normal(*size, dtype=dtype, seed=6).abs()}
                yield case("functional", function, reduction | {"weight": "$weight"}, weighted, ["input", "target"])

        for size in [(5, 3), (3,), (4, 3, 2)]:
            logits = normal(*size, dtype=dtype)
            classes = torch.arange(max(logits.numel() // 3, 1)) * 2 % 3
            target = classes.reshape(size[:1] + size[2:] if len(size) > 1 else ())
            probabilities = normal(*size, dtype=dtype, seed=3).softmax(min(1, len(size) - 1))
            weight = torch.tensor([0.5, 2.0, 1.5], dtype=dtype)
            for more, ignore in itertools.product([{}, {"weight": "$weight"}], [{}, {"ignore_index": 2}]):
                options = reduction | more | ignore
                tensors = {"input": logits.log_softmax(min(1, len(size) - 1)), "target": target, "weight": weight}
                yield case("module", "NLLLoss", options, tensors, ["input", "target"])
                yield case("functional", "nll_loss", options, tensors, ["input", "target"])
                for smoothing in [{}, {"label_smoothing": 0.1}]:
                    tensors = {"input": logits, "target": target, "weight": weight}
                    yield case("module", "CrossEntropyLoss", options | smoothing, tensors, ["input", "target"])
                    yield case("functional", "cross_entropy", options | smoothing, tensors, ["input", "target"])
                    if not ignore:
                        tensors = {"input": logits, "target": probabilities, "weight": weight}
                        yield case("module", "CrossEntropyLoss", options | smoothing, tensors, ["input", "target"])

        logits, labels = normal(4, 3, dtype=dtype), (normal(4, 3, dtype=dtype, seed=9) > 0).to(dtype)
        for given in itertools.product([None, (4, 3), (3,), (2,)], [None, (3,)]):
            options, tensors = dict(reduction), {"input": logits, "target": labels}
            for key, size in zip(["weight", "pos_weight"], given):
                if size is not None:
                    options[key] = f"${key}"
                    tensors[key] = normal(*size, dtype=dtype, seed=4).abs()
            yield case("module", "BCEWithLogitsLoss", options, tensors, ["input", "target"])
            yield case("functional", "binary_cross_entropy_with_logits", options, tensors, ["input", "target"])

    # Mistakes.
    integers = {"input": normal(3, 4), "target": torch.tensor([0, 9, 1])}
    yield case("module", "CrossEntropyLoss", {}, integers, ["input", "target"])
    yield case("module", "NLLLoss", {}, integers, ["input", "target"])
    for size in [(4,), (3, 1)]:
        tensors = {"input": normal(3, 4), "target": normal(*size)}
        yield case("module", "BCEWithLogitsLoss", {}, tensors, ["input", "target"])
        yield case("module", "CrossEntropyLoss", {}, tensors, ["input", "target"])


def cases():
    for family in [activations, layers, dropouts, losses]:
        yield from family()
