# SPDX-License-Identifier: BSD-3-Clause
"""Modules and functions of ``torch.nn`` with their options: results, gradients and errors.

A case calls a module (``op`` is ``"module"``) or a function (``"functional"``) of the name ``args["name"]``.
``args["options"]`` has the arguments of the constructor or the function. A string that begins with ``$`` is
one of the inputs, or a new module after ``$module``. ``args["inputs"]`` names the inputs of ``forward``, and
``args["call"]`` has its optional arguments. ``TransformerEncoder`` gets the options of its layer as well.
``args["only_on"]`` is the type of the device for which PyTorch has this result.

The first output is the result, with ``args["more"]`` further ones. The parameters and the buffers of the module
follow, as they are after the call, then the gradients that ``args["grads"]`` names, and then what the inputs are
afterwards if ``args["inplace"]`` is set. ``args["error"]`` is the name of the exception instead, and
``args["message"]`` its text.
"""

import contextlib
import itertools

import torch
from generate import cotangent
from parity import Case
from torch import nn
from torch.nn import functional as F

FLOATS = [torch.float32, torch.float64]
INFINITY = float("inf")
SEED = 11


def normal(*size, dtype=torch.float32, seed=0, scale=1.0):
    generator = torch.Generator().manual_seed(seed + sum(size))
    return torch.randn(size, dtype=dtype, generator=generator) * scale


def resolve(options, leaves):
    """Puts the tensors and modules there that strings stand for."""

    def value(v):
        if not isinstance(v, str) or v[0] != "$":
            return v
        return getattr(nn, v.split()[1])() if v.startswith("$module ") else leaves[v[1:]]

    return {k: value(v) for k, v in options.items()}


def build(name, options):
    if name != "TransformerEncoder":
        module = nn
        for part in name.split("."):
            module = getattr(module, part)
        return module(**options)
    frozen = options.pop("frozen", False)
    own = {name: options.pop(name) for name in ["num_layers", "norm", "enable_nested_tensor"] if name in options}
    if "norm" in own:
        own["norm"] = nn.LayerNorm(own["norm"])
    module = nn.TransformerEncoder(nn.TransformerEncoderLayer(**options), **own)
    return module.requires_grad_(not frozen)


def outcome(kind, name, options, tensors, inputs, training, call):
    has_grad = {*inputs} if not options.get("frozen") else set()
    leaves = {
        key: t.clone().requires_grad_(t.is_floating_point() and key in has_grad) for key, t in tensors.items()
    }
    resolved = resolve(options, leaves)
    args = {}
    torch.manual_seed(SEED)
    parameters, first = {}, []
    inplace = bool(options.get("inplace"))
    # A leaf cannot be changed in place.
    given = [leaves[key].clone() if inplace else leaves[key] for key in inputs]
    if kind == "module":
        module = build(name, resolved)
        if given[0].is_floating_point():
            module.to(given[0].dtype)
            if given[0].device.type != "cpu":
                module.to(given[0].device)
        module.train(training)
        args["repr"] = repr(module)
        parameters = dict(module.named_parameters())
        first = [parameter.detach().clone() for parameter in parameters.values()]
        output = module(*given, **resolve(call, leaves))
    else:
        output = getattr(F, name)(*given, **resolved)
    more = []
    if isinstance(output, tuple):
        output, *more = output
        more = [x for x in more if x is not None]
    args["more"] = len(more)
    # What the forward pass has changed.
    buffers = dict(module.named_buffers()) if kind == "module" else {}
    results = [output, *more, *parameters.values(), *buffers.values()]
    args["parameters"], args["buffers"] = list(parameters), list(buffers)
    if output.requires_grad:
        output.backward(cotangent(output))
    grads = {k: t.grad for k, t in (leaves | parameters).items() if t.grad is not None}
    args["grads"] = list(grads)
    results += grads.values()
    args["inplace"] = inplace
    if inplace:
        results += given
    # The parameters before the call, which can change them.
    results += first
    return args, [r.detach() for r in results]


COUNT = itertools.count()


def in_other_type(tensors, given, wanted):
    return [t.to(wanted) if t.dtype == given else t for t in tensors]


def case(kind, name, options, tensors, inputs, training=True, call=None, in_float64=False):
    # JSON has no infinity.
    text = lambda v: str(v) if isinstance(v, torch.dtype) or v == INFINITY else v
    args = {"name": name, "options": {k: text(v) for k, v in options.items()}, "call": call or {}}
    args |= {"inputs": inputs, "training": training, "error": None, "seed": SEED}
    results = []
    try:
        given = tensors
        if in_float64:
            given = dict(zip(tensors, in_other_type(tensors.values(), torch.float32, torch.float64)))
        more, results = outcome(kind, name, options, given, inputs, training, call or {})
        if in_float64:
            results = in_other_type(results, torch.float64, torch.float32)
        args |= more
    except Exception as error:  # noqa: BLE001
        args["error"], args["message"] = type(error).__name__, str(error)
    label = f"{next(COUNT)} {name} {args['options']} {[list(t.shape) for t in tensors.values()]}"
    label += f" {call}" if call else ""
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
    for training in [False, True]:
        yield case("module", "RReLU", {}, {"input": normal(2, 3)}, ["input"], training=training)
        yield case("module", "RReLU", {"lower": 0.1, "upper": 0.3, "inplace": True}, {"input": normal(2, 3)}, ["input"], training=training)
        yield case("functional", "rrelu", {"lower": 0.1, "upper": 0.3, "training": training}, {"input": normal(2, 3)}, ["input"])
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
    for dims in (1, 2, 3):
        for kind in ("Constant", "Reflection", "Replication", "Circular", "Zero"):
            options = {"padding": (1, 2) * dims}
            if kind == "Constant":
                options["value"] = 1.5
            yield case("module", f"{kind}Pad{dims}d", options, {"input": normal(2, *([4] * dims))}, ["input"])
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
    for layer, function, shape in [
        ("Dropout1d", "dropout1d", (2, 3, 4)),
        ("Dropout2d", "dropout2d", (2, 3, 4, 2)),
        ("Dropout3d", "dropout3d", (2, 3, 2, 3, 2)),
        ("AlphaDropout", "alpha_dropout", (3, 4)),
        ("FeatureAlphaDropout", "feature_alpha_dropout", (2, 3, 4)),
    ]:
        shapes = [shape, shape[1:]] if function in ("dropout1d", "dropout3d") else [shape]
        for training in [True, False]:
            opts = [{"p": 0.3}, {"p": 0.4, "inplace": True}]
            yield from unary("module", layer, opts, shapes, training=training)
            yield from unary("functional", function, [o | {"training": training} for o in opts], shapes)
        yield from unary("functional", function, [{}], [shape])

    options = [{}, {"p": 0.2}, {"p": 0.0}, {"p": 1.0}, {"p": 0.7, "inplace": True}, {"p": -0.1}, {"p": 1.5}]
    for training in [True, False]:
        yield from unary("module", "Dropout", options, [(3, 4), (40, 7), (0, 3)], training=training)
        yield from unary("functional", "dropout", [o | {"training": training} for o in options], [(3, 4), (40, 7)])


def convolutions():
    options = [
        {"kernel_size": 3},
        {"kernel_size": 3, "stride": 2, "padding": 1},
        {"kernel_size": 1, "bias": False},
        {"kernel_size": 2, "dilation": 2, "groups": 2},
        {"kernel_size": 3, "groups": 4, "padding": 2, "bias": False},
        {"kernel_size": 3, "padding": "same"},
        {"kernel_size": 4, "padding": "same", "dilation": 1},
        {"kernel_size": 2, "padding": "valid"},
        *({"kernel_size": 3, "padding": 2, "padding_mode": mode} for mode in ["reflect", "replicate", "circular"]),
        {"kernel_size": 2, "padding": "same", "padding_mode": "circular"},
        # Mistakes.
        {"kernel_size": 3, "groups": 3},
        {"kernel_size": 3, "groups": 0},
        {"kernel_size": 3, "stride": 2, "padding": "same"},
        {"kernel_size": 9},
        {"kernel_size": 3, "padding": 7, "padding_mode": "reflect"},
        {"kernel_size": 3, "padding": 8, "padding_mode": "circular"},
    ]  # fmt: skip
    each = [
        {"kernel_size": (3, 2), "stride": (2, 1), "padding": (0, 1), "dilation": (1, 2)},
        {"kernel_size": (1, 5), "padding": "same"},
        {"kernel_size": (2, 3), "padding": (1, 2), "padding_mode": "replicate"},
    ]
    for option, dtype in itertools.product(options, FLOATS):
        channels = {"in_channels": 4, "out_channels": 8}
        for name, sizes in [("Conv1d", [(2, 4, 7), (4, 7)]), ("Conv2d", [(2, 4, 7, 6), (4, 7, 6), (4, 7)])]:
            for size in sizes:
                yield case("module", name, channels | option, {"input": normal(*size, dtype=dtype)}, ["input"])
    for option, size in itertools.product(each, [(3, 4, 6, 8), (0, 4, 6, 8)]):
        yield case("module", "Conv2d", {"in_channels": 4, "out_channels": 6} | option, {"input": normal(*size)}, ["input"])
    yield case("module", "Conv1d", {"in_channels": 4, "out_channels": 6, "kernel_size": (3,), "stride": (2,)}, {"input": normal(2, 4, 9)}, ["input"])
    for name, size, kernel in [("conv1d", (2, 4, 9), (3,)), ("conv2d", (2, 4, 9, 7), (3, 2))]:
        tensors = {"input": normal(*size), "weight": normal(6, 2, *kernel, seed=1), "bias": normal(6, seed=2)}
        for option in [{}, {"stride": 2, "padding": 1}, {"padding": "same", "dilation": 2}, {"padding": "valid"}, {"stride": 2, "padding": "same"}]:
            yield case("functional", name, option | {"groups": 2, "bias": "$bias"}, tensors, ["input", "weight"])
            yield case("functional", name, option | {"groups": 2}, tensors, ["input", "weight"])


def volume_and_signal_poolings():
    for dtype in FLOATS:
        for rank, shape in [(1, (2, 3, 7)), (2, (2, 3, 5, 7)), (3, (1, 2, 4, 5, 6))]:
            tensors = {"input": normal(*shape, dtype=dtype)}
            yield case("module", f"LPPool{rank}d", {"norm_type": 2.0, "kernel_size": 2}, tensors, ["input"])
            for reduction in ("Max", "Avg"):
                if rank != 2:
                    yield case("module", f"{reduction}Pool{rank}d", {"kernel_size": 2}, tensors, ["input"])
                if rank != 2 or reduction == "Max":
                    yield case("module", f"Adaptive{reduction}Pool{rank}d", {"output_size": 3}, tensors, ["input"])


def image_blocks():
    for dtype in FLOATS:
        for batch in [(), (0,), (2,)]:
            for options in [dict(kernel_size=2), dict(kernel_size=(2, 3), padding=(1, 0), dilation=(2, 1), stride=(1, 2))]:
                image = normal(*batch, 2, 4, 5, dtype=dtype)
                blocks = F.unfold(image, **options)
                yield case("module", "Unfold", options, {"input": image}, ["input"])
                yield case("module", "Fold", dict(output_size=(4, 5), **options), {"input": blocks}, ["input"])


def poolings():
    yield from volume_and_signal_poolings()
    sizes = [(2, 3, 8, 9), (3, 8, 9), (0, 3, 8, 9), (8, 9)]
    windows = [
        {"kernel_size": 2},
        {"kernel_size": 3, "stride": 2, "padding": 1},
        {"kernel_size": (3, 2), "stride": (2, 1), "ceil_mode": True},
        {"kernel_size": 2, "padding": 2},
        {"kernel_size": 11},
    ]
    more = [{"count_include_pad": False}, {"divisor_override": 3}, {"divisor_override": 0}]
    for size, dtype in itertools.product(sizes, FLOATS):
        # No two elements are equal, because the gradient goes to one of the largest.
        tensors = {"input": normal(*size, dtype=dtype)}
        for options in [*windows, {"kernel_size": 3, "dilation": 2}, {"kernel_size": 2, "dilation": (1, 3), "stride": 1}]:
            yield case("module", "MaxPool2d", options, tensors, ["input"])
            yield case("functional", "max_pool2d", options, tensors, ["input"])
        for options in [*windows, *({"kernel_size": 3, "stride": 2, "padding": 1} | option for option in more)]:
            yield case("module", "AvgPool2d", options, tensors, ["input"])
            yield case("functional", "avg_pool2d", options, tensors, ["input"])
        for output_size in [1, 5, (3, 4), (None, 2), (None, None), (10, 12)]:
            yield case("module", "AdaptiveAvgPool2d", {"output_size": output_size}, tensors, ["input"])
            yield case("functional", "adaptive_avg_pool2d", {"output_size": output_size}, tensors, ["input"])


def batch_norms():
    for dtype, training in itertools.product(FLOATS, [True, False]):
        for rank in (1, 2, 3):
            name = f"InstanceNorm{rank}d"
            for shape in [(3,) + (4,) * rank, (2, 3) + (2,) * rank, (2, 3) + (1,) * rank]:
                for opts in [{}, {"affine": True, "track_running_stats": True}, {"affine": True, "bias": False}]:
                    yield case("module", name, {"num_features": 3} | opts,
                               {"input": normal(*shape, dtype=dtype)}, ["input"], training)
        for opts in [{"normalized_shape": [4]}, {"normalized_shape": [3, 4], "elementwise_affine": False, "eps": 0.01}]:
            yield case("module", "RMSNorm", opts, {"input": normal(2, 3, 4, dtype=dtype)}, ["input"], training)
        for size, shape in [(2, (2, 3, 4)), (3, (2, 4, 3, 2)), (4, (2, 3, 2, 2, 2))]:
            yield case("module", "LocalResponseNorm", {"size": size},
                       {"input": normal(*shape, dtype=dtype)}, ["input"], training)
    options = [{}, {"momentum": None}, {"affine": False}, {"track_running_stats": False}, {"bias": False}, {"eps": 1e-3, "momentum": 0.3}, {"eps": 0.0}]
    for option, dtype, training in itertools.product(options, FLOATS, [True, False]):
        for name, sizes in [("BatchNorm1d", [(5, 3), (4, 3, 6), (1, 3), (3,)]), ("BatchNorm2d", [(4, 3, 5, 6), (1, 3, 1, 1), (3, 5, 6), (2, 4, 3, 3)]), ("BatchNorm3d", [(2, 3, 2, 4, 5), (1, 3, 1, 1, 1), (2, 3, 4, 5), (2, 4, 2, 3, 3)])]:
            for size in sizes:
                tensors = {"input": normal(*size, dtype=dtype, scale=2.0)}
                yield case("module", name, {"num_features": 3} | option, tensors, ["input"], training)
        tensors = {"input": normal(4, 3, 5, 6, dtype=dtype), "weight": normal(3, dtype=dtype, seed=1), "bias": normal(3, dtype=dtype, seed=2)}
        tensors |= {"running_mean": normal(3, dtype=dtype, seed=3), "running_var": normal(3, dtype=dtype, seed=4).abs()}
        running = {"running_mean": "$running_mean", "running_var": "$running_var"}
        more = {key: value for key, value in option.items() if key in ("eps", "momentum") and value is not None}
        for given in [running, {"running_mean": None, "running_var": None}]:
            for affine in [{}, {"weight": "$weight", "bias": "$bias"}]:
                yield case("functional", "batch_norm", given | affine | more | {"training": training}, tensors, ["input"], training)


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
            classes = torch.tensor([i * 2 % 3 for i in range(max(logits.numel() // 3, 1))])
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


def embeddings():
    table = normal(6, 3, seed=1)
    options = [{}, {"padding_idx": 2}, {"padding_idx": -1}, {"padding_idx": 0, "scale_grad_by_freq": True}]
    options += [{"max_norm": 1.0}, {"max_norm": 1.5, "norm_type": 1.0, "padding_idx": 4}, {"max_norm": 100.0}]
    options += [{"max_norm": 0.5, "norm_type": INFINITY}, {"padding_idx": 6}, {"padding_idx": -7}]
    indices = [[2, 0, 5, 2], [[1, 2, 2], [4, 2, 0]], 3, [], [[[5]]], [6], [-1]]
    for option, index, kind in itertools.product(options, indices, [torch.int64, torch.int32]):
        tensors = {"input": torch.tensor(index, dtype=kind), "weight": table}
        yield case("functional", "embedding", option, tensors, ["input", "weight"])
        size = {"num_embeddings": 6, "embedding_dim": 3}
        # The type of the module is that of its input, so its weights stay as they were made.
        yield case("module", "Embedding", size | option, {"input": tensors["input"]}, ["input"])
    tensors = {"input": torch.tensor([1, 3]), "weight": table}
    for option in [{}, {"freeze": False}, {"freeze": False, "padding_idx": 1, "max_norm": 0.7}, {"padding_idx": 9}]:
        given = {"embeddings": "$weight"} | option
        yield case("module", "Embedding.from_pretrained", given, tensors, ["input"])
    yield case("module", "Embedding.from_pretrained", {"embeddings": "$weight"}, tensors | {"weight": normal(6)}, ["input"])
    yield case("functional", "embedding", {}, {"input": normal(3), "weight": table}, ["input", "weight"])


def normalizations():
    for dtype in FLOATS:
        for shape, size in [((4,), (3, 4)), ((3, 4), (2, 3, 4)), ((4,), (4,)), ((4,), (0, 4)), ((4,), (3, 5)), ((3, 4), (4,))]:
            for more in [{}, {"bias": False}, {"elementwise_affine": False}, {"eps": 0.1}]:
                # Python prints this list as a tuple.
                options = {"normalized_shape": list(shape)} | more
                yield case("module", "LayerNorm", options, {"input": normal(*size, dtype=dtype)}, ["input"])
            tensors = {"input": normal(*size, dtype=dtype), "weight": normal(*shape, dtype=dtype), "bias": normal(*shape, dtype=dtype, seed=3)}
            for names in [["weight", "bias"], ["weight"], []]:
                options = {"normalized_shape": list(shape), "eps": 0.01} | {name: f"${name}" for name in names}
                yield case("functional", "layer_norm", options, tensors, ["input"])
        yield case("module", "LayerNorm", {"normalized_shape": 4}, {"input": normal(3, 4, dtype=dtype)}, ["input"])
        for groups, size in itertools.product([1, 2, 4, 3], [(2, 4), (2, 4, 3), (2, 4, 3, 2), (1, 4), (0, 4, 2), (2, 5, 3), (4,)]):
            # A group with one element is its own mean, so the result is 0. In ``float32``, the original
            # computes the variance as the difference of two close numbers, and gets 0.00002.
            exactly = {"in_float64": dtype == torch.float32 and size == (2, 4) and groups == 4}
            for more in [{}, {"bias": False}, {"affine": False}, {"eps": 0.1}]:
                options = {"num_groups": groups, "num_channels": 4} | more
                yield case("module", "GroupNorm", options, {"input": normal(*size, dtype=dtype)}, ["input"], **exactly)
            tensors = {"input": normal(*size, dtype=dtype), "weight": normal(4, dtype=dtype), "bias": normal(4, dtype=dtype, seed=3)}
            for names in [["weight", "bias"], ["weight"], []]:
                options = {"num_groups": groups, "eps": 0.01} | {name: f"${name}" for name in names}
                yield case("functional", "group_norm", options, tensors, ["input"], **exactly)


def masks(length, places, dtype):
    """Masks for a query with ``length`` places: hidden with ``True``, added, and causal."""
    hidden = normal(length, places, seed=4) > 0.4
    hidden[:, 0] = False
    return {"hidden": hidden, "added": normal(length, places, dtype=dtype, seed=8)}


def attentions():
    """``MultiheadAttention``, whose inputs after the first three are options of ``forward``."""
    for dtype in FLOATS:
        q, k, v = normal(5, 2, 8, dtype=dtype), normal(6, 2, 8, dtype=dtype), normal(6, 2, 8, dtype=dtype, seed=3)
        size = {"embed_dim": 8, "num_heads": 2}
        padding = torch.tensor([[False] * 4 + [True] * 2, [False] * 6])
        with_masks = {"query": q, "key": k, "value": v, "padding": padding} | masks(5, 6, dtype)
        # One mask for each head of each sample, and one for the place of padding.
        with_masks["each"] = normal(4, 5, 6, seed=4) > 0.5
        with_masks["each"][..., 1] = False
        with_masks["added_padding"] = normal(2, 6, dtype=dtype)
        calls = [{}, {"need_weights": False}, {"average_attn_weights": False}]
        for mask, pad in itertools.product([None, "hidden", "added", "each"], [None, "padding", "added_padding"]):
            for call in calls:
                more = {"attn_mask": f"${mask}"} if mask else {}
                more |= {"key_padding_mask": f"${pad}"} if pad else {}
                yield attention(size, call | more, with_masks, [q, k, v])
        for more, call in itertools.product(
            [{"bias": False}, {"add_bias_kv": True}, {"add_zero_attn": True}, {"add_bias_kv": True, "add_zero_attn": True, "bias": False}, {"num_heads": 8}],
            [{}, {"need_weights": False}, {"need_weights": False, "attn_mask": "$hidden"}, {"attn_mask": "$added", "key_padding_mask": "$added_padding"}],
        ):  # fmt: skip
            yield attention(size | more, call, with_masks, [q, k, v])
        # Other widths of the key and the value.
        narrow = with_masks | {"key": normal(6, 2, 3, dtype=dtype), "value": normal(6, 2, 7, dtype=dtype)}
        for more, call in itertools.product([{}, {"bias": False}, {"add_bias_kv": True}], calls[:2]):
            yield attention(size | {"kdim": 3, "vdim": 7} | more, call, narrow, None)
        # The same tensor several times, for which there are shorter ways.
        for names, call, batch_first in itertools.product(["xxx", "xyy", "xyx"], calls[:2], [False, True]):
            tensors = {"x": normal(5, 5, 8, dtype=dtype), "y": normal(5, 5, 8, dtype=dtype, seed=6)}
            tensors["causal"] = torch.full((5, 5), -INFINITY, dtype=dtype).triu(1)
            options = size | {"batch_first": batch_first}
            yield attention(options, call, tensors, None, list(names))
            for is_causal in [{}, {"is_causal": True}]:
                yield attention(options, call | {"attn_mask": "$causal"} | is_causal, tensors, None, list(names))
        # Without a batch.
        single = {name: x[:, 0] for name, x in with_masks.items() if name in ["query", "key", "value"]}
        single |= {"padding": padding[0], "hidden": with_masks["hidden"], "each": with_masks["each"][:2]}
        for batch_first, call in itertools.product([False, True], calls):
            for more in [{}, {"key_padding_mask": "$padding"}, {"attn_mask": "$hidden"}, {"attn_mask": "$each"}]:
                yield attention(size | {"batch_first": batch_first}, call | more, single, None)
        # Dropout, which draws the same numbers on the CPU, and none in evaluation mode.
        for training, call in itertools.product([True, False], calls[:2]):
            yield attention(size | {"dropout": 0.4}, call, with_masks, None, training=training)

    # Mistakes.
    q = normal(5, 2, 8)
    tensors = {"query": q, "key": q, "value": q, "flat": q[:, 0], "long": normal(6, 2, 8), "narrow": normal(5, 2, 7)}
    tensors |= {"mask": normal(5, 4), "numbers": torch.ones(5, 5, dtype=torch.int64), "four": normal(1, 1, 5, 5)}
    tensors |= {"padding": torch.zeros(2, 4, dtype=torch.bool), "line": torch.zeros(5, dtype=torch.bool)}
    for call in [{"attn_mask": "$mask"}, {"attn_mask": "$numbers"}, {"attn_mask": "$four"}, {"key_padding_mask": "$padding"}, {"key_padding_mask": "$line"}, {"is_causal": True}]:  # fmt: skip
        yield attention(size, call, tensors, None)
    for names in [["query", "flat", "flat"], ["flat", "key", "key"], ["query", "long", "key"], ["narrow"] * 3, ["mask", "four", "four"], ["line"] * 3]:
        yield attention(size, {}, tensors, None, names)
    for options in [{"embed_dim": 8, "num_heads": 3}, {"embed_dim": 0, "num_heads": 1}, {"embed_dim": 8, "num_heads": 0}]:
        yield attention(options, {}, tensors, None)


def attention_functions():
    """``multi_head_attention_forward`` with what the module never passes: a key and a value that are projected
    already, and arguments that do not belong together."""
    tensors = {"query": normal(5, 2, 8), "key": normal(6, 2, 8), "value": normal(6, 2, 8, seed=3)}
    # Weights as large as those of a new model. With larger ones, the gradients are small differences of large
    # numbers, of which ``float32`` keeps fewer digits than the test asks for, also in the original.
    weight = lambda *size, seed=0: normal(*size, seed=seed, scale=0.25)
    tensors |= {"packed": weight(24, 8, seed=1), "in_bias": weight(24, seed=2), "out": weight(8, 8, seed=5)}
    tensors |= {"static": normal(4, 7, 4, seed=6), "few": normal(3, 7, 4), "thin": normal(4, 7, 3)}
    tensors |= {"place": weight(1, 1, 8), "square": weight(8, 8, seed=9), "flat": weight(7, 8), "short_bias": weight(21)}
    fixed = {"embed_dim_to_check": 8, "num_heads": 2, "in_proj_weight": "$packed", "in_proj_bias": "$in_bias"}
    fixed |= {"bias_k": None, "bias_v": None, "add_zero_attn": False, "dropout_p": 0.0}
    fixed |= {"out_proj_weight": "$out", "out_proj_bias": None}
    static = {"static_k": "$static", "static_v": "$static"}
    separate = {"use_separate_proj_weight": True} | {f"{name}_proj_weight": "$square" for name in "qkv"}
    changes = [{}, static, static | {"add_zero_attn": True}, separate, separate | {"in_proj_bias": None}]
    changes += [{"dropout_p": 0.5}, {"dropout_p": 0.5, "training": False}]
    changes += [{"static_k": "$few"}, {"static_k": "$thin"}, {"static_v": "$few"}, {"static_v": "$thin"}]
    changes += [static | {"bias_k": "$place", "bias_v": "$place"}, {"bias_k": "$place"}, {"bias_v": "$place"}]
    changes += [{"embed_dim_to_check": 9}, {"num_heads": 3}, {"in_proj_weight": None}, {"use_separate_proj_weight": True}]
    changes += [separate | {f"{name}_proj_weight": other} for name in "qkv" for other in [None, "$flat"]]
    changes += [separate | {"in_proj_bias": "$short_bias"}]
    for change, call in itertools.product(changes, [{}, {"need_weights": False}]):
        options = fixed | change | call
        used = {v[1:] for v in options.values() if isinstance(v, str)} | {"query", "key", "value"}
        given = {name: x for name, x in tensors.items() if name in used}
        yield case("functional", "multi_head_attention_forward", options, given, ["query", "key", "value"])


def attention(options, call, tensors, _, names=("query", "key", "value"), training=True):
    used = {v[1:] for v in call.values() if isinstance(v, str)}
    tensors = {name: x for name, x in tensors.items() if name in used or name in names}
    return case("module", "MultiheadAttention", options, tensors, list(names), training, call)


def transformers():
    size = {"d_model": 8, "nhead": 2, "dim_feedforward": 12}
    for dtype in FLOATS:
        src = normal(3, 5, 8, dtype=dtype)
        padding = torch.tensor([[False] * 5, [False] * 3 + [True] * 2, [False, True, True, True, True]])
        holes = torch.tensor([[False] * 5, [False, True, False, False, True], [False] * 5])
        tensors = {"src": src, "padding": padding, "holes": holes, "single": src[0], "line": padding[1]}
        tensors |= {"causal": torch.full((5, 5), -INFINITY, dtype=dtype).triu(1), "hidden": masks(5, 5, dtype)["hidden"]}
        tensors |= {"added": normal(3, 5, dtype=dtype), "all_hidden": torch.tensor([[False] * 5, [True] * 5, [False] * 5])}
        layers = [
            {"batch_first": True},
            {"batch_first": True, "norm_first": True, "activation": "gelu"},
            {"batch_first": True, "bias": False, "layer_norm_eps": 0.1},
            {"batch_first": True, "activation": "$module GELU", "nhead": 4},
            {"batch_first": True, "activation": "$module Tanh", "nhead": 1},
        ]
        mask, pad = "src_mask", "src_key_padding_mask"
        calls = [{}, {mask: "$causal"}, {mask: "$causal", "is_causal": True}, {mask: "$hidden"}, {pad: "$padding"}]
        calls += [{pad: "$holes"}, {pad: "$added"}, {mask: "$hidden", pad: "$padding"}]
        for more, call, training in itertools.product(layers, calls, [True, False]):
            options = size | {"dropout": 0.0} | more
            yield from transformer("TransformerEncoderLayer", options, call, tensors, "src", training)
        for more in [{"num_layers": 2}, {"num_layers": 1, "norm": 8}, {"num_layers": 2, "enable_nested_tensor": False, "norm": 8}]:
            for layer, call, training in itertools.product(layers[:4], [*calls, {pad: "$all_hidden"}], [True, False]):
                call = {"mask" if name == mask else name: value for name, value in call.items()}
                options = size | {"dropout": 0.0} | layer | more
                yield from transformer("TransformerEncoder", options, call, tensors, "src", training)
                # Without gradients, PyTorch takes shorter ways, and leaves out what is hidden.
                if not training:
                    yield from transformer("TransformerEncoder", options | {"frozen": True}, call, tensors, "src", training)
        for call in [{}, {pad: "$line"}]:
            yield from transformer("TransformerEncoderLayer", size | {"dropout": 0.0}, call, tensors, "single", True)
            yield from transformer("TransformerEncoder", size | {"dropout": 0.0, "num_layers": 1}, call, tensors, "single", True)
        # The batch second, and dropout.
        for more, training in itertools.product([{}, {"dropout": 0.3}, {"norm_first": True, "dropout": 0.3}], [True, False]):
            yield from transformer("TransformerEncoderLayer", size | more, {}, tensors, "src", training)
            yield from transformer("TransformerEncoder", size | more | {"num_layers": 2}, {}, tensors, "src", training)
    for options in [{"activation": "tanh"}, {"nhead": 3}, {"dropout": 1.5}]:
        yield from transformer("TransformerEncoderLayer", size | options, {}, tensors, "src", True)
    yield from transformer("TransformerEncoder", size | {"num_layers": 0}, {}, tensors, "src", True)
    yield from transformer("TransformerEncoderLayer", size, {"is_causal": True}, tensors, "src", True)


def transformer(name, options, call, tensors, src, training):
    used = {v[1:] for v in call.values() if isinstance(v, str)}
    tensors = {key: x for key, x in tensors.items() if key == src or key in used}
    make = lambda: case("module", name, options, tensors, [src], training, call)
    if not options.get("frozen") or "src_key_padding_mask" not in call:
        yield make()
        return
    # Without gradients and training, the shorter ways of the original contradict its other ways and its
    # documentation in two points. They take a number that a mask should add for a place to hide, and they
    # return NaN if a mask hides everything, unless they leave out the hidden places altogether.
    leaves_out = options.get("enable_nested_tensor", True) and not options.get("norm_first")
    padding = call["src_key_padding_mask"]
    is_wrong = padding == "$added" or (padding == "$all_hidden" and not leaves_out)
    # On ``mps``, the original leaves out nothing.
    ways = [(None, False)] if is_wrong else [("cpu", True), ("mps", False)]
    for device, is_short in ways:
        torch.backends.mha.set_fastpath_enabled(is_short)
        try:
            result = make()
        finally:
            torch.backends.mha.set_fastpath_enabled(True)
        result.args["only_on"] = device
        yield result


def normalize_vectors():
    options = [{}, {"dim": -1, "p": 1.0}, {"dim": (0, -1), "p": 3.0, "eps": 10.0}]
    yield from unary("functional", "normalize", options, [(3, 4), (2, 3, 4), (0, 3)])


def normalize_matrices():
    for shape, dim in [((2, 3), (0, 1)), ((2, 3, 4), (0, -1))]:
        for result in unary("functional", "normalize", [{"p": "nuc", "dim": dim}], [shape]):
            result.args["only_on"] = "cpu"
            yield result


def cases(*, include_mps=True):
    families = [activations, layers, dropouts, losses, embeddings, normalizations, attentions, attention_functions]
    for family in families + [transformers, convolutions, poolings, batch_norms, image_blocks]:
        yield from family()
    for dtype in (torch.float16, torch.bfloat16):
        for name, options, shape in [
            ("Linear", {"in_features": 17, "out_features": 5, "bias": True}, (3, 17)),
            ("ReLU", {}, (3, 17)),
            ("GELU", {"approximate": "none"}, (3, 17)),
            ("Softmax", {"dim": 1}, (3, 17)),
            ("LayerNorm", {"normalized_shape": [17]}, (3, 17)),
            ("Conv2d", {"in_channels": 2, "out_channels": 3, "kernel_size": [3, 3]}, (1, 2, 5, 7)),
        ]:
            # Use the native convolution in both runners, as in generate.py.
            # The oneDNN backward pass rounds after folding the patches. The
            # native one rounds each patch before folding (see ConvolutionMM2d).
            native = name == "Conv2d" and torch.__name__ == "torch"
            with torch.backends.mkldnn.flags(enabled=False) if native else contextlib.nullcontext():
                x = normal(*shape, dtype=dtype)
                result = case("module", name, options, {"input": x}, ["input"])
            result.args["only_on"] = "cpu"
            yield result
            if include_mps and torch.backends.mps.is_available():
                gpu = case("module", name, options, {"input": x.to("mps")}, ["input"])
                gpu.args["only_on"] = "mps"
                yield gpu
    yield from normalize_vectors()
    for mode, shape in [
        ("nearest", (2, 3, 7)), ("nearest-exact", (2, 3, 7, 5)),
        ("linear", (2, 3, 7)), ("bilinear", (2, 3, 7, 5)),
        ("bicubic", (2, 3, 7, 5)), ("trilinear", (1, 2, 4, 5, 6)),
        ("area", (1, 2, 4, 5, 6)), ("lanczos", (2, 3, 7, 5)),
    ]:
        tensors = {"input": normal(*shape, dtype=torch.float32)}
        options = {"mode": mode, "scale_factor": 1.6, "recompute_scale_factor": True}
        if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
            options["align_corners"] = True
        if mode == "lanczos":
            options["antialias"] = True
        else:
            layer = case("module", "Upsample", options, tensors, ["input"])
            if mode == "area":
                layer.args["only_on"] = "cpu"
            yield layer
        result = case("functional", "interpolate", options, tensors, ["input"])
        if mode in ("lanczos", "area"):
            # No MPS kernel for Lanczos or 3D adaptive pooling. test_interpolate checks its error.
            result.args["only_on"] = "cpu"
        yield result
    for name in ("UpsamplingNearest2d", "UpsamplingBilinear2d"):
        yield case("module", name, {"size": (3, 8)}, tensors, ["input"])
    yield from normalize_matrices()
