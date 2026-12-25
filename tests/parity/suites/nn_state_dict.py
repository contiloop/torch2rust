# SPDX-License-Identifier: BSD-3-Clause
"""Nested models: the names of their members, their ``state_dict``, and what ``load_state_dict`` says.

``MODELS`` has the models, which ``crates/torch2rust-nn/tests/state_dict.rs`` defines as well. The case
``model`` has in ``args`` everything that names something, for several options, and the ``state_dict`` as its
outputs. A case ``load`` changes this ``state_dict`` as ``args["changes"]`` says and loads it into a model
from another seed. The outputs are the values afterwards, and ``args["message"]`` is the error, if any.
"""

import itertools
import warnings
from collections import OrderedDict

import torch
from parity import Case
from torch import nn


class Block(nn.Module):
    """Declares its members in another order than ``state_dict`` lists them."""

    def __init__(self, size, bias):
        super().__init__()
        self.linear = nn.Linear(size, size, bias=bias)
        self.register_buffer("mean", torch.arange(size) * 0.5)
        self.scale = nn.Parameter(torch.randn(size))
        self.register_buffer("cache", torch.zeros(3), persistent=False)
        self.register_parameter("shift", None)
        self.register_buffer("mask", None)
        self.act = nn.ReLU()
        self.count = nn.Buffer(torch.tensor(3))


class Versioned(nn.Module):
    _version = 2

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 1))


class Nested(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(5, 4))
        self.blocks = nn.ModuleList([Block(4, True), Block(4, False)])
        self.shared = nn.Linear(4, 4)
        self.again = self.shared
        self.tied = nn.Linear(4, 5, bias=False)
        self.tied.weight = self.embedding
        self.heads = nn.ModuleDict({"b": nn.Linear(4, 2), "a": nn.Sequential(nn.Dropout(0.1), nn.Linear(4, 3))})
        self.scales = nn.ParameterList([torch.ones(2), torch.zeros(1, 2)])
        self.versioned = Versioned()
        self.loss = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0]))


def network():
    return nn.Sequential(nn.Flatten(), nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 2))


def images():
    norm = nn.BatchNorm2d(2, affine=False)
    return nn.Sequential(nn.Conv2d(1, 2, 3), nn.BatchNorm2d(2), nn.Sequential(nn.MaxPool2d(2), norm), nn.BatchNorm1d(2, track_running_stats=False))


def named():
    layers = {"first": nn.Linear(2, 3), "act": nn.GELU(approximate="tanh"), "rest": nn.Sequential(nn.Linear(3, 1), nn.Tanh())}
    return nn.Sequential(OrderedDict(layers))


def language():
    options = {"dim_feedforward": 6, "dropout": 0.2, "batch_first": True}
    plain = nn.TransformerEncoderLayer(4, 2, **options)
    other = nn.TransformerEncoderLayer(4, 1, activation=nn.GELU(), norm_first=True, bias=False, **options)
    return nn.ModuleDict(
        {
            "tokens": nn.Embedding(7, 4, padding_idx=1, max_norm=2.0, norm_type=1.0, scale_grad_by_freq=True),
            "plain": nn.TransformerEncoder(plain, 2),
            "other": nn.TransformerEncoder(other, 1, norm=nn.LayerNorm(4), enable_nested_tensor=False),
            "norm": nn.GroupNorm(2, 4, eps=1e-12),
            "head": nn.Sequential(nn.LayerNorm([4], bias=False), nn.Linear(4, 7)),
        }
    )


def attentions():
    wide = {"kdim": 3, "vdim": 5, "add_bias_kv": True}
    return nn.ModuleList([nn.MultiheadAttention(4, 2), nn.MultiheadAttention(4, 2, bias=False, **wide)])


MODELS = {
    "Linear": lambda: nn.Linear(3, 2),
    "Block": lambda: Block(3, True),
    "Nested": Nested,
    "network": network,
    "images": images,
    "named": named,
    "empty": lambda: nn.Sequential(),
    "language": language,
    "attentions": attentions,
    "list": lambda: nn.ModuleList([nn.ReLU(), nn.ReLU(), nn.Linear(1, 1), nn.ReLU()]),
}


def make(name, seed):
    torch.manual_seed(seed)
    return MODELS[name]()


def names(model, **options):
    more = {k: v for k, v in options.items() if k != "recurse"}
    return {
        "options": options,
        "parameters": [name for name, _ in model.named_parameters(**options)],
        "buffers": [name for name, _ in model.named_buffers(**options)],
        "modules": None if "recurse" in options
        else [[name, type(module).__name__] for name, module in model.named_modules(**more)],
    }  # fmt: skip


def describe(name):
    model = make(name, 1)
    state = model.state_dict()
    applied = []
    model.apply(lambda module: applied.append(type(module).__name__))
    args = {
        "model": name,
        "repr": repr(model),
        "keys": list(state),
        "metadata": [[key, value] for key, value in state._metadata.items()],
        "prefixed": list(model.state_dict(prefix="model.")),
        "prefixed_metadata": list(model.state_dict(prefix="model.")._metadata),
        "children": [name for name, _ in model.named_children()],
        "applied": applied,
        "names": [
            names(model),
            names(model, prefix="x"),
            names(model, recurse=False),
            names(model, remove_duplicate=False),
        ],
    }
    return Case(f"model {name}", "model", lambda: list(state.values()), args=args)


def load(name, changes, strict=True):
    state = make(name, 1).state_dict()
    for change in changes:
        # What older files have: another version of a module, or no metadata at all.
        if "version" in change:
            state._metadata[change["module"]]["version"] = change["version"]
            continue
        if "metadata" in change:
            state = dict(state)
            continue
        key = change["key"]
        if "remove" in change:
            del state[key]
        elif "value" in change:
            state[key] = change["value"]
        else:
            state[key] = torch.full(change["size"], 7.0, dtype=getattr(torch, change.get("dtype", "float32")))
    model = make(name, 2)
    args = {"model": name, "changes": changes, "strict": strict, "message": None}
    try:
        result = model.load_state_dict(state, strict=strict)
        args["missing"], args["unexpected"] = result.missing_keys, result.unexpected_keys
    except RuntimeError as error:
        args["message"] = str(error)
    values = list(model.state_dict().values())
    label = f"load {name} {changes} strict={strict}"
    return Case(label, "load", lambda: values, args=args)


def cases():
    warnings.simplefilter("ignore")
    for name in MODELS:
        yield describe(name)
        yield load(name, [])
    remove = lambda key: {"key": key, "remove": True}
    add = lambda key, *size, **more: {"key": key, "size": size, **more}
    changes = [
        [remove("bias")],
        [add("extra", 2)],
        [add("extra.weight", 2)],
        [add("weight.x", 2)],
        [add("_extra_state", 1)],
        [add("weight", 3, 2)],
        [remove("bias"), add("b", 1), add("weight", 6)],
        [{"key": "weight", "value": 3}],
        [{"key": "weight", "value": "text"}, {"key": "bias", "value": [1.0]}],
        [add("weight", 2, 3, dtype="float64"), add("bias", 2, dtype="int64")],
        [add("bias", 2, dtype="float16")],
        [add("weight", 1, 3)],
    ]
    for change, strict in itertools.product(changes, [True, False]):
        yield load("Linear", change, strict)
    counts = [remove("1.num_batches_tracked"), remove("2.1.num_batches_tracked")]
    old = lambda module: {"module": module, "version": 1}
    changes = [
        counts,
        [*counts, old("1")],
        [*counts, old("1"), old("2.1")],
        [*counts, {"metadata": None}],
        [add("1.num_batches_tracked", dtype="int64"), old("1")],
        [add("3.num_batches_tracked", dtype="int64"), old("3")],
        [remove("1.running_mean"), counts[0], old("1")],
    ]
    for change, strict in itertools.product(changes, [True, False]):
        yield load("images", change, strict)
    changes = [
        [add("count", 1)],
        [add("cache", 3)],
        [add("shift", 3), add("mask", 3)],
        [remove("mean"), remove("scale"), remove("linear.weight"), add("act.x", 1), add("linear.x", 1), add("z", 1)],
    ]
    for change, strict in itertools.product(changes, [True, False]):
        yield load("Block", change, strict)
    changes = [
        [remove("embedding"), remove("blocks.1.scale"), remove("heads.a.1.bias"), remove("scales.0")],
        [add("blocks.2.scale", 4), add("heads.c.weight", 1), add("blocks.1.linear.bias", 4), add("blocks", 1)],
        [add("tied.weight", 5, 4)],
        [add("again.weight", 4, 4), add("loss.weight", 3), add("versioned.weight", 2)],
    ]
    for change, strict in itertools.product(changes, [True, False]):
        yield load("Nested", change, strict)
    # As from a model whose key and value have the width of the query, and the other way round.
    changes = [
        [remove("0.in_proj_weight"), add("0.q_proj_weight", 4, 4), add("0.bias_k", 1, 1, 4)],
        [remove("1.v_proj_weight"), add("1.in_proj_weight", 12, 4), add("1.out_proj.bias", 4)],
    ]
    for change, strict in itertools.product(changes, [True, False]):
        yield load("attentions", change, strict)
