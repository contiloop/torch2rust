# SPDX-License-Identifier: BSD-3-Clause
"""``torch.nn.Module`` as programs use it: they inherit from it, change it while it runs, look into it, copy it
and hang functions on it."""

import copy
import gc
import inspect
import io
import pickle
import sys
import weakref
from abc import ABC, abstractmethod
from collections import OrderedDict, namedtuple

import pytest
import torch
import torch2rust
from compare import MODULES, from_torch, same, to_torch


def names(m, net):
    """Everything that the lists of a module say."""
    return {
        "parameters": [(name, tuple(p.shape), type(p).__name__) for name, p in net.named_parameters()],
        "all": [name for name, _ in net.named_parameters(prefix="x", remove_duplicate=False)],
        "own": [name for name, _ in net.named_parameters(recurse=False)],
        "buffers": [name for name, _ in net.named_buffers()],
        "modules": [(name, type(module).__name__) for name, module in net.named_modules()],
        "every": [name for name, _ in net.named_modules(prefix="y", remove_duplicate=False)],
        "children": [name for name, _ in net.named_children()],
        "count": [len(list(f())) for f in (net.parameters, net.buffers, net.modules, net.children)],
        "state": list(net.state_dict()),
        "places": [list(getattr(net, place)) for place in ("_parameters", "_buffers", "_modules")],
        "repr": repr(net),
    }


# --- Attributes


def test_attributes():
    def run(m):
        net = m.nn.Module()
        net.weight = m.nn.Parameter(m.ones(2))
        net.register_buffer("mean", m.zeros(2))
        net.register_buffer("cache", m.zeros(1), persistent=False)
        net.register_buffer("nothing", None)
        net.register_parameter("bias", None)
        net.layer = m.nn.Linear(2, 2)
        net.plain = m.ones(3)
        net.number = 3
        log = [names(m, net)]
        # A value of another kind takes the name with it.
        net.mean = m.nn.Parameter(m.ones(1))
        net.layer = m.nn.ReLU()
        net.cache = m.ones(4)
        net.weight = None
        net.nothing = m.ones(1)
        net.bias = m.nn.Parameter(m.zeros(5))
        net.plain = m.nn.Linear(1, 1)
        log += [names(m, net), sorted(net._non_persistent_buffers_set), "plain" in net.__dict__]
        del net.bias, net.cache, net.plain, net.number
        log += [names(m, net), hasattr(net, "bias"), hasattr(net, "number"), sorted(net._non_persistent_buffers_set)]
        net.mean.data.fill_(2.0)
        net._parameters["late"] = m.nn.Parameter(m.ones(1))
        net._modules["last"] = m.nn.Tanh()
        assert net.late is net._parameters["late"] and net.last is net._modules["last"]
        return log, names(m, net), [name for name in dir(net) if name in ("late", "last", "mean", "training", "forward")]

    same(run, works=True)


WRONG = [
    lambda m, net: setattr(net, "weight", 3),
    lambda m, net: setattr(net, "weight", m.ones(2)),
    lambda m, net: setattr(net, "layer", 3),
    lambda m, net: setattr(net, "mean", 3),
    lambda m, net: net.foo,
    lambda m, net: delattr(net, "foo"),
    lambda m, net: net.register_buffer("layer", None),
    lambda m, net: net.register_buffer("a.b", None),
    lambda m, net: net.register_buffer("", None),
    lambda m, net: net.register_buffer(3, None),
    lambda m, net: net.register_buffer("x", 3),
    lambda m, net: net.register_parameter("mean", None),
    lambda m, net: net.register_parameter("a.b", None),
    lambda m, net: net.register_parameter("x", m.ones(2)),
    lambda m, net: net.register_parameter("x", m.nn.Parameter(m.ones(2)) * 2),
    lambda m, net: net.add_module("weight", None),
    lambda m, net: net.add_module("x.y", None),
    lambda m, net: net.add_module("", None),
    lambda m, net: net.add_module("x", 3),
    lambda m, net: net.add_module(3, None),
    lambda m, net: net.get_submodule("layer.foo"),
    lambda m, net: net.get_submodule("weight"),
    lambda m, net: net.get_parameter("mean"),
    lambda m, net: net.get_parameter("layer.foo"),
    lambda m, net: net.get_buffer("weight"),
    lambda m, net: net.set_submodule("", m.nn.ReLU()),
    lambda m, net: net.set_submodule("weight", m.nn.ReLU()),
    lambda m, net: net.set_submodule("layer", 3),
    lambda m, net: net.set_submodule("x", m.nn.ReLU(), strict=True),
    lambda m, net: net(m.ones(1)),
    lambda m, net: net.train(1),
    lambda m, net: net.to(m.int64),
    lambda m, net: net.to("nowhere"),
    lambda m, net: net.load_state_dict(3),
    lambda m, net: net.load_state_dict({}),
    lambda m, net: net.get_extra_state(),
    lambda m, net: m.nn.Module(3),
    lambda m, net: m.nn.Module(x=3),
    lambda m, net: net.named_parameters(prefx="x"),
    lambda m, net: m.nn.Linear(2),
    lambda m, net: m.nn.Linear(2, 3, bais=True),
    lambda m, net: m.nn.Linear("a", 3),
    lambda m, net: m.nn.Linear(2, 3)(3),
    lambda m, net: m.nn.Linear(2, 3)(),
    lambda m, net: m.nn.Linear(2, 3).forward(m.ones(1, 2), 3),
]


@pytest.mark.parametrize("wrong", WRONG)
def test_errors(wrong):
    def run(m):
        net = m.nn.Module()
        net.weight = m.nn.Parameter(m.ones(2))
        net.register_buffer("mean", m.zeros(2))
        net.layer = m.nn.Linear(2, 2)
        wrong(m, net)

    same(run)


def test_messages():
    """The words that people search for when something goes wrong."""

    def run(m):
        class Net(m.nn.Module):
            def __init__(self):
                self.layer = m.nn.Linear(2, 2)

        def text(call):
            with pytest.raises(Exception) as error:
                call()
            return str(error.value)

        class Empty(m.nn.Module):
            pass

        net, other = Empty(), m.nn.Sequential(m.nn.Linear(2, 3), m.nn.Linear(3, 1))
        net.weight = m.nn.Parameter(m.ones(1))
        state = {"0.weight": m.ones(3, 3), "0.bias": m.ones(3), "1.wait": m.ones(1), "x": m.ones(1)}
        return [
            text(Net),
            text(lambda: net.foo),
            text(lambda: net()),
            text(lambda: setattr(net, "weight", 3)),
            text(lambda: other.load_state_dict(state)),
            text(lambda: other.load_state_dict({"0.weight": 3}, strict=False)),
            text(lambda: m.nn.Module(x=1)),
            text(lambda: m.nn.Linear(2, 3).register_buffer("weight", None)),
        ]

    same(lambda m: [message.replace("torch2rust.", "torch.") for message in run(m)], works=True)


def test_before_init():
    for value in (lambda m: m.nn.Parameter(m.ones(1)), lambda m: m.nn.ReLU(), lambda m: 3):

        def run(m, value=value):
            class Net(m.nn.Module):
                def __init__(self):
                    self.x = value(m)
                    super().__init__()

            return Net().x

        same(run)

    def register(m):
        class Net(m.nn.Module):
            def __init__(self):
                self.register_buffer("x", m.ones(1))

        Net()

    same(register)


def test_own_attribute_methods():
    """Wrappers hand names on to the module inside, and some classes watch what is assigned."""

    def run(m):
        class Wrapper(m.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def __getattr__(self, name):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return getattr(self.module, name)

        class Watched(m.nn.Module):
            log = []

            def __setattr__(self, name, value):
                self.log.append(name)
                super().__setattr__(name, value)

            @property
            def broken(self):
                raise AttributeError("inside")

            @property
            def scale(self):
                return self.weight * 2

        wrapper = Wrapper(m.nn.Linear(3, 2))
        watched = Watched()
        watched.weight = m.nn.Parameter(m.ones(1))
        watched.x = 3
        return wrapper.in_features, tuple(wrapper.weight.shape), hasattr(wrapper, "foo"), watched.log, watched.scale, hasattr(watched, "broken")

    same(run, works=True)


# --- Classes


def test_several_bases():
    def run(m):
        class Named:
            def __init__(self, *args, name="nobody", **kwargs):
                super().__init__(*args, **kwargs)
                self.name = name

            def hello(self):
                return f"{self.name} has {sum(p.numel() for p in self.parameters())}"

        class Shape(ABC):
            @abstractmethod
            def area(self): ...

        class First(Named, m.nn.Linear):
            pass

        class Last(m.nn.Module, Named, Shape):
            def __init__(self):
                super().__init__()
                Named.__init__(self, name="last")
                self.layer = m.nn.Linear(2, 2)

            def area(self):
                return 4

        class Abstract(m.nn.Module, Shape):
            pass

        class Cooperative(m.nn.Module, Named):
            call_super_init = True

        class Table(m.nn.Module, dict):
            pass

        with pytest.raises(TypeError):
            Abstract()
        table = Table()
        table["a"] = 1
        table.layer = m.nn.Linear(1, 1)
        first = First(3, 2, name="first")
        return first.hello(), Last().hello(), Last().area(), Cooperative(name="me").name, dict(table), list(table._modules)

    same(run, works=True)


def test_forward_of_any_shape():
    def run(m):
        Pair = namedtuple("Pair", "left right")

        class Net(m.nn.Module):
            def forward(self, x, *more, scale=1, **options):
                return {"sum": x.sum() * scale, "more": [y.shape for y in more], "options": sorted(options), "pair": Pair(x, None)}

        net = Net()
        x = m.ones(2, 3)
        # A program can put another function there, for one object or for the class.
        results = [net(x), net(x, x, x, scale=2, a=1, b=2), net(x=x)]
        net.forward = lambda x: "patched"
        results.append(net(x))
        return results, inspect.signature(Net.forward).parameters.keys() >= {"scale"}

    same(run, works=True)


def test_layers_that_are_changed():
    """A layer computes with the attributes that it has now."""

    def run(m):
        m.manual_seed(0)
        x = m.randn(2, 4, 8, 8)
        conv = m.nn.Conv2d(4, 6, 3)
        results = [conv(x)]
        conv.stride, conv.padding = (2, 2), (1, 1)
        results.append(conv(x))
        conv.weight = m.nn.Parameter(conv.weight[:2].detach())
        conv.bias = None
        results += [conv(x), repr(conv)]
        dropout = m.nn.Dropout(0.5)
        dropout.p = 0.0
        results.append(dropout(x))
        norm = m.nn.BatchNorm2d(4)
        norm.momentum = 0.5
        norm.eval()
        norm.training = True
        norm(x)
        results += [norm.running_mean, norm.num_batches_tracked]
        linear = m.nn.Linear(8, 2)
        # What `weight_norm` and the like do: a tensor that is computed takes the place of the parameter.
        weight = linear.weight
        del linear._parameters["weight"]
        linear.weight_g = m.nn.Parameter(weight.detach().norm(dim=1, keepdim=True))
        linear.weight = weight.detach() / linear.weight_g
        linear(x).sum().backward()
        return results, linear.weight_g.grad, [name for name, _ in linear.named_parameters()]

    same(run, works=True)


def test_reset_parameters_of_a_subclass():
    """``__init__`` calls the method, so an override decides about the first weights and nothing is drawn."""

    def run(m):
        class Zeros(m.nn.Linear):
            def reset_parameters(self):
                m.nn.init.zeros_(self.weight)
                m.nn.init.normal_(self.bias)

        class Embedding(m.nn.Embedding):
            def reset_parameters(self):
                m.nn.init.uniform_(self.weight)
                self._fill_padding_idx_with_zero() if hasattr(self, "_fill_padding_idx_with_zero") else None

        m.manual_seed(3)
        net = [Zeros(3, 4), m.nn.Linear(2, 2)]
        net[1].reset_parameters()
        return [p.detach() for layer in net for p in layer.parameters()], type(net[0]).__mro__[1].__name__

    same(run, works=True)


def test_isinstance():
    def run(m):
        nn, modules = m.nn, m.nn.modules
        net = nn.Sequential(nn.Conv2d(1, 2, 3), nn.BatchNorm2d(2), nn.BatchNorm1d(2), nn.Dropout(), nn.CrossEntropyLoss(), nn.MultiheadAttention(4, 2))
        kinds = (modules.conv._ConvNd, modules.batchnorm._BatchNorm, modules.dropout._DropoutNd, modules.loss._WeightedLoss, nn.Module, nn.Linear)
        return [[isinstance(module, kind) for kind in kinds] for module in net.modules()], [type(module).__module__.partition(".")[2] for module in net.modules()]

    same(run, works=True)


def test_signatures():
    def run(m):
        result = {}
        for name in ("Linear", "Conv1d", "Conv2d", "LayerNorm", "GroupNorm", "BatchNorm2d", "Embedding", "Dropout", "GELU", "LeakyReLU", "MaxPool2d", "AvgPool2d", "MultiheadAttention", "TransformerEncoder", "CrossEntropyLoss", "BCEWithLogitsLoss", "Flatten"):
            parameters = inspect.signature(getattr(m.nn, name)).parameters.values()
            result[name] = [(p.name, str(p.kind), None if p.default is p.empty else p.default) for p in parameters]
        return result

    same(run, works=True)


# --- Finding and changing what is inside


def tied(m):
    """A language model whose last layer has the weights of the first."""

    class Tied(m.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = m.nn.Embedding(7, 4)
            self.blocks = m.nn.ModuleList([m.nn.Linear(4, 4) for _ in range(2)])
            self.head = m.nn.Linear(4, 7, bias=False)
            self.head.weight = self.tokens.weight
            self.blocks.append(self.blocks[0])
            self.register_buffer("mask", m.ones(2, 2).tril())

        def forward(self, x):
            x = self.tokens(x)
            for block in self.blocks:
                x = block(x).tanh() + x
            return self.head(x)

    return Tied()


def test_lists():
    same(lambda m: names(m, tied(m)), works=True)


def test_submodules():
    def run(m):
        net = tied(m)
        net.set_submodule("blocks.1", m.nn.Tanh())
        net.set_submodule("extra", m.nn.ReLU())
        assert net.get_submodule("") is net and net.get_submodule("blocks.0") is net.blocks[0]
        assert net.get_parameter("blocks.0.weight") is net.blocks[0].weight and net.get_buffer("mask") is net.mask
        assert net.apply(lambda module: None) is net
        return names(m, net)

    same(run, works=True)


def test_training_and_freezing():
    def run(m):
        net = m.nn.Sequential(m.nn.Linear(2, 2), m.nn.Sequential(m.nn.Dropout(), m.nn.BatchNorm1d(2)))
        modes = [[module.training for module in net.modules()]]
        assert net.eval() is net and net[1].train() is net[1]
        modes.append([module.training for module in net.modules()])
        assert net[0].requires_grad_(False) is net[0]
        net(m.ones(3, 2)).sum().backward()
        grads = [p.grad is None for p in net.parameters()]
        net.zero_grad(set_to_none=False)
        kept = [p.grad is None for p in net.parameters()]
        net.zero_grad()
        return modes, [p.requires_grad for p in net.parameters()], grads, kept, [p.grad is None for p in net.parameters()]

    same(run, works=True)


@pytest.mark.parametrize("device", ["cpu", "mps"] + ["cuda"] * torch2rust.cuda.is_available())
def test_to(device):
    if device == "mps" and not (torch.backends.mps.is_available() and torch2rust.backends.mps.is_available()):
        pytest.skip("this machine has no GPU of Apple")

    def run(m):
        net = tied(m)
        net.register_buffer("count", m.tensor(3))
        net(m.tensor([1, 2])).sum().backward()
        parameters, grads, mask = list(net.parameters()), [p.grad for p in net.parameters()], net.mask
        log = []

        def note():
            kept = all(a is b for a, b in zip(parameters, net.parameters())), all(p.grad is g for p, g in zip(net.parameters(), grads))
            log.append((kept, [(str(t.dtype), t.device.type) for t in [*net.state_dict().values(), net.tokens.weight.grad]]))

        assert net.to(device) is net
        note()
        for change in (lambda: net.half(), lambda: net.float(), lambda: net.to(m.bfloat16), lambda: net.to(m.ones(1))):
            assert change() is net
            note()
        # With `mps`, PyTorch 2.12.1 frees the memory of a gradient before the GPU has read it, and the numbers are
        # wrong in 20 of 20 runs.
        net.to(device=device, dtype=m.float32, non_blocking=device == "cpu")
        note()
        net.cpu().double()
        note()
        assert net.head.weight is net.tokens.weight
        return log, mask is net.mask, net.tokens.weight.grad

    same(run, works=True)


def test_own_apply():
    """A module can move what it keeps outside of its dictionaries."""

    def run(m):
        class Net(m.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = m.nn.Linear(1, 1)
                self.table = [m.ones(2), m.ones(1, dtype=m.int64)]

            def _apply(self, fn, recurse=True):
                super()._apply(fn, recurse)
                self.table = [fn(t) for t in self.table]
                return self

        net = Net().to(m.float64)
        return [str(t.dtype) for t in net.table], str(net.layer.weight.dtype)

    same(run, works=True)


# --- Saving


def test_own_state():
    def run(m):
        class Versioned(m.nn.Module):
            _version = 2

            def __init__(self):
                super().__init__()
                self.weight = m.nn.Parameter(m.ones(2))
                self.steps = 5

            def _save_to_state_dict(self, destination, prefix, keep_vars):
                super()._save_to_state_dict(destination, prefix, keep_vars)
                destination[prefix + "more"] = m.ones(1)

            def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
                if local_metadata.get("version", 1) < 2:
                    state_dict[prefix + "weight"] = state_dict.pop(prefix + "old")
                state_dict.pop(prefix + "more", None)
                super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

            def get_extra_state(self):
                return {"steps": self.steps}

            def set_extra_state(self, state):
                self.steps = state["steps"]

        net = m.nn.Sequential(Versioned(), m.nn.Linear(1, 1))
        state = net.state_dict()
        state["0._extra_state"]["steps"] = 9
        results = [state, dict(state._metadata), repr(net.load_state_dict(state)), net[0].steps]
        old = OrderedDict((key.replace("0.weight", "0.old"), value * 3 if key == "0.weight" else value) for key, value in state.items())
        results += [repr(net.load_state_dict(old)), net[0].weight.detach()]
        del state["0._extra_state"]
        return results, net.load_state_dict(state, strict=False)._asdict()

    same(run, works=True)


def test_state_dict_options():
    def run(m):
        net = m.nn.Sequential(m.nn.Linear(1, 2), m.nn.BatchNorm1d(2))
        assert net.state_dict(keep_vars=True)["0.weight"] is net[0].weight
        state = net.state_dict()
        # The tensors share their memory with the module.
        net[0].weight.data.fill_(7.0)
        given = OrderedDict()
        assert net.state_dict(destination=given, prefix="a.") is given
        with pytest.warns(FutureWarning):
            old = net.state_dict(OrderedDict(), "b.", False)
        return state["0.weight"], state["0.weight"].requires_grad, list(given), list(old), type(state).__name__

    same(run, works=True)


def test_assign():
    def run(m):
        net = m.nn.Linear(2, 2).double()
        weight = net.weight
        state = {"weight": m.ones(2, 2), "bias": m.nn.Parameter(m.zeros(2), requires_grad=False)}
        net.load_state_dict(state, assign=True)
        kept = weight is net.weight, net.bias is state["bias"], type(net.weight).__name__, net.bias.requires_grad
        net.load_state_dict({"weight": m.zeros(2, 2, dtype=m.float64), "bias": m.zeros(2)})
        return kept, net.weight.detach(), sorted(name for name, _ in net.named_parameters())

    same(run, works=True)


def test_state_dict_hooks():
    def run(m):
        net, log = m.nn.Sequential(m.nn.Linear(1, 1)), []
        net[0].register_state_dict_pre_hook(lambda module, prefix, keep: log.append(("pre", prefix, keep)))
        net[0].register_state_dict_post_hook(lambda module, state, prefix, metadata: log.append((list(state), prefix, dict(metadata))))
        net._register_state_dict_hook(lambda module, state, prefix, metadata: {k.upper(): v for k, v in state.items()})
        state = net.state_dict()

        def rename(module, state, prefix, *others):
            log.append((type(module).__name__, prefix, len(others)))
            for key in list(state):
                state[key.lower()] = state.pop(key)

        handle = net.register_load_state_dict_pre_hook(rename)
        net._register_load_state_dict_pre_hook(lambda state, prefix, *others: log.append((prefix, len(others))))
        net[0].register_load_state_dict_post_hook(lambda module, keys: log.append(repr(keys)))
        net.register_load_state_dict_post_hook(lambda module, keys: keys.missing_keys.clear())
        net.load_state_dict(state)
        handle.remove()
        state = {"0.weight": m.ones(1, 1)}
        return log, repr(net.load_state_dict(state))

    same(run, works=True)


def build(m):
    m.manual_seed(5)
    return m.nn.Sequential(m.nn.Conv2d(1, 2, 3), m.nn.BatchNorm2d(2), m.nn.ReLU(), m.nn.Flatten(), m.nn.Linear(8, 3))


def test_checkpoints_of_the_other():
    """A file with a ``state_dict`` goes in both directions."""
    x = torch.randn(3, 1, 4, 4)
    for source, target in (MODULES, MODULES[::-1]):
        net = build(source)
        with source.no_grad():
            for p in net.parameters():
                p.mul_(2)
        net(from_torch(x) if source is torch2rust else x)
        file = io.BytesIO()
        source.save(net.state_dict(), file)
        file.seek(0)
        state = target.load(file, weights_only=True)
        twin = build(target)
        assert repr(twin.load_state_dict(state)) == "<All keys matched successfully>"
        outputs = [n.eval()(from_torch(x) if m is torch2rust else x) for m, n in ((source, net), (target, twin))]
        torch.testing.assert_close(to_torch(outputs[0]), to_torch(outputs[1]))


# Classes that ``pickle`` finds by their names.
for _module in MODULES:

    class _Net(_module.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = sys.modules[type(self).__bases__[0].__module__.partition(".")[0]].nn.Linear(2, 2)
            self.second = self.first
            self.names = ["a"]

        def forward(self, x):
            return self.second(self.first(x))

    _Net.__name__, _Net.__qualname__ = "Net", f"Net_{_module.__name__}"
    globals()[_Net.__qualname__] = _Net


@pytest.mark.parametrize("copied", [copy.deepcopy, copy.copy, lambda net: pickle.loads(pickle.dumps(net))])
def test_copies(copied):
    def run(m):
        net = globals()[f"Net_{m.__name__}"]()
        net.first.weight.grad = m.ones(2, 2)
        net.eval()
        twin = copied(net)
        assert twin.first is twin.second and type(twin) is type(net)
        with m.no_grad():
            net.first.weight.zero_()
        net.names.append("b")
        net.third = m.nn.ReLU()
        x = m.ones(1, 2)
        return twin.first.weight is net.first.weight, twin.first.weight.grad, twin.names, names(m, twin), twin.training, (twin(x) == net(x)).all().item()

    same(run, works=True)


def test_circles_are_collected():
    """A module that a hook or an attribute refers to goes when nothing else does."""
    for m in MODULES:

        class Node(m.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = m.nn.Parameter(m.ones(1))
                self.children_of = [self]
                self.register_forward_hook(self.hook)

            def hook(self, *args):
                return None

        node = Node()
        weak = weakref.ref(node)
        del node
        gc.collect()
        assert weak() is None


# --- Hooks


def test_forward_hooks():
    def run(m):
        net, log = m.nn.Sequential(m.nn.Linear(2, 2), m.nn.ReLU()), []
        with m.no_grad():
            net[0].weight.fill_(1.0), net[0].bias.fill_(0.0)
        net[0].register_forward_pre_hook(lambda module, args: log.append(len(args)))
        double = net[0].register_forward_pre_hook(lambda module, args: args[0] * 2)
        net[0].register_forward_pre_hook(lambda module, args: log.append(args[0].sum().item()))
        net[0].register_forward_pre_hook(lambda module, args: log.append("first"), prepend=True)
        net[1].register_forward_hook(lambda module, args, output: log.append((len(args), output.sum().item())))
        net[1].register_forward_hook(lambda module, args, output: output + 1)
        x = m.ones(1, 2)
        results = [net(x)]
        double.remove()
        with net[1].register_forward_hook(lambda module, args, output: log.append("last")):
            results.append(net(x))
        results.append(net(x))
        return results, log

    same(run, works=True)


def test_hooks_with_kwargs():
    def run(m):
        class Net(m.nn.Module):
            def forward(self, x, scale=1):
                return x * scale

        net, log = Net(), []
        net.register_forward_pre_hook(lambda module, args, kwargs: (args, {**kwargs, "scale": 5}), with_kwargs=True)
        net.register_forward_hook(lambda module, args, kwargs, output: log.append((len(args), kwargs)), with_kwargs=True)
        results = [net(m.ones(1), scale=2), net(x=m.ones(1))]
        net.register_forward_pre_hook(lambda module, args, kwargs: 3, with_kwargs=True)
        with pytest.raises(RuntimeError):
            net(m.ones(1))
        return results, log

    same(run, works=True)


def test_hooks_that_always_run():
    def run(m):
        class Net(m.nn.Module):
            def forward(self, x):
                raise ValueError("inside")

        net, log = Net(), []
        net.register_forward_hook(lambda module, args, output: log.append("never"))
        net.register_forward_hook(lambda module, args, output: log.append(output), always_call=True)
        with pytest.raises(ValueError, match="inside"):
            net(m.ones(1))
        return log

    same(run, works=True)


@pytest.mark.parametrize("with_input_grad", [True, False])
def test_backward_hooks(with_input_grad):
    def run(m):
        m.manual_seed(0)

        class Net(m.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = m.nn.Linear(2, 2)

            def forward(self, x, number, y):
                return self.layer(x) * number, x + y, "text"

        net, log = Net(), []
        shapes = lambda grads: [None if g is None else g.detach().clone() for g in grads]
        net.register_full_backward_pre_hook(lambda module, grads: log.append(("pre", shapes(grads))))
        net.register_full_backward_hook(lambda module, inputs, outputs: log.append((shapes(inputs), shapes(outputs))))
        if with_input_grad:
            net.register_full_backward_hook(lambda module, inputs, outputs: tuple(None if g is None else g * 2 for g in inputs))
        x, y = m.ones(1, 2, requires_grad=with_input_grad), m.ones(1, 2)
        a, b, text = net(x, 3, y)
        (a.sum() + b.square().sum()).backward()
        return log, x.grad, [p.grad for p in net.parameters()], text

    same(run, works=True)


def test_backward_hooks_on_layers():
    def run(m):
        m.manual_seed(0)
        net, log = m.nn.Sequential(m.nn.Linear(3, 4), m.nn.ReLU(), m.nn.Linear(4, 1)), []
        for layer in net:
            layer.register_full_backward_hook(lambda module, inputs, outputs: log.append((type(module).__name__, [g if g is None else g.clone() for g in inputs], [g.clone() for g in outputs])))
        net(m.ones(2, 3)).sum().backward()
        wrong = net[1].register_full_backward_hook(lambda module, inputs, outputs: (inputs[0], inputs[0]))
        with pytest.raises(RuntimeError):
            net(m.ones(2, 3)).sum().backward()
        wrong.remove()
        with m.no_grad():
            net(m.ones(2, 3))
        return log, [p.grad for p in net.parameters()]

    same(run, works=True)


def test_names_of_later_stages():
    net = torch2rust.nn.Linear(1, 1)
    assert callable(net.register_backward_hook)
    for name in ("compile", "share_memory", "to_empty"):
        with pytest.raises(NotImplementedError, match=name):
            getattr(net, name)
        assert not hasattr(net, name)
    for name in ("LSTM", "ConvTranspose2d"):
        assert callable(getattr(torch2rust.nn, name))
    for name in ("EmbeddingBag", "SyncBatchNorm"):
        with pytest.raises(NotImplementedError, match=name):
            getattr(torch2rust.nn, name)
    with pytest.raises(NotImplementedError, match="compile"):
        torch2rust.compile(net)


# --- Containers


def test_containers():
    def run(m):
        nn = m.nn
        net = nn.Sequential(OrderedDict(first=nn.Linear(2, 2), act=nn.ReLU(), last=nn.Linear(2, 1)))
        log = [names(m, net), len(net), type(net[-1]).__name__, names(m, net[1:]), net.first is net[0]]
        net[1] = nn.Tanh()
        net.append(nn.Sigmoid())
        log.append(names(m, net))
        net = nn.Sequential(*net).insert(0, nn.Identity())
        del net[1]
        log += [names(m, net), type(net.pop(-1)).__name__, repr(net + nn.Sequential(nn.ReLU())), repr(nn.Sequential(nn.ReLU()) * 3)]
        net += nn.Sequential(nn.ReLU(), nn.Tanh())
        net.extend([nn.GELU()])
        del net[1:3]
        log.append(names(m, net))

        layers = nn.ModuleList([nn.Linear(1, 1) for _ in range(3)])
        layers += [nn.ReLU()]
        layers.append(nn.ReLU()).extend(nn.Sequential(nn.Tanh()))
        layers.insert(1, nn.Identity())
        layers[0] = nn.Linear(2, 2)
        log += [names(m, layers), repr(layers), repr(layers[1:3]), [type(layer).__name__ for layer in layers]]
        layers.pop(0)
        log += [repr(layers + [nn.GELU()]), repr(nn.ModuleList()), layers[2] in layers]

        parts = nn.ModuleDict({"b": nn.Linear(1, 1), "a": nn.ReLU()})
        parts.update([("c", nn.Tanh())])
        parts["d"] = nn.Identity()
        parts.update(nn.ModuleDict({"a": nn.GELU()}))
        log += [names(m, parts), list(parts), list(parts.keys()), "a" in parts, len(parts), [k for k, _ in parts.items()]]
        del parts["b"]
        log += [type(parts.pop("c")).__name__, [type(v).__name__ for v in parts.values()]]
        parts.clear()
        log += [repr(parts), bool(parts)]

        values = nn.ParameterList([m.ones(2), nn.Parameter(m.zeros(1, 2))])
        values.append(m.ones(3))
        values += [m.zeros(1)]
        values[0] = m.ones(5)
        log += [names(m, values), len(values), [tuple(v.shape) for v in values[1:]], tuple(values[-1].shape)]
        return log

    same(run, works=True)


@pytest.mark.parametrize(
    "wrong",
    [
        lambda nn: nn.Sequential(3),
        lambda nn: nn.Sequential(nn.ReLU())[1],
        lambda nn: nn.Sequential(nn.ReLU())["a"],
        lambda nn: nn.Sequential() + nn.ModuleList(),
        lambda nn: nn.Sequential() * 0,
        lambda nn: nn.Sequential() * 1.5,
        lambda nn: nn.Sequential().insert(1, nn.ReLU()),
        lambda nn: nn.Sequential().insert(0, 3),
        lambda nn: nn.ModuleList(3),
        lambda nn: nn.ModuleList([3]),
        lambda nn: nn.ModuleList()[0],
        lambda nn: nn.ModuleList()(1),
        lambda nn: nn.ModuleDict({"a": 3}),
        lambda nn: nn.ModuleDict({"a.b": nn.ReLU()}),
        lambda nn: nn.ModuleDict({"a": nn.ReLU()})["b"],
        lambda nn: nn.ModuleDict([("a",)]),
        lambda nn: nn.ModuleDict(3),
        lambda nn: nn.ModuleDict({"keys": nn.ReLU()}),
        lambda nn: nn.ParameterList(3),
        lambda nn: nn.ParameterList()[0],
        lambda nn: nn.ParameterList()(1),
    ],
)
def test_errors_of_containers(wrong):
    same(lambda m: repr(wrong(m.nn)))


# --- Programs


def test_residual_network():
    def run(m):
        class Block(m.nn.Module):
            def __init__(self, inputs, outputs, stride=1):
                super().__init__()
                self.conv1 = m.nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
                self.bn1 = m.nn.BatchNorm2d(outputs)
                self.conv2 = m.nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
                self.bn2 = m.nn.BatchNorm2d(outputs)
                self.relu = m.nn.ReLU(inplace=True)
                self.shortcut = m.nn.Sequential()
                if stride != 1 or inputs != outputs:
                    self.shortcut = m.nn.Sequential(m.nn.Conv2d(inputs, outputs, 1, stride, bias=False), m.nn.BatchNorm2d(outputs))

            def forward(self, x):
                out = self.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                out += self.shortcut(x)
                return self.relu(out)

        class Net(m.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = m.nn.Sequential(Block(3, 4), Block(4, 8, 2), Block(8, 8))
                self.pool = m.nn.AdaptiveAvgPool2d((1, 1))
                self.fc = m.nn.Linear(8, 5)
                for module in self.modules():
                    if isinstance(module, m.nn.Conv2d):
                        m.nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                    elif isinstance(module, (m.nn.BatchNorm2d, m.nn.GroupNorm)):
                        m.nn.init.constant_(module.weight, 1)
                        m.nn.init.constant_(module.bias, 0)

            def forward(self, x):
                return self.fc(self.pool(self.blocks(x)).flatten(1))

        m.manual_seed(0)
        net = Net()
        optimizer = m.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)
        criterion = m.nn.CrossEntropyLoss(label_smoothing=0.1)
        x, y = m.randn(8, 3, 12, 12), m.randint(0, 5, (8,))
        losses = []
        for _ in range(6):
            loss = criterion(net(x), y)
            optimizer.zero_grad()
            loss.backward()
            m.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        net.eval()
        return losses, net(x).detach(), list(net.state_dict())

    same(run, works=True, tolerance=(1e-3, 1e-3))


def test_transformer():
    def run(m):
        class Attention(m.nn.Module):
            def __init__(self, width, heads, dropout):
                super().__init__()
                self.heads = heads
                self.qkv = m.nn.Linear(width, 3 * width, bias=False)
                self.proj = m.nn.Linear(width, width)
                self.drop = m.nn.Dropout(dropout)
                self.register_buffer("mask", m.tril(m.ones(16, 16)).view(1, 1, 16, 16), persistent=False)

            def forward(self, x):
                batch, length, width = x.shape
                q, k, v = self.qkv(x).chunk(3, dim=-1)
                q, k, v = (t.view(batch, length, self.heads, -1).transpose(1, 2) for t in (q, k, v))
                scores = (q @ k.transpose(-2, -1)) / k.size(-1) ** 0.5
                scores = scores.masked_fill(self.mask[:, :, :length, :length] == 0, float("-inf"))
                x = self.drop(m.nn.functional.softmax(scores, dim=-1)) @ v
                return self.proj(x.transpose(1, 2).contiguous().view(batch, length, width))

        class Block(m.nn.Module):
            def __init__(self, width, heads):
                super().__init__()
                self.norm1, self.norm2 = m.nn.LayerNorm(width), m.nn.LayerNorm(width)
                self.attention = Attention(width, heads, 0.1)
                self.mlp = m.nn.Sequential(m.nn.Linear(width, 4 * width), m.nn.GELU(), m.nn.Linear(4 * width, width), m.nn.Dropout(0.1))

            def forward(self, x):
                x = x + self.attention(self.norm1(x))
                return x + self.mlp(self.norm2(x))

        class Model(m.nn.Module):
            def __init__(self):
                super().__init__()
                self.tokens, self.places = m.nn.Embedding(11, 16), m.nn.Embedding(16, 16)
                self.blocks = m.nn.ModuleList(Block(16, 4) for _ in range(2))
                self.norm, self.head = m.nn.LayerNorm(16), m.nn.Linear(16, 11, bias=False)
                self.apply(self._init_weights)
                self.tokens.weight = self.head.weight

            def _init_weights(self, module):
                if isinstance(module, (m.nn.Linear, m.nn.Embedding)):
                    m.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, m.nn.Linear) and module.bias is not None:
                    m.nn.init.zeros_(module.bias)

            def forward(self, idx, targets=None):
                x = self.tokens(idx) + self.places(m.arange(idx.size(1), device=idx.device))
                for block in self.blocks:
                    x = block(x)
                logits = self.head(self.norm(x))
                loss = None
                if targets is not None:
                    loss = m.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
                return logits, loss

        m.manual_seed(0)
        model = Model()
        decay = [p for p in model.parameters() if p.dim() >= 2]
        others = [p for p in model.parameters() if p.dim() < 2]
        optimizer = m.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": others, "weight_decay": 0.0}], lr=1e-2, betas=(0.9, 0.95))
        data = m.randint(0, 11, (4, 13))
        losses, norms = [], []
        for step in range(8):
            for group in optimizer.param_groups:
                group["lr"] = 1e-2 * (step + 1) / 8
            _, loss = model(data[:, :-1], data[:, 1:])
            loss.backward()
            norms.append(m.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
        assert losses[-1] < losses[0]
        return losses, norms, sum(p.numel() for p in model.parameters()), list(model.state_dict())

    same(run, works=True, tolerance=(1e-3, 1e-3))


def test_tied_weights_train():
    def run(m):
        m.manual_seed(2)
        net = tied(m)
        optimizer = m.optim.SGD(net.parameters(), lr=0.1)
        x = m.tensor([1, 2, 3, 4])
        losses = []
        for _ in range(5):
            optimizer.zero_grad()
            loss = m.nn.functional.cross_entropy(net(x), x.roll(1))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert net.head.weight is net.tokens.weight
        twin = tied(m)
        twin.load_state_dict(net.state_dict())
        assert twin.head.weight is twin.tokens.weight
        return losses, twin(x).detach()

    same(run, works=True)


def test_functions_of_subclasses():
    """A subclass of ``Tensor`` goes through a layer as itself."""

    def run(m):
        class Image(m.Tensor):
            pass

        x = m.ones(1, 1, 4, 4).as_subclass(Image)
        layer = m.nn.Conv2d(1, 1, 3)
        return type(layer(x)).__name__, type(m.nn.functional.relu(x)).__name__, type(m.nn.ReLU()(x)).__name__

    same(run, works=True)


def test_help():
    for m in MODULES:
        assert "in_features" in inspect.getdoc(m.nn.Linear)
    for name in ("Module", "Sequential", "Conv2d", "CrossEntropyLoss", "MultiheadAttention"):
        assert len(inspect.getdoc(getattr(torch2rust.nn, name))) > 40
    assert "optimizer" in inspect.getdoc(torch2rust.nn.Module.to)


def test_copies_with_a_handle():
    """A module that keeps the handle of a hook can be copied, and the copy removes the hook of its own."""

    def run(m):
        class Net(m.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = m.nn.Linear(2, 2)
                self.handle = self.layer.register_forward_hook(double)

            def forward(self, x):
                return self.layer(x)

        net = Net()
        x = m.ones(1, 2)
        copied = copy.deepcopy(net)
        assert copied.handle.id == net.handle.id
        before = copied(x)
        copied.handle.remove()
        handle = pickle.loads(pickle.dumps(net.handle))
        handle.remove()
        return before, copied(x), net(x), len(net.layer._forward_hooks), len(copied.layer._forward_hooks)

    same(run, works=True)


def double(module, args, result):
    return result * 2


def test_max_pool_with_the_places():
    def run(m):
        pool = m.nn.MaxPool2d((2, 3), stride=2, padding=1, return_indices=True)
        x = m.arange(48.0).reshape(1, 2, 4, 6).requires_grad_()
        values, places = pool(x)
        values.sum().backward()
        pool.return_indices = False
        return values, places, x.grad, pool(x), repr(pool)

    same(run, works=True)
