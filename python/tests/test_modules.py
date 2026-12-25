# SPDX-License-Identifier: BSD-3-Clause
"""A small ``Module`` and an optimizer in Python, with what the package has to offer them: parameters that
stay the same objects wherever they go, and operators that change them."""

import copy
import gc
import math

from compare import same


def classes(m):
    class Module:
        def __init__(self):
            object.__setattr__(self, "_parameters", {})
            object.__setattr__(self, "_modules", {})

        def __setattr__(self, name, value):
            place = "_parameters" if isinstance(value, m.nn.Parameter) else "_modules"
            if isinstance(value, (m.nn.Parameter, Module)):
                getattr(self, place)[name] = value
            else:
                object.__setattr__(self, name, value)

        def __getattr__(self, name):
            for place in ("_parameters", "_modules"):
                if name in self.__dict__.get(place, {}):
                    return self.__dict__[place][name]
            raise AttributeError(name)

        def __call__(self, *args):
            return self.forward(*args)

        def named_parameters(self, prefix="", seen=None):
            seen = set() if seen is None else seen
            for name, value in self._parameters.items():
                if value not in seen:
                    seen.add(value)
                    yield prefix + name, value
            for name, value in self._modules.items():
                yield from value.named_parameters(f"{prefix}{name}.", seen)

    class Linear(Module):
        def __init__(self, inputs, outputs):
            super().__init__()
            self.weight = m.nn.Parameter(m.empty(outputs, inputs).uniform_(-1 / math.sqrt(inputs), 1 / math.sqrt(inputs)))
            self.bias = m.nn.Parameter(m.zeros(outputs))

        def forward(self, x):
            return m._C._nn.linear(x, self.weight, self.bias)

    class Net(Module):
        def __init__(self):
            super().__init__()
            self.first = Linear(8, 16)
            self.second = Linear(16, 16)
            self.third = Linear(16, 4)
            self.second.bias = self.first.bias

        def forward(self, x):
            return self.third(self.second(self.first(x).relu()).relu())

    class SGD:
        """With momentum, whose state has the parameters as keys."""

        def __init__(self, parameters, lr):
            self.param_groups = [{"params": list(parameters), "lr": lr}]
            self.state = {}

        def zero_grad(self):
            for group in self.param_groups:
                for p in group["params"]:
                    p.grad = None

        @m.no_grad()
        def step(self):
            for group in self.param_groups:
                is_first = not self.state
                for p in group["params"]:
                    self.state.setdefault(p, m.zeros_like(p))
                m._fused_sgd_(
                    group["params"], [p.grad for p in group["params"]], [self.state[p] for p in group["params"]],
                    weight_decay=0.01, momentum=0.9, lr=group["lr"], dampening=0.0, nesterov=False, maximize=False,
                    is_first_step=is_first,
                )  # fmt: skip

    return Net, SGD


def test_training():
    def train(m):
        Net, SGD = classes(m)
        m.manual_seed(0)
        net = Net()
        names, parameters = zip(*net.named_parameters())
        optimizer = SGD(parameters, lr=0.05)
        x, y = m.randn(32, 8), m.randint(0, 4, (32,))
        losses = []
        for step in range(20):
            optimizer.zero_grad()
            loss = m._C._nn.cross_entropy_loss(net(x), y, reduction=1)
            loss.backward()
            optimizer.step()
            optimizer.param_groups[0]["lr"] *= 0.95
            losses.append(loss.item())
            gc.collect()
        assert losses[-1] < losses[0]
        assert net.first.weight is parameters[0] and all(isinstance(p, m.nn.Parameter) for p in optimizer.state)
        assert net.second.bias is net.first.bias
        return names, losses, list(parameters), list(optimizer.state.values())

    same(train, works=True)


def test_copies_of_a_module_share_what_they_shared(m):
    Net, _ = classes(m)
    net = Net()
    twin = copy.deepcopy(net)
    assert twin.second.bias is twin.first.bias and twin.first.bias is not net.first.bias
    assert isinstance(twin.first.weight, m.nn.Parameter) and twin.first.weight.requires_grad
    assert twin.first.weight.tolist() == net.first.weight.tolist()


def test_a_parameter_that_only_rust_has(m):
    """The graph keeps the tensor of a parameter whose object is gone, and gives a ``Parameter`` back."""
    p = m.nn.Parameter(m.ones(2))
    p.mark = "mine"
    y = p * 2
    del p
    gc.collect()
    leaf = y.grad_fn.next_functions[0][0].variable
    assert isinstance(leaf, m.nn.Parameter) and leaf.mark == "mine"
    y.sum().backward()
    assert leaf.grad.tolist() == [2.0, 2.0]
