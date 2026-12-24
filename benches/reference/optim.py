# SPDX-License-Identifier: BSD-3-Clause
"""Optimizers and whole training steps. ``crates/torch2rust-optim/benches/optim.rs`` has the same.

PyTorch has three implementations of each optimizer, and the fastest depends on the parameters. Every
benchmark tries them all first, takes the fastest, and names it on the standard error.
"""

import torch
from harness import fastest, serve
from torch import nn

# So small that a million steps change nothing that matters for the speed.
LR = 1e-9
OPTIMIZERS = {
    "sgd": (torch.optim.SGD, {}),
    "sgd_momentum": (torch.optim.SGD, {"momentum": 0.9}),
    "adam": (torch.optim.Adam, {}),
    "adamw": (torch.optim.AdamW, {}),
}
IMPLEMENTATIONS = {"the default": {}, "foreach": {"foreach": True}, "fused": {"fused": True}}
MNIST = [(128, 784), (128,), (10, 128), (10,)]
SMALL = [(64,)] * 100


def fastest_implementation(title, make):
    """The call that ``make`` returns for the options of the fastest implementation."""
    return fastest(title, {label: make(options) for label, options in IMPLEMENTATIONS.items()}, 20)


def benchmarks_on(device, repeats, wait):
    """``wait`` waits for the device after every ``repeats`` steps."""

    def repeated(function):
        def call():
            for _ in range(repeats):
                function()
            wait()

        return call

    def parameters(sizes):
        params = [nn.Parameter(torch.rand(size, device=device)) for size in sizes]
        for param in params:
            param.grad = torch.rand_like(param)
        return params

    def step(name, sizes, title):
        cls, options = OPTIMIZERS[name]

        def make(implementation):
            return repeated(cls(parameters(sizes), lr=LR, **options, **implementation).step)

        return lambda: fastest_implementation(title, make)

    def zero_grad(set_to_none):
        params = parameters(SMALL)
        grads = [param.grad for param in params]
        optimizer = torch.optim.SGD(params, lr=LR)

        def call():
            for param, grad in zip(params, grads):
                param.grad = grad
            optimizer.zero_grad(set_to_none)

        return repeated(call)

    def train(name, title):
        cls, options = OPTIMIZERS[name]
        x, labels = torch.rand(64, 784, device=device), (torch.arange(64) % 10).to(device)

        def make(implementation):
            model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
            optimizer = cls(model.parameters(), lr=LR, **options, **implementation)
            criterion = nn.CrossEntropyLoss()

            def call():
                optimizer.zero_grad()
                criterion(model(x), labels).backward()
                optimizer.step()

            return repeated(call)

        return lambda: fastest_implementation(title, make)

    benchmarks = {}
    for name in OPTIMIZERS:
        for sizes, label in [(MNIST, "mnist"), (SMALL, "100x64")]:
            title = f"step_{name}_{label}"
            benchmarks[title] = step(name, sizes, title)
    benchmarks["zero_grad_100x64"] = lambda: zero_grad(True)
    benchmarks["zero_grad_to_zeros_100x64"] = lambda: zero_grad(False)
    for name in ["sgd", "adam"]:
        title = f"train_{name}_mnist"
        benchmarks[title] = train(name, title)
    return benchmarks


if __name__ == "__main__":
    torch.manual_seed(0)
    serve(benchmarks_on("cpu", 1, lambda: None))
