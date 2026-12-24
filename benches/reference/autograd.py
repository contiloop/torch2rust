# SPDX-License-Identifier: BSD-3-Clause
"""Recording and computing gradients. ``crates/torch2rust-autograd/benches/autograd.rs`` has the same."""

import torch
from harness import serve
from torch.nn import functional as F

torch.manual_seed(0)
benchmarks = {}


def bench(name):
    def add(prepare):
        benchmarks[name] = prepare

    return add


for size in [1, 10_000]:

    @bench(f"mul_{size}")
    def mul(size=size):
        x, y = torch.rand(size), torch.rand(size)
        return lambda: x * y

    @bench(f"mul_recorded_{size}")
    def mul_recorded(size=size):
        x, y = torch.rand(size, requires_grad=True), torch.rand(size, requires_grad=True)
        return lambda: x * y

    @bench(f"mul_no_grad_{size}")
    def mul_no_grad(size=size):
        x, y = torch.rand(size, requires_grad=True), torch.rand(size, requires_grad=True)

        def call():
            with torch.no_grad():
                return x * y

        return call


@bench("backward_of_mul_1")
def backward_of_mul():
    x, y = torch.rand(1, requires_grad=True), torch.rand(1, requires_grad=True)

    def call():
        (x * y).backward()
        x.grad = y.grad = None

    return call


def chain(x, w, b):
    y = x
    for _ in range(25):
        y = ((y * w) + b).relu().sigmoid()
    return y


@bench("chain_of_100_forward")
def chain_forward():
    x, w, b = (torch.rand(10, requires_grad=True) for _ in range(3))
    return lambda: chain(x, w, b)


@bench("chain_of_100")
def chain_of_100():
    x, w, b = (torch.rand(10, requires_grad=True) for _ in range(3))
    ones = torch.ones(10)

    def call():
        chain(x, w, b).backward(ones)
        x.grad = w.grad = b.grad = None

    return call


def network():
    """The parameters of the MNIST example, a batch and its labels."""
    parameters = [(torch.rand(size) - 0.5) * 0.1 for size in [(128, 784), (128,), (10, 128), (10,)]]
    return [p.requires_grad_() for p in parameters], torch.rand(64, 784), torch.arange(64) % 10


def loss_of(parameters, x, labels):
    w1, b1, w2, b2 = parameters
    return F.cross_entropy(F.linear(F.linear(x, w1, b1).relu(), w2, b2), labels)


@bench("mnist_forward")
def mnist_forward():
    parameters, x, labels = network()
    return lambda: loss_of(parameters, x, labels)


@bench("mnist_forward_backward")
def mnist():
    parameters, x, labels = network()

    def call():
        loss_of(parameters, x, labels).backward()
        for p in parameters:
            p.grad = None

    return call


@bench("mnist_accumulating")
def mnist_accumulating():
    parameters, x, labels = network()
    return lambda: loss_of(parameters, x, labels).backward()


# With the update of plain gradient descent, this is a whole training step.
@bench("mnist_step")
def mnist_step():
    parameters, x, labels = network()

    def call():
        loss_of(parameters, x, labels).backward()
        with torch.no_grad():
            for p in parameters:
                p.add_(p.grad, alpha=-1e-3)
                p.grad = None

    return call


serve(benchmarks)
