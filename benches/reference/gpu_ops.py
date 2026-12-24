# SPDX-License-Identifier: BSD-3-Clause
"""Operators on ``mps`` for the benchmarks of ``benches/gpu_ops.rs`` in torch2rust-gpu.

A call runs an operator some times and waits for the GPU.
"""

import torch
import torch.nn.functional as F
from harness import serve


def random(*sizes):
    return torch.rand(sizes, device="mps")


def repeat(count, prepare):
    def make():
        function = prepare()

        def call():
            for _ in range(count):
                function()
            torch.mps.synchronize()

        return call

    return make


def binary(size):
    def prepare():
        a, b = random(size), random(size)
        return lambda: torch.add(a, b)

    return prepare


def unary(function, *sizes):
    def prepare():
        x = random(*sizes)
        return lambda: function(x)

    return prepare


def cross_entropy():
    x, target = random(64, 10), (torch.arange(64) % 10).to("mps")
    return lambda: F.cross_entropy(x, target)


def sgd():
    weight, grad = random(784, 128), random(784, 128)
    return lambda: weight.add_(grad, alpha=-1e-9)


def from_cpu():
    x = torch.ones(1_000_000)
    return lambda: x.to("mps")


def chain():
    x, y = random(64, 128), random(64, 128)

    def call():
        z = x + y
        for _ in range(19):
            z = z + y

    return call


def expression():
    x, y = random(1_000_000), random(1_000_000)

    def call():
        z = x - y
        z = z * z
        z = z * 0.5
        return z + x

    return call


BENCHMARKS = {"wait": repeat(1, unary(torch.neg, 1))}
for size in [1, 1000, 100_000, 1_000_000, 10_000_000]:
    count = 4 if size > 1000 else 16
    BENCHMARKS[f"add_{size}_x{count}"] = repeat(count, binary(size))
MILLION = 1_000_000
serve(
    BENCHMARKS
    | {
        "relu_1000000_x4": repeat(4, unary(torch.relu, MILLION)),
        "gelu_1000000_x4": repeat(4, unary(F.gelu, MILLION)),
        "sum_1000000_x4": repeat(4, unary(torch.sum, MILLION)),
        "sum_rows_1000x1000_x4": repeat(4, unary(lambda x: x.sum(1), 1000, 1000)),
        "softmax_64x10_x16": repeat(16, unary(lambda x: x.softmax(1), 64, 10)),
        "softmax_1000x1000_x4": repeat(4, unary(lambda x: x.softmax(1), 1000, 1000)),
        "cross_entropy_64x10_x16": repeat(16, cross_entropy),
        "sgd_784x128_x16": repeat(16, sgd),
        "transposed_copy_1000x1000_x4": repeat(4, unary(lambda x: x.t().contiguous(), 1000, 1000)),
        "convert_1000000_x4": repeat(4, unary(lambda x: x.long(), MILLION)),
        "from_cpu_1000000": repeat(1, from_cpu),
        "to_cpu_1000000": repeat(1, unary(lambda x: x.cpu(), MILLION)),
        "chain_of_20": repeat(1, chain),
        "expression_1000000_x4": repeat(4, expression),
        "item": repeat(1, unary(lambda x: x.neg().item(), 1)),
    }
)
