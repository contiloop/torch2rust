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


def layer_norm(*shape):
    def prepare():
        x, weight, bias = random(*shape), random(shape[-1]), random(shape[-1])
        return lambda: F.layer_norm(x, shape[-1:], weight, bias)

    return prepare


def group_norm():
    x, weight, bias = random(32, 64, 32, 32), random(64), random(64)
    return lambda: F.group_norm(x, 8, weight, bias)


def embedding():
    weight, index = random(65, 128), (torch.arange(32 * 64) * 7 % 65).view(32, 64).to("mps")
    return lambda: F.embedding(index, weight)


def attention(*shape, **options):
    def prepare():
        q, k, v = (random(*shape) for _ in range(3))
        return lambda: F.scaled_dot_product_attention(q, k, v, **options)

    return prepare


def with_gradients(call, *shapes):
    """The call for tensors with these shapes, and the gradients of all."""

    def prepare():
        inputs = [random(*shape).requires_grad_() for shape in shapes]
        grad = torch.ones_like(call(*inputs))
        return lambda: torch.autograd.grad(call(*inputs), inputs, grad)

    return prepare


def attentions():
    rows = {}
    for size, count, shape in [("32x4x64x32", 16, (32, 4, 64, 32)), ("1x12x1024x64", 4, (1, 12, 1024, 64))]:
        rows[f"attention_{size}_x{count}"] = repeat(count, attention(*shape))
        rows[f"attention_causal_{size}_x{count}"] = repeat(count, attention(*shape, is_causal=True))
        call = lambda *x: F.scaled_dot_product_attention(*x, is_causal=True)
        rows[f"attention_with_gradients_causal_{size}_x{count}"] = repeat(count, with_gradients(call, *[shape] * 3))
    return rows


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
        "group_norm_32x64x32x32_x4": repeat(4, group_norm),
        "embedding_32x64x128_x16": repeat(16, embedding),
        "layer_norm_with_gradients_32x64x128_x16": repeat(
            16, with_gradients(lambda x, w, b: F.layer_norm(x, [128], w, b), (32, 64, 128), (128,), (128,))
        ),
        "layer_norm_32x64x128_x16": repeat(16, layer_norm(32, 64, 128)),
        "layer_norm_64x512x1024": repeat(1, layer_norm(64, 512, 1024)),
    }
    | attentions()
)
