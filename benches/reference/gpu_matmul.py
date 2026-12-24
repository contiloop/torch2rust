# SPDX-License-Identifier: BSD-3-Clause
"""Products on ``mps`` for the shapes of ``benches/gpu_matmul.rs`` in torch2rust-gpu.

A call makes some products and waits for the GPU. The wait alone takes about 0.1 ms on both sides.
"""

import torch
from harness import serve


def random(*sizes):
    return torch.rand(sizes, device="mps")


def repeat(count, a, b, multiply):
    def call():
        for _ in range(count):
            multiply(a, b)
        torch.mps.synchronize()

    return call


def mm(m, k, n, count, transposed=""):
    """``transposed`` names the operands that are views of a transposed matrix."""

    def prepare():
        a = random(k, m).t() if "a" in transposed else random(m, k)
        b = random(n, k).t() if "b" in transposed else random(k, n)
        return repeat(count, a, b, torch.mm)

    return prepare


def bmm(count, size):
    return lambda: repeat(16, random(count, size, size), random(count, size, size), torch.bmm)


serve(
    {f"f32_{size}_x16": mm(size, size, size, 16) for size in [64, 128, 256]}
    | {f"f32_{size}": mm(size, size, size, 1) for size in [512, 1024, 2048]}
    | {
        "f32_1000": mm(1000, 1000, 1000, 1),
        "f32_2048_transposed": mm(2048, 2048, 2048, 1, "ab"),
        "mnist_forward_1_x16": mm(64, 784, 128, 16, "b"),
        "mnist_forward_2_x16": mm(64, 128, 10, 16, "b"),
        "mnist_backward_2_x16": mm(10, 64, 128, 16, "a"),
        "mnist_backward_hidden_x16": mm(64, 10, 128, 16),
        "mnist_backward_1_x16": mm(128, 64, 784, 16, "a"),
        "bmm_32x64_x16": bmm(32, 64),
        "bmm_256x16_x16": bmm(256, 16),
        "matrix_vector_x16": mm(2048, 2048, 1, 16),
        "vector_matrix_x16": mm(1, 2048, 2048, 16),
    }
)
