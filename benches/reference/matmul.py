# SPDX-License-Identifier: BSD-3-Clause
"""Products with a given result tensor, for the shapes of ``benches/matmul.rs`` in torch2rust-cpu.

Each call goes through Python and the dispatcher. ``f32_1`` shows what that costs.
"""

import torch
from harness import serve


def mm(m, k, n, dtype=torch.float32, transposed=""):
    """``transposed`` names the operands that are views of a transposed matrix."""

    def prepare():
        a = torch.rand(k, m, dtype=dtype).t() if "a" in transposed else torch.rand(m, k, dtype=dtype)
        b = torch.rand(n, k, dtype=dtype).t() if "b" in transposed else torch.rand(k, n, dtype=dtype)
        out = torch.empty(m, n, dtype=dtype)
        return lambda: torch.mm(a, b, out=out)

    return prepare


def bmm(count, size):
    def prepare():
        a, b = torch.rand(count, size, size), torch.rand(count, size, size)
        out = torch.empty(count, size, size)
        return lambda: torch.bmm(a, b, out=out)

    return prepare


def mv(m, n, transposed=""):
    def prepare():
        a = torch.rand(n, m).t() if "a" in transposed else torch.rand(m, n)
        x, out = torch.rand(n), torch.empty(m)
        return lambda: torch.mv(a, x, out=out)

    return prepare


def dot(n):
    def prepare():
        x, y = torch.rand(n), torch.rand(n)
        return lambda: torch.dot(x, y)

    return prepare


serve(
    {f"f32_{size}": mm(size, size, size) for size in [1, 16, 32, 64, 128, 256, 512, 1024, 2048]}
    | {
        "f64_64": mm(64, 64, 64, torch.float64),
        "f64_512": mm(512, 512, 512, torch.float64),
        "mnist_forward_1": mm(64, 784, 128, transposed="b"),
        "mnist_forward_2": mm(64, 128, 10, transposed="b"),
        "mnist_backward_2": mm(10, 64, 128, transposed="a"),
        "mnist_backward_hidden": mm(64, 10, 128),
        "mnist_backward_1": mm(128, 64, 784, transposed="a"),
        "bmm_32x64": bmm(32, 64),
        "mv_64": mv(64, 64),
        "mv_512": mv(512, 512),
        "mv_512_transposed": mv(512, 512, transposed="a"),
        "mv_2048": mv(2048, 2048),
        "mv_2048_transposed": mv(2048, 2048, transposed="a"),
        "dot_4096": dot(4096),
        "dot_1048576": dot(1048576),
    }
)
