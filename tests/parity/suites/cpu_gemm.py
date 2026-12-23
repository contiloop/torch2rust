# SPDX-License-Identifier: BSD-3-Clause
"""Matrix products on the CPU, for the raw kernels of torch2rust-cpu."""

import torch
from parity import Case

FLOATS = [torch.float32, torch.float64]
INTEGERS = [torch.int64, torch.int32, torch.uint8]


def name_of(dtype):
    return str(dtype).removeprefix("torch.")


def numbers(shape, dtype):
    # Positive, so that no sum cancels and relative errors have a meaning. The tests in Rust compare
    # numbers of both signs with exact sums.
    if dtype.is_floating_point:
        return torch.rand(shape, dtype=dtype)
    return torch.randint(0, 200 if dtype == torch.uint8 else 2**31 - 1, shape, dtype=dtype)


def addmm(alpha, beta):
    return lambda self, mat1, mat2: torch.addmm(self, mat1, mat2, beta=beta, alpha=alpha)


def cases():
    shapes = [(1, 1, 1), (2, 3, 4), (17, 33, 9), (64, 128, 10), (64, 784, 128), (130, 70, 200), (3, 0, 2)]
    for dtype in FLOATS + INTEGERS:
        for m, k, n in shapes:
            inputs = {"mat1": numbers((m, k), dtype), "mat2": numbers((k, n), dtype)}
            yield Case(f"mm_{name_of(dtype)}_{m}x{k}x{n}", "mm", torch.mm, inputs)
    for dtype in FLOATS + [torch.int64]:
        for alpha, beta in [(1, 1), (3, 2), (0, 2), (2, 0)]:
            inputs = {
                "self": numbers((40, 50), dtype),
                "mat1": numbers((40, 30), dtype),
                "mat2": numbers((30, 50), dtype),
            }
            name = f"addmm_{name_of(dtype)}_{alpha}_{beta}"
            yield Case(name, "addmm", addmm(alpha, beta), inputs, {"alpha": alpha, "beta": beta})
    for dtype in FLOATS:
        for m, n in [(1, 5), (7, 1), (50, 60), (300, 200)]:
            inputs = {"mat1": numbers((m, n), dtype), "mat2": numbers((n, 1), dtype)}
            yield Case(f"mv_{name_of(dtype)}_{m}x{n}", "mm", torch.mm, inputs)
        inputs = {"batch1": numbers((9, 20, 30), dtype), "batch2": numbers((9, 30, 40), dtype)}
        yield Case(f"bmm_{name_of(dtype)}", "bmm", torch.bmm, inputs)

        special = numbers((20, 40), dtype)
        special[3, 5], special[7, 11], special[7, 12] = float("nan"), float("inf"), float("-inf")
        other = numbers((40, 30), dtype)
        other[11, 2] = 0
        yield Case(f"special_{name_of(dtype)}", "mm", torch.mm, {"mat1": special, "mat2": other})
        # The old contents of the result do not count when `beta` is 0.
        inputs = {
            "self": torch.full((20, 30), float("nan"), dtype=dtype),
            "mat1": numbers((20, 40), dtype),
            "mat2": other,
        }
        name = f"nan_result_{name_of(dtype)}"
        yield Case(name, "addmm", addmm(1, 0), inputs, {"alpha": 1, "beta": 0})
    a = numbers((2, 3), torch.float32)
    yield Case("shape_mismatch", "mm", torch.mm, {"mat1": a, "mat2": a}, fails=True)
