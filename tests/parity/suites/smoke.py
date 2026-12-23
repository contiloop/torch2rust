# SPDX-License-Identifier: BSD-3-Clause
"""Checks the comparison tool itself."""

import torch
from parity import Case


def cases():
    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    yield Case("mul", "mul", torch.mul, {"self": a, "other": a.t().reshape(2, 3)}, grad=("self", "other"))
    yield Case("empty", "neg", torch.neg, {"self": torch.empty(0, 3, dtype=torch.float64)})
    yield Case("bool", "gt", lambda self: self > 2, {"self": a}, {"other": 2})
    yield Case("half", "clone", torch.clone, {"self": a.to(torch.bfloat16)})
    yield Case("shape", "mm", torch.mm, {"self": a, "mat2": a}, fails=True)
