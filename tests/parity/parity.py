# SPDX-License-Identifier: BSD-3-Clause
"""What a parity suite is made of."""

import os
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

CUDA_REFERENCE = os.environ.get("TORCH2RUST_EXPERIMENTAL_CUDA") == "1"
TRAINING_DEVICE = torch.device("cuda" if CUDA_REFERENCE else "cpu")


@dataclass
class Case:
    """One call compared between PyTorch and torch2rust.

    ``run`` gets the inputs in order. ``args`` holds the other arguments as JSON values, for the Rust
    test to make the same call. ``grad`` names the inputs whose gradients are compared. ``fails``
    marks a call that must raise; the Rust test then compares the kind of error.
    """

    name: str
    op: str
    run: Callable[..., Any]
    inputs: dict[str, torch.Tensor] = field(default_factory=dict)
    args: dict[str, Any] = field(default_factory=dict)
    grad: tuple[str, ...] = ()
    fails: bool = False
