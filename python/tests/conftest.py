# SPDX-License-Identifier: BSD-3-Clause
"""Every test runs the same code with PyTorch and with torch2rust.

``cargo xtask python`` builds the package that is tested, and ``PYTHONPATH`` has to name its folder.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch2rust

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tests/parity"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(params=[torch, torch2rust], ids=["torch", "torch2rust"])
def m(request):
    """A module for tests that state what holds for both."""
    return request.param


@pytest.fixture(autouse=True)
def same_settings():
    """A test must not leave a setting behind that another one sees. Both modules begin with the same random
    numbers."""
    for module in (torch, torch2rust):
        module.default_generator.manual_seed(0)
    yield
    for module in (torch, torch2rust):
        assert module.is_grad_enabled() and not module.is_inference_mode_enabled()
        assert str(module.get_default_dtype()) == "torch.float32"
