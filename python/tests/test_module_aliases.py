# SPDX-License-Identifier: BSD-3-Clause
"""The local imports in torch.nn.modules refer to the original objects."""

import importlib

import pytest
import torch
import torch2rust


ALIASES = {
    "activation": "Module NonDynamicallyQuantizableLinear Parameter Tensor constant_",
    "batchnorm": "Module Parameter Tensor",
    "container": "Module Parameter",
    "flatten": "Module Tensor",
    "linear": "Module Parameter Tensor",
    "module": "Buffer Parameter RemovableHandle Tensor device dtype",
    "normalization": "Module Parameter Size Tensor",
    "sparse": "Module Parameter Tensor",
    "transformer": "LayerNorm Linear Module ModuleList MultiheadAttention Tensor xavier_uniform_",
}


@pytest.mark.parametrize("file", ALIASES)
def test_module_aliases(file):
    for m in (torch, torch2rust):
        module = importlib.import_module(f"{m.__name__}.nn.modules.{file}")
        for name in ALIASES[file].split():
            if name in ("Tensor", "Size", "device", "dtype"):
                owner = m
            elif name == "RemovableHandle":
                owner = importlib.import_module(f"{m.__name__}.utils.hooks")
            elif name == "NonDynamicallyQuantizableLinear":
                owner = m.nn.modules.linear
            elif name.endswith("_"):
                owner = m.nn.init
            else:
                owner = m.nn
            assert getattr(module, name) is getattr(owner, name)
