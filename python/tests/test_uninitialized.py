# SPDX-License-Identifier: BSD-3-Clause
"""Uninitialized tensor state and materialization."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("kind", ["UninitializedParameter", "UninitializedBuffer"])
def test_materialize(kind):
    def run(m):
        value = getattr(m.nn, kind)(dtype=m.float64)
        assert m.nn.parameter.is_lazy(value)
        with pytest.raises(RuntimeError):
            _ = value.shape
        with pytest.raises(ValueError):
            value + 1
        before = repr(value), value.requires_grad, str(value.device), str(value.dtype)
        value.materialize((2, 3), dtype=m.float32)
        assert not m.nn.parameter.is_lazy(value)
        return before, type(value).__name__, tuple(value.shape), str(value.dtype), value.requires_grad

    assert run(torch) == run(torch2rust)
