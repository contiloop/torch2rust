# SPDX-License-Identifier: BSD-3-Clause
"""The CPU power kernel casts a scalar exponent before the power operation."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("dtype, exponent", [("bfloat16", 300), ("float16", 2050)])
def test_power_gradient_rounds_the_preceding_exponent(dtype, exponent):
    def run(m):
        x = m.tensor([-1., 1.], dtype=getattr(m, dtype), requires_grad=True)
        x.clone().pow_(exponent).sum().backward()
        return x.grad.tolist(), x.pow(exponent - 1).tolist()

    assert run(torch2rust) == run(torch)
