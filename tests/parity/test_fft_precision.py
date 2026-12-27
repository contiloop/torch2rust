# SPDX-License-Identifier: BSD-3-Clause
"""The direct DFT must reject both float32 neighbors of a rounded component."""

import pytest
import torch
from suites.cpu.fft import _certify, _roots


@pytest.mark.parametrize("forward", [True, False])
def test_dft_rounding(forward):
    x = torch.arange(17, dtype=torch.float64)
    z = torch.complex(x, x.square())
    transformed = torch.ops.aten._fft_c2c(z, [0], 0, forward).cfloat()
    roots = _roots(z.numel())
    for k, components in enumerate(torch.view_as_real(transformed)):
        for part, value in enumerate(components):
            args = z.tolist(), roots, -k if forward else k, part
            _certify(*args, value)
            for neighbor in torch.nextafter(value, torch.tensor([-torch.inf, torch.inf])):
                with pytest.raises(AssertionError):
                    _certify(*args, neighbor)
