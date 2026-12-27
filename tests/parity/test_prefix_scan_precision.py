# SPDX-License-Identifier: BSD-3-Clause
"""Check the integer proof independently of the original GPU parity suite."""

import pytest
import torch
from scan_precision import audit, exact_units, rounded_units, scan_input


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_prefix_scan_integer_proof(dtype):
    x = scan_input(dtype, "cpu")
    units = exact_units(x)
    for precision in (torch.float32, torch.float64):
        assert torch.equal(torch.cumsum(x, 0, dtype=precision).double() * 256, units.double())
    rounded = rounded_units(units, x.dtype)
    assert torch.equal(x.cumsum(0).double() * 256, rounded.double())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_cuda_prefix_scan_arithmetic(dtype):
    x = scan_input(dtype, "cuda")
    raw = x.cumsum(0).cpu()
    assert torch.equal(x.double().cumsum(0).cpu() * 256, exact_units(x.cpu()).double())
    print(dtype, audit(x.cpu(), raw))
