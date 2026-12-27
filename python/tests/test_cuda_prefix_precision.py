# SPDX-License-Identifier: BSD-3-Clause
"""Compare both CUDA results to integer sums without replacing either output."""

import pytest
import torch
import torch2rust

from compare import to_torch
from opinfo import arguments
from scan_precision import audit, scan_input


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_cuda_prefix_precision(dtype):
    if not (torch.cuda.is_available() and torch2rust.cuda.is_available()):
        pytest.skip("CUDA unavailable")
    x = scan_input(dtype, "cuda")
    raw = x.cumsum(0).cpu()
    (input_,), _ = arguments((x,), {})
    actual = to_torch(input_.cumsum(0))
    print(dtype, audit(x.cpu(), raw, actual))
