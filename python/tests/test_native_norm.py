# SPDX-License-Identifier: BSD-3-Clause
"""Both native_norm overloads are sparse-only in PyTorch 2.12.1."""

import pytest
import torch
import torch2rust


def failures(m, device, dtype):
    x = m.ones(2, 3, device=device, dtype=getattr(m, dtype), requires_grad=True)
    for call in (
        lambda: m.native_norm(x),
        lambda: m.native_norm(x, 1),
        lambda: m.native_norm(x, None, [0, 1], False, None),
        lambda: m.native_norm(input=x, p=2, dim=0, keepdim=True, dtype=m.float32),
        lambda: m.native_norm(x, 2, [0]),
    ):
        with pytest.raises((NotImplementedError, TypeError)) as error:
            call()
        assert "native_norm" in str(error.value)
        assert x.grad is None
        yield error.type


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "complex64"])
def test_native_norm(device, dtype):
    if device != "cpu" and not all(getattr(m, device).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{device} unavailable")
    assert list(failures(torch2rust, device, dtype)) == list(failures(torch, device, dtype))
