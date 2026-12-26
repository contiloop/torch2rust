# SPDX-License-Identifier: BSD-3-Clause
"""Periodic and symmetric windows, on the same sample positions as PyTorch."""

import pytest
import torch
import torch2rust as t


@pytest.mark.parametrize("name", ["hann", "hamming", "bartlett", "blackman", "cosine", "exponential",
                                   "gaussian", "kaiser", "general_cosine", "general_hamming", "nuttall"])
@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_windows(name, sym, device):
    if device == "mps" and not t.mps.is_available():
        pytest.skip("MPS unavailable")
    kwargs = {"a": [0.42, 0.5, 0.08]} if name == "general_cosine" else {}
    for n in (0, 1, 8, 17):
        ref = getattr(torch.signal.windows, name)(n, sym=sym, **kwargs)
        actual = getattr(t.signal.windows, name)(n, sym=sym, device=device, **kwargs)
        tol = (1.3e-6, 1e-5) if device == "cpu" else (1e-4, 1e-4)
        torch.testing.assert_close(torch.tensor(actual.cpu().tolist()), ref, rtol=tol[0], atol=tol[1])
