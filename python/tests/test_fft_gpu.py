# SPDX-License-Identifier: BSD-3-Clause
"""GPU Fourier transforms compared with the PyTorch CPU reference."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("device", ["mps", "cuda"])
@pytest.mark.parametrize("n", [1, 2, 5, 12, 17, 127, 1009, 4096, 10007])
def test_fft_device(device, n):
    if not getattr(torch2rust, device).is_available():
        pytest.skip(f"{device} unavailable")
    x = torch.randn(2, n, generator=torch.Generator().manual_seed(n))
    for lib, where in [(torch, "cpu"), (torch2rust, device)]:
        a = lib.tensor(x.tolist(), device=where, requires_grad=True)
        z = lib.complex(a, a * 0.25).conj().transpose(0, 1)
        r = lib.fft.rfftn(a, dim=(0, 1), norm="ortho")
        y = lib.fft.irfftn(r, s=(2, n), norm="ortho")
        c = lib.fft.fftn(z, dim=(1, 0), norm="ortho")
        b = lib.fft.ifftn(c, dim=(1, 0), norm="ortho")
        (y.square().sum() + b.real.sum()).backward()
        values = (r, y, c, b, a.grad)
        if lib is torch:
            expected = values
        else:
            for ref, result in zip(expected, values, strict=True):
                assert result.device.type == device
                assert result.dtype == getattr(lib, str(ref.dtype).split(".")[-1])
                torch.testing.assert_close(torch.tensor(result.detach().cpu().tolist()), ref.detach(),
                                           rtol=1e-4, atol=1e-4)
