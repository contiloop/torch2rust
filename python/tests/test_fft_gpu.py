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


@pytest.mark.parametrize("device", ["mps", "cuda"])
@pytest.mark.parametrize("complex_input", [False, True])
def test_stft_device(device, complex_input):
    if not getattr(torch2rust, device).is_available():
        pytest.skip(f"{device} unavailable")

    def compute(m, where):
        x = m.tensor(torch.linspace(-1, 1, 61).tolist(), device=where, requires_grad=True)
        signal = m.complex(x, x * 0.5) if complex_input else x
        w = m.tensor(torch.linspace(0.25, 1, 17).tolist(), device=where, requires_grad=True)
        opts = dict(n_fft=17, hop_length=5, window=w, normalized=True)
        spectrum = signal.stft(return_complex=True, **opts)
        result = spectrum.istft(return_complex=complex_input, length=61, **opts)
        (result.real.square().sum() + spectrum.real.square().mean()).backward()
        return spectrum, result, x.grad, w.grad

    for ref, result in zip(compute(torch, "cpu"), compute(torch2rust, device), strict=True):
        assert result.device.type == device
        torch.testing.assert_close(torch.tensor(result.detach().cpu().tolist()), ref.detach(),
                                   rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_fft_strided_out(device):
    if not getattr(torch2rust, device).is_available():
        pytest.skip(f"{device} unavailable")
    m = torch2rust
    empty = m.empty((0, 7), device=device)
    assert tuple(m.fft.rfft(empty).shape) == (0, 4)
    x = torch.arange(66, dtype=torch.float32).reshape(2, 33) / 33
    a = m.tensor(x.tolist(), device=device)[:, 1::2]
    for norm in ("forward", "backward", "ortho"):
        out = m.empty((16, 2), dtype=m.complex64, device=device).t()
        assert m.fft.fft(a, norm=norm, out=out) is out
        expected = torch.fft.fft(x[:, 1::2], norm=norm)
        torch.testing.assert_close(torch.tensor(out.cpu().tolist()), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_fft_small_lengths(device):
    if not getattr(torch2rust, device).is_available():
        pytest.skip(f"{device} unavailable")
    generator = torch.Generator().manual_seed(29)
    for n in range(1, 129):
        x = torch.randn(n, generator=generator)
        a = torch2rust.tensor(x.tolist(), device=device)
        for name, norm in (("fft", "backward"), ("ihfft", "ortho")):
            expected = getattr(torch.fft, name)(x, norm=norm)
            result = getattr(torch2rust.fft, name)(a, norm=norm)
            assert result.device.type == device
            torch.testing.assert_close(torch.tensor(result.resolve_conj().cpu().tolist()), expected,
                                       rtol=1e-4, atol=1e-4)
