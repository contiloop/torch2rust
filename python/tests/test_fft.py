# SPDX-License-Identifier: BSD-3-Clause
"""Compare complex cotangents and the original leaf gradients with PyTorch."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("name", ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft"])
@pytest.mark.parametrize("suffix", ["", "2", "n"])
@pytest.mark.parametrize("norm", [None, "ortho", "forward"])
def test_transform_backward(name, suffix, norm):
    def run(m):
        values = m.arange(24, dtype=m.float64).reshape(4, 6)
        if name not in ("rfft", "ihfft"):
            values = m.complex(values, values / 7)
        values.requires_grad_()
        x = values.transpose(0, 1).conj()
        transform = getattr(m.fft, name + suffix)
        kwargs = dict(s=(5, 7), dim=(-1, 0)) if suffix else dict(n=7, dim=0)
        y = transform(x, norm=norm, **kwargs)
        grad = m.arange(y.numel(), dtype=m.float64).reshape(y.shape) / 11
        if y.is_complex():
            grad = m.complex(grad, grad + 1)
        y.backward(grad)
        return y, values.grad

    for ref, result in zip(run(torch), run(torch2rust), strict=True):
        assert str(result.dtype) == str(ref.dtype)
        torch.testing.assert_close(torch.tensor(result.tolist(), dtype=ref.dtype), ref.detach())


@pytest.mark.parametrize("name", ["fftfreq", "rfftfreq"])
def test_frequency_out(name):
    out = torch2rust.empty(0, dtype=torch2rust.float64)
    actual = getattr(torch2rust.fft, name)(17, d=0.25, out=out)
    assert actual is out
    ref = getattr(torch.fft, name)(17, d=0.25, dtype=torch.float64)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=ref.dtype), ref)


@pytest.mark.parametrize("name", ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft", "fftn", "ihfftn"])
def test_out_with_gradient(name):
    def run(m):
        x = m.ones((3, 4), requires_grad=True)
        dtype = m.float32 if name in ("hfft", "irfft") else m.complex64
        out = m.empty(0, dtype=dtype)
        return getattr(m.fft, name)(x, out=out).requires_grad

    try:
        expected = run(torch)
    except RuntimeError:
        with pytest.raises(RuntimeError):
            run(torch2rust)
    else:
        assert run(torch2rust) == expected


def test_fft_opinfo_cpu():
    from opinfo import compare_samples, select

    names = ["fft." + name + suffix for suffix in ("", "2", "n")
             for name in ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft")]
    for op in select(names + ["fft.fftshift", "fft.ifftshift"]):
        values, _ = compare_samples(op, "cpu", "all")
        assert values > 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fft_batch_layout(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch2rust.cuda.is_available()):
        pytest.skip("CUDA unavailable")

    def run(m):
        x = m.arange(2 * 3 * 5 * 7, device=device, dtype=m.float32).reshape(2, 3, 5, 7).transpose(0, 2)
        z = m.complex(x, x)
        yield m.fft.fft(m.ones((5, 6, 7), device=device, dtype=m.bool), n=10, dim=1, norm="ortho")
        yield m.fft.ihfft(x, dim=1, out=m.empty(0, dtype=m.complex64, device=device))
        for axes in ((0, 1), (2, 0), (3, 0, 1, 2)):
            yield m.fft.fftn(z, dim=axes)
            yield m.fft.rfftn(x, dim=axes)
            yield m.fft.irfftn(z, dim=axes)
            yield m.fft.fftn(z, dim=axes, out=m.empty(0, dtype=m.complex64, device=device))

    for expected, result in zip(run(torch), run(torch2rust), strict=True):
        assert tuple(result.shape) == tuple(expected.shape)
        assert result.stride() == expected.stride()
