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
