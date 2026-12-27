# SPDX-License-Identifier: BSD-3-Clause
"""Short-time spectra, overlap-add, and gradients against PyTorch."""

import pytest
import torch
import torch2rust

from opinfo import check_values, compare_samples, select


@pytest.mark.parametrize("op", select(["stft", "istft"]), ids=lambda op: op.name)
def test_opinfo(op):
    assert compare_samples(op, "cpu", "all")[0] > 0


@pytest.mark.parametrize("n", [1, 7, 8, 17, 1009])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("center", [False, True])
def test_roundtrip(n, complex_input, center):
    def run(m):
        hop = max(1, n // 3)
        size = n + 4 * hop
        x = m.arange(size * 2, dtype=m.float64).reshape(size, 2).transpose(0, 1) / size
        if complex_input:
            x = m.complex(x, x / 3).conj()
        x.requires_grad_()
        w = (m.arange(n, dtype=m.float64) / n + 1).requires_grad_()
        kwargs = dict(n_fft=n, hop_length=hop, window=w, center=center, normalized=True)
        spectrum = x.stft(**kwargs, return_complex=True)
        y = spectrum.istft(**kwargs, length=size, return_complex=complex_input)
        (y.real.square().sum() + spectrum.abs().sum() / n).backward()
        return spectrum, y, x.grad, w.grad

    for expected, actual in zip(run(torch), run(torch2rust), strict=True):
        check_values(expected, actual)


@pytest.mark.parametrize("mode", ["reflect", "constant", "replicate", "circular"])
@pytest.mark.parametrize("center", [True, False])
def test_short_window(mode, center):
    def run(m):
        x = m.arange(32, dtype=m.float64)[1::2]
        return m.functional.stft(x, 8, 2, 4, m.ones(4), center, mode, True, False, False,
                                 align_to_window=None if center else True)

    check_values(run(torch), run(torch2rust))


def test_no_overlap_and_invalid_options():
    for m in (torch, torch2rust):
        x = m.ones(16)
        with pytest.raises(RuntimeError):
            m.stft(x, 8)
        with pytest.raises(RuntimeError):
            m.stft(x, 8, align_to_window=False, return_complex=True)
        with pytest.raises(RuntimeError):
            m.stft(x, 8, window=m.ones(7), return_complex=True)
        with pytest.raises(RuntimeError):
            m.istft(m.ones((5, 4), dtype=m.complex64), 8, window=m.zeros(8))


@pytest.mark.parametrize("length", [None, 10, 23])
@pytest.mark.parametrize("complex_window", [True, False])
def test_window_and_spectrum_gradients(length, complex_window):
    def run(m):
        raw = m.arange(8 * 5, dtype=m.float64).reshape(5, 8) / 13
        spectrum = m.complex(raw, raw / 3).transpose(0, 1).conj().requires_grad_()
        w = (m.arange(12, dtype=m.float64)[::2] / 10 + 1)
        if complex_window:
            w = m.complex(w, w / 5)
        w.requires_grad_()
        y = m.istft(spectrum, 8, 2, 6, w, length=length, onesided=False, return_complex=complex_window)
        y.real.square().sum().backward()
        return y, spectrum.grad, w.grad

    if length == 23:
        # The padded short window leaves the final sample uncovered.
        for m in (torch, torch2rust):
            with pytest.raises(RuntimeError, match="window overlap add"):
                run(m)
        return
    for expected, actual in zip(run(torch), run(torch2rust), strict=True):
        check_values(expected, actual)


def test_uncentered_ignores_pad_mode():
    def run(m):
        return m.stft(m.arange(16, dtype=m.float64), 8, 2, 4, center=False, align_to_window=True,
                      pad_mode="ignored", return_complex=True)

    check_values(run(torch), run(torch2rust))


def test_extend_with_zeros():
    def run(m):
        x = m.arange(18, dtype=m.float64)
        w = m.ones(8, dtype=m.float64)
        s = m.stft(x, 8, 2, window=w, return_complex=True)
        return m.istft(s, 8, 2, window=w, length=29)

    check_values(run(torch), run(torch2rust))


def test_complex_window_and_alignment_errors():
    def run(m):
        x = m.arange(21, dtype=m.float32)
        w = m.ones(8, dtype=m.complex64)
        with pytest.raises(RuntimeError, match="onesided"):
            m.stft(x, 8, window=w, onesided=True)
        with pytest.raises(RuntimeError, match="setStorage"):
            m.stft(x, 8, win_length=5, center=False, align_to_window=True, return_complex=True)
        return m.stft(x, 8, window=w)

    check_values(run(torch), run(torch2rust))
