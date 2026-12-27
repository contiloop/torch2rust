# SPDX-License-Identifier: BSD-3-Clause
"""Public argument descriptions shared by FFT and window functions."""

import torch
import torch2rust


def docs(m):
    w = m.signal.windows.windows
    assert w.factory_common_args is m.fft.factory_common_args
    yield m.fft.common_args
    yield m.fft.factory_common_args
    yield w.window_common_args
    for desc in ("", "    a (int): x\n        continued\n    b y\n    a z",
                 "first\n     deeper\n\t\t\t\tsecond argument"):
        yield w.parse_kwargs(desc)
    yield w.merge_dicts()
    yield w.merge_dicts({"x": 1}, {"y": 2, "x": 3})


def test_documentation():
    assert list(docs(torch2rust)) == list(docs(torch))


def test_special_and_fft_share_the_argument_descriptions():
    for lib in (torch, torch2rust):
        assert lib.special.common_args is lib.fft.common_args
