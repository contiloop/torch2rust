# SPDX-License-Identifier: BSD-3-Clause
"""The direct DFT must reject both float32 neighbors of a rounded component."""

import pytest
import torch
from suites.cpu.fft import _certify, _roots


@pytest.mark.parametrize("forward", [True, False])
def test_dft_rounding(forward):
    x = torch.arange(17, dtype=torch.float64)
    z = torch.complex(x, x.square())
    transformed = torch.ops.aten._fft_c2c(z, [0], 0, forward).cfloat()
    roots = _roots(z.numel())
    for k, components in enumerate(torch.view_as_real(transformed)):
        for part, value in enumerate(components):
            args = z.tolist(), roots, -k if forward else k, part
            _certify(*args, value)
            for neighbor in torch.nextafter(value, torch.tensor([-torch.inf, torch.inf])):
                with pytest.raises(AssertionError):
                    _certify(*args, neighbor)


def test_mps_fft_resize_guard_preserves_the_original_call():
    from suites import aten_ops, gpu_aten_ops

    x = aten_ops.T([1], "complex64")
    out = dict(aten_ops.T([3, 1, 2], "complex64"), stride=[5, 5, 2], offset=1)
    args = dict(self=x, dim=[0], normalization=1, forward=True, out=out)
    example = {"op": "_fft_c2c.out", "args": args}
    # Never submit a mismatched output to Metal, even in the regression test.
    assert gpu_aten_ops.aborts_on_mps(example)
    assert not gpu_aten_ops.aborts_on_mps(dict(example, args=dict(args, out=x)))
    assert not gpu_aten_ops.aborts_on_mps(dict(example, op="_fft_r2c.out"))
    expected = aten_ops.run_on(dict(example, device="cpu"), "cpu")
    if gpu_aten_ops.HAS_MPS:
        assert gpu_aten_ops.run_call(example) == expected | {"mps": "error"}
    assert out["size"] == [3, 1, 2] and expected["results"][0]["size"] == [1]
