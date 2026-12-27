# SPDX-License-Identifier: BSD-3-Clause
"""The MPS copy helper returns its destination without bumping its version."""

import pytest
import torch
import torch2rust


def test_copy_from_and_resize_cpu():
    for m in (torch, torch2rust):
        src, dst = m.ones(2), m.zeros(1)
        with pytest.raises(NotImplementedError, match=r"(?i)_copy_from_and_resize.*cpu"):
            m._copy_from_and_resize(src, dst)
        with pytest.raises(TypeError):
            m._copy_from_and_resize(src, dst, out=dst)


CONVERSIONS = ("int32", "bool", "float16", "bfloat16", "complex64")


@pytest.mark.parametrize("source,target", [("cpu", "mps"), ("mps", "cpu"), ("mps", "mps")])
@pytest.mark.parametrize("case", [
    *CONVERSIONS, "view", "empty", "scalar", "src_grad", "dst_grad", "no_grad",
])
def test_copy_from_and_resize(source, target, case):
    if not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m):
        src = m.tensor([[1.5, -2.25, 3.0], [4.0, 0.0, 6.5]], device=source).t()
        dtype = getattr(m, case) if case in CONVERSIONS else m.float32
        dst = m.zeros(1, device=target, dtype=dtype)
        if case in CONVERSIONS or case == "src_grad":
            src.requires_grad_()
        elif case == "view":
            dst = m.zeros(3, 3, device=target)[1:].t()
        elif case == "empty":
            src = m.empty(0, 3, device=source)
        elif case == "scalar":
            src = m.tensor(2.5, device=source)
        elif case == "dst_grad":
            dst.requires_grad_()
        if case == "no_grad":
            src.requires_grad_()
            dst.fill_(1)
            with m.no_grad():
                result = m._copy_from_and_resize(src, dst)
        else:
            result = m._copy_from_and_resize(src, dst)
        if dst.requires_grad:
            with pytest.raises(RuntimeError, match="derivative for aten::_copy_from_and_resize"):
                (result.real if case == "complex64" else result).sum().backward()
        return (result is dst, tuple(dst.shape), dst.stride(), dst.storage_offset(),
                dst.dtype == dtype, dst.device.type, src._version, dst._version,
                dst.requires_grad, dst.cpu().tolist())

    expected = run(torch)
    assert run(torch2rust) == expected
