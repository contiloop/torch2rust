# SPDX-License-Identifier: BSD-3-Clause
"""Padding on strided inputs, including gradients of repeated border elements."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("mode", ["constant", "reflect", "replicate", "circular"])
@pytest.mark.parametrize("pad", [(1, 2), (1, -1, 2, 1), (1, 1, 0, -1, 1, 2)])
def test_padding(device, mode, pad):
    if device == "mps" and not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m):
        shape = (4,) + (4,) * (len(pad) // 2)
        x = m.arange(4 * 4 ** (len(pad) // 2), device=device, dtype=m.float32).reshape(shape)
        x.requires_grad_()
        y = m.nn.functional.pad(x.transpose(-1, -2), pad, mode, 1.5 if mode == "constant" else None)
        (y * y).sum().backward()
        return y.cpu().tolist(), y.stride(), y.storage_offset(), x.grad.cpu().tolist()

    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("kind", ["Constant", "Zero", "Reflection", "Replication", "Circular"])
@pytest.mark.parametrize("dims", [1, 2, 3])
def test_padding_layers(kind, dims):
    def run(m):
        cls = getattr(m.nn, f"{kind}Pad{dims}d")
        layer = cls(1, 2.5) if kind == "Constant" else cls(1)
        x = m.ones((2,) + (4,) * dims)
        return repr(layer), layer.padding, layer(x).tolist()

    assert run(torch2rust) == run(torch)


def test_reflection_at_dimension_size(m):
    with pytest.raises(RuntimeError, match="Padding size should be less"):
        m.nn.functional.pad(m.ones(4, 2), (1, 2), "reflect")


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("dtype", [
    "bool", "int8", "uint8", "int16", "int32", "int64", "uint16", "uint32", "uint64",
    "float16", "bfloat16", "float32", "float64", "complex32", "complex64", "complex128",
])
def test_padding_types(device, dtype):
    if device == "mps":
        if not all(m.mps.is_available() for m in (torch, torch2rust)):
            pytest.skip("MPS unavailable")
        if dtype in ("float64", "complex128"):
            pytest.skip("MPS has no double precision")

    def run(m, mode):
        values = [1 + 2j, 3 - 4j, 5 + 6j] if dtype.startswith("complex") else [1, 0, 3]
        x = m.tensor([values], dtype=getattr(m, dtype), device=device)
        if dtype.startswith("complex"):
            x = x.conj()
        return m.nn.functional.pad(x, (1, 2), mode).cpu().tolist()

    for mode in ("constant", "reflect", "replicate", "circular"):
        try:
            expected = run(torch, mode)
        except (RuntimeError, TypeError) as error:
            with pytest.raises(type(error)):
                run(torch2rust, mode)
        else:
            assert run(torch2rust, mode) == expected, mode


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("mode", ["replicate", "reflect"])
def test_mps_corner_gradients(dtype, mode):
    if not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")
    # Each corner receives several contributions. Metal rounds after summing
    # them all, so narrowing each axis separately changes the answer.
    from suites.aten_ops import pattern
    values = pattern(2 * 7**3, getattr(torch, dtype), 19).reshape(2, 7, 7, 7)

    def run(m):
        x = m.ones(2, 4, 4, 4, dtype=getattr(m, dtype), device="mps", requires_grad=True)
        y = m.nn.functional.pad(x, (1, 2) * 3, mode)
        y.backward(m.tensor(values.tolist(), dtype=x.dtype, device="mps"))
        return x.grad.cpu().tolist()

    assert run(torch2rust) == run(torch)
