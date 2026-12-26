# SPDX-License-Identifier: BSD-3-Clause
"""Every writer supplies one whole element even with thousands of duplicate destinations."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("device", ["mps", "cuda"])
@pytest.mark.parametrize("op", ["scatter_", "index_put_"])
@pytest.mark.parametrize("dtype", [
    "bool", "uint8", "int8", "int16", "int32", "int64", "uint16", "uint32", "uint64",
    "float16", "bfloat16", "float32", "float64",
])
def test_repeated_writes(device, op, dtype):
    if not all(getattr(m, device).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{device} unavailable")
    if dtype == "float64" and device == "mps":
        pytest.skip("MPS has no double precision")
    values = [0x123456781234567, 0x765432187654321] if dtype.endswith("64") and "int" in dtype else [17, 89]
    if dtype == "bool":
        values = [False, True]
    if "float" in dtype:
        values = [1.125, -38.75]
    positions = [1, 3, 1, 3] * 8192

    def write(m, src, idx, dev):
        x = m.zeros(5, dtype=getattr(m, dtype), device=dev)
        index = m.tensor(idx, dtype=m.int64, device=dev)
        source = m.tensor(src, dtype=getattr(m, dtype), device=dev)
        if op == "scatter_":
            x.scatter_(0, index, source)
        else:
            x.index_put_((index,), source)
        return x.cpu().tolist()

    # Obtain the two possible whole writes independently. Some PyTorch
    # devices lack bare unsigned scatter, so use its typed tensor conversion.
    expected = torch.tensor(values, dtype=getattr(torch, dtype)).tolist()
    zero = torch.zeros(1, dtype=getattr(torch, dtype)).item()
    result = write(torch2rust, [values[0], values[1], values[1], values[0]] * 8192,
                   positions, device)
    assert result[::2] == [zero] * 3
    assert all(x in expected for x in result[1::2])


def test_expanded_gpu_writes():
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")
    base = torch2rust.zeros(3, device="mps")
    view = base.expand(4, 3)
    view.fill_(5)
    mask = torch2rust.tensor([[True, False, False], [False, False, True],
                              [False, False, False], [False, False, False]], device="mps")
    view.masked_fill_(mask, 2)
    expected = torch.full((3,), 5.0).masked_fill(torch.tensor(mask.cpu().tolist()).any(0), 2)
    assert base.cpu().tolist() == expected.tolist()
    with pytest.raises(RuntimeError, match="single memory location"):
        view.copy_(torch2rust.ones_like(view))
