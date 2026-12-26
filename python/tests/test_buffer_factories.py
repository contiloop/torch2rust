# SPDX-License-Identifier: BSD-3-Clause
"""Buffer ownership, byte offsets and array conversion."""

import gc
import numpy as np
import pytest
import torch
import torch2rust as t


def test_buffer_offset_and_lifetime():
    data = bytearray(range(32))
    x = t.frombuffer(data, dtype=t.int32, offset=4, count=3)
    assert x.tolist() == torch.frombuffer(data, dtype=torch.int32, offset=4, count=3).tolist()
    x.zero_()
    assert x.tolist() == np.frombuffer(data, dtype=np.int32, offset=4, count=3).tolist()
    with pytest.raises(BufferError):
        data.extend(b"x")
    del x
    gc.collect()
    data.extend(b"x")


@pytest.mark.parametrize("count,offset", [(0, 0), (3, 0), (-1, 1), (1, -1), (-1, 8)])
def test_buffer_bounds(count, offset):
    for m in (torch, t):
        with pytest.raises(ValueError):
            m.frombuffer(bytearray(8), dtype=m.float32, count=count, offset=offset)


def test_asarray_alias():
    for m in (torch, t):
        a = np.arange(6, dtype=np.float32)
        x = m.asarray(a, copy=False)
        assert x.data_ptr() == a.ctypes.data
        assert m.asarray(x, copy=True).data_ptr() != x.data_ptr()
        with pytest.raises(ValueError):
            m.asarray(x, dtype=m.float64, copy=False)
        with pytest.raises(ValueError):
            m.asarray([1, 2], copy=False)
        x.requires_grad_()
        y = m.asarray(x * 3, copy=True, requires_grad=True)
        y.sum().backward()
        assert x.grad.tolist() == torch.full((6,), 3.).tolist()


def test_asarray_capsule():
    data = torch.arange(6)
    result = t.asarray(torch.to_dlpack(data))
    assert data.data_ptr() == result.data_ptr()


def test_read_only_buffer_is_protected():
    data = bytes(range(8))
    with pytest.warns(UserWarning, match="not writable"):
        x = t.frombuffer(data, dtype=t.int32)
    x.zero_()
    assert data == bytes(range(8))
    with pytest.raises(ValueError):
        t.asarray(data, dtype=t.int32, copy=False)
