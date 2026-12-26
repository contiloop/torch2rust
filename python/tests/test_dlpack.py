# SPDX-License-Identifier: BSD-3-Clause
"""DLPack ownership, strides and offsets across three independent runtimes."""

import gc
import weakref

import numpy as np
import pytest
import torch
import torch2rust as t


@pytest.mark.parametrize("producer,consumer", [(t, torch), (torch, t), (t, t)])
@pytest.mark.parametrize("version", [None, (1, 0)])
def test_capsule(producer, consumer, version):
    base = producer.arange(24, dtype=producer.float32).reshape(4, 6)
    view = base[1:, 1::2].t()
    capsule = view.__dlpack__(max_version=version)
    result = consumer.from_dlpack(capsule)
    assert result.data_ptr() == view.data_ptr()
    assert result.stride() == view.stride()
    assert result.tolist() == view.tolist()
    with pytest.raises(RuntimeError):
        consumer.from_dlpack(capsule)
    del view, capsule
    gc.collect()
    result.add_(3)
    assert result.tolist() == base[1:, 1::2].t().tolist()


@pytest.mark.parametrize("consume", [False, True])
@pytest.mark.parametrize("version", [None, (1, 0)])
def test_release(consume, version):
    a = np.arange(16, dtype=np.int64)
    freed = []
    weakref.finalize(a, freed.append, "released")
    tensor = t.from_dlpack(a)
    capsule = t.utils.dlpack.to_dlpack(tensor) if version is None else tensor.__dlpack__(max_version=version)
    if consume:
        result = torch.from_dlpack(capsule)
    del a, tensor
    gc.collect()
    assert not freed
    del capsule
    gc.collect()
    if consume:
        assert not freed
        del result
    gc.collect()
    assert freed == ["released"]


def test_numpy_sharing():
    a = np.arange(24, dtype=np.float64).reshape(4, 6)[1:, ::2]
    x = t.utils.dlpack.from_dlpack(a)
    b = np.from_dlpack(x)
    assert np.shares_memory(a, b)
    assert a.strides == b.strides
    x.add_(2)
    np.testing.assert_array_equal(a, b)
    assert x.__dlpack_device__() == torch.from_numpy(a).__dlpack_device__()
    assert t.from_dlpack(x, copy=True).data_ptr() != x.data_ptr()


def test_refuse_grad_and_negative_strides():
    with pytest.raises(BufferError):
        t.ones(2, requires_grad=True).__dlpack__()
    with pytest.raises((RuntimeError, ValueError)):
        t.from_dlpack(np.arange(5)[::-1])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int64", "bool", "complex64", "complex128"])
@pytest.mark.parametrize("shape", [(), (0,), (2, 3)])
def test_dlpack_types(dtype, shape):
    for producer, consumer in ((t, torch), (torch, t)):
        x = producer.ones(shape, dtype=getattr(producer, dtype))
        y = consumer.from_dlpack(x)
        assert tuple(y.shape) == tuple(x.shape)
        assert y.dtype == getattr(consumer, dtype)
        assert y.tolist() == x.tolist()


def test_surviving_view():
    original = np.arange(12, dtype=np.int32)
    ref = weakref.ref(original)
    x = t.from_dlpack(original)
    y = x[::2]
    del x, original
    gc.collect()
    assert ref() is not None
    del y
    gc.collect()
    assert ref() is None
