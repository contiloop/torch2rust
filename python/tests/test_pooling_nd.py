# SPDX-License-Identifier: BSD-3-Clause
"""Compare native CPU and Metal pooling with PyTorch 2.12.1 CPU."""
import pytest
import torch
import torch2rust


def run(lib, device, dtype, layer, shape, args, kwargs):
    values = [(i * 7 % 11) - 5 for i in range(torch.Size(shape).numel())]
    values[1:5] = [8, 8, 3, 2]
    x = lib.tensor(values, dtype=getattr(lib, dtype), device=device).reshape(shape).requires_grad_()
    result = getattr(lib.nn, layer)(*args, **kwargs)(x)
    y, indices = result if isinstance(result, tuple) else (result, None)
    weights = lib.arange(y.numel(), device=device).to(y.dtype).reshape(y.shape)
    (y * weights).sum().backward()
    return y, indices, x.grad


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
@pytest.mark.parametrize("layer,shape,args,kwargs", [
    ("MaxPool1d", (2, 3, 9), (3, 2, 1), dict(return_indices=True, ceil_mode=True)),
    ("MaxPool1d", (2, 9), (2,), dict(dilation=2)),
    ("AvgPool1d", (2, 9), (3, 2, 1), dict(ceil_mode=True, count_include_pad=False)),
])
def test_pooling(device, dtype, layer, shape, args, kwargs):
    if device == "mps" and (dtype == "float64" or not torch2rust.mps.is_available()):
        pytest.skip("Metal device or dtype unavailable")
    expected = run(torch, "cpu", dtype, layer, shape, args, kwargs)
    actual = run(torch2rust, device, dtype, layer, shape, args, kwargs)
    for ref, result in zip(expected, actual, strict=True):
        if ref is None:
            assert result is None
            continue
        assert result.device.type == device and str(result.dtype) == str(ref.dtype)
        assert tuple(result.shape) == tuple(ref.shape)
        torch.testing.assert_close(torch.tensor(result.tolist(), dtype=ref.dtype), ref, equal_nan=True)


@pytest.mark.parametrize("name,shape", [("max_pool1d", (2, 7)), ("max_pool2d", (2, 3, 7))])
def test_with_indices(name, shape):
    def call(lib):
        x = lib.ones(shape)
        return getattr(lib.nn.functional, name + "_with_indices")(x, 2)
    from opinfo import check_values
    check_values(call(torch), call(torch2rust))


@pytest.mark.parametrize("name", ["max_pool1d", "avg_pool1d"])
@pytest.mark.parametrize("args", [(0,), (2, 0), (3, 1, 2), (10,)])
def test_pool_errors(name, args):
    with pytest.raises(RuntimeError) as exc:
        getattr(torch.nn.functional, name)(torch.ones(2, 6), *args)
    with pytest.raises(type(exc.value)):
        getattr(torch2rust.nn.functional, name)(torch2rust.ones(2, 6), *args)
