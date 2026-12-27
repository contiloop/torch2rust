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
    ("MaxPool3d", (2, 4, 5, 6), ((2, 3, 2), (1, 2, 2), (0, 1, 1)), dict(return_indices=True, ceil_mode=True)),
    ("MaxPool3d", (1, 2, 4, 5, 6), (2,), dict(dilation=2)),
    ("AvgPool3d", (2, 4, 5, 6), (3, 2, 1), dict(ceil_mode=True, count_include_pad=False)),
    ("AvgPool3d", (1, 2, 4, 5, 6), ((2, 3, 2), 2, 1), dict(divisor_override=7)),
    ("AdaptiveMaxPool1d", (2, 7), (4,), dict(return_indices=True)),
    ("AdaptiveMaxPool2d", (1, 2, 5, 7), ((None, 3),), dict(return_indices=True)),
    ("AdaptiveMaxPool3d", (2, 3, 4, 5), ((2, 3, 2),), dict(return_indices=True)),
    ("AdaptiveAvgPool1d", (2, 7), (4,), {}),
    ("AdaptiveAvgPool3d", (2, 3, 4, 5), ((2, 2, None),), {}),
    ("MaxPool1d", (2, 3, 9), (3, 2, 1), dict(return_indices=True, ceil_mode=True)),
    ("MaxPool1d", (2, 9), (2,), dict(dilation=2)),
    ("AvgPool1d", (2, 9), (3, 2, 1), dict(ceil_mode=True, count_include_pad=False)),
])
def test_pooling(device, dtype, layer, shape, args, kwargs):
    if device == "mps" and (dtype == "float64" or not torch2rust.mps.is_available()):
        pytest.skip("Metal device or dtype unavailable")
    if layer == "AvgPool3d" and dtype in ("float16", "bfloat16"):
        with pytest.raises(NotImplementedError) as exc:
            run(torch, "cpu", dtype, layer, shape, args, kwargs)
        if device == "cpu":
            with pytest.raises(type(exc.value)):
                run(torch2rust, device, dtype, layer, shape, args, kwargs)
            return
        # CPU has no reduced-precision kernel. CUDA uses opmath for the sums.
        expected = tuple(t.to(getattr(torch, dtype)) if t is not None else None
                         for t in run(torch, "cpu", "float32", layer, shape, args, kwargs))
    else:
        expected = run(torch, "cpu", dtype, layer, shape, args, kwargs)
    actual = run(torch2rust, device, dtype, layer, shape, args, kwargs)
    for ref, result in zip(expected, actual, strict=True):
        if ref is None:
            assert result is None
            continue
        assert result.device.type == device and str(result.dtype) == str(ref.dtype)
        assert tuple(result.shape) == tuple(ref.shape)
        torch.testing.assert_close(torch.tensor(result.tolist(), dtype=ref.dtype), ref, equal_nan=True)


@pytest.mark.parametrize("name,shape", [("max_pool1d", (2, 7)), ("max_pool2d", (2, 3, 7)), ("max_pool3d", (2, 4, 3, 7))])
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


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_adaptive_indices_and_errors(rank):
    from opinfo import check_values

    def call(lib, size):
        x = lib.tensor([1., float("nan"), 2., float("nan"), 3., 3.]).reshape(1, *([1] * (rank - 1)), 6)
        return getattr(lib.nn.functional, f"adaptive_max_pool{rank}d_with_indices")(x, size)

    check_values(call(torch, 1), call(torch2rust, 1))
    with pytest.raises(RuntimeError) as exc:
        call(torch, -1)
    with pytest.raises(type(exc.value)):
        call(torch2rust, -1)


@pytest.mark.parametrize("name", [
    "max_pool1d", "max_pool1d_with_indices", "max_pool3d", "avg_pool3d",
    "adaptive_max_pool1d", "adaptive_max_pool2d", "adaptive_max_pool3d",
])
@pytest.mark.parametrize("dtype", ["int32", "int64", "bool"])
def test_pool_integer_dispatch(name, dtype):
    from opinfo import check_values

    def call(lib):
        rank = int(name.split("pool")[1][0])
        x = lib.ones([2] + [4] * rank, dtype=getattr(lib, dtype))
        return getattr(lib.nn.functional, name)(x, 2)

    try:
        expected = call(torch)
    except NotImplementedError as exc:
        with pytest.raises(type(exc)):
            call(torch2rust)
    else:
        check_values(expected, call(torch2rust))


@pytest.mark.parametrize("name,args,kwargs", [
    ("avg_pool3d", (3,), {"divisor_override": 0}),
    ("avg_pool3d", (5, 1, 2), {}),
    ("max_pool3d", (2, 0), {}),
    ("max_pool3d", (2,), {"dilation": 0}),
    ("max_pool3d", (2, 1, 2), {}),
])
def test_volume_errors(name, args, kwargs):
    with pytest.raises(RuntimeError) as exc:
        getattr(torch.nn.functional, name)(torch.ones(2, 4, 4, 4), *args, **kwargs)
    with pytest.raises(type(exc.value)):
        getattr(torch2rust.nn.functional, name)(torch2rust.ones(2, 4, 4, 4), *args, **kwargs)
