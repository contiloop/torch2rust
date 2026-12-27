# SPDX-License-Identifier: BSD-3-Clause
"""Indexed pooling and partial inversion against PyTorch CPU."""
import pytest
import torch
import torch2rust


def compare(expected, actual, device):
    assert actual.device.type == device
    assert str(actual.dtype) == str(expected.dtype)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=expected.dtype), expected, equal_nan=True)


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("duplicate", [False, True])
def test_unpool(rank, duplicate, device):
    if device == "mps" and not torch2rust.mps.is_available():
        pytest.skip("Metal unavailable")

    def run(lib, dev):
        shape = (1, 2, *([2] * rank))
        x = lib.ones(shape, device=dev).requires_grad_()
        # Identical sources make either legal writer observable as the same value.
        indices = lib.zeros(shape, dtype=lib.int64, device=dev)
        if not duplicate:
            indices = lib.arange(2 ** rank, device=dev).reshape(1, 1, *shape[2:]).expand(shape)
        layer = getattr(lib.nn, f"MaxUnpool{rank}d")(2)
        y = layer(x, indices, output_size=(1, 2, *([5] * rank)))
        weights = lib.arange(y.numel(), device=dev).reshape(y.shape).to(y.dtype) + 1
        (y * weights).sum().backward()
        return repr(layer), y, x.grad

    expected = run(torch, "cpu")
    actual = run(torch2rust, device)
    assert expected[0] == actual[0]
    for ref, value in zip(expected[1:], actual[1:], strict=True):
        compare(ref, value, device)


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("error", ["size", "rank", "index", "dtype", "shape"])
def test_unpool_errors(rank, error):
    def call(lib):
        shape = (1, 2, *([2] * rank))
        x = lib.ones(shape)
        idx = lib.full(shape, 1000 if error == "index" else 0,
                       dtype=lib.int32 if error == "dtype" else lib.int64)
        size = {"size": [6] * rank, "rank": [4] * (rank + 1)}.get(error)
        return getattr(lib.nn.functional, f"max_unpool{rank}d")(
            x, idx[0] if error == "shape" else idx, 2, output_size=size)

    with pytest.raises((ValueError, RuntimeError, IndexError)) as exc:
        call(torch)
    with pytest.raises(type(exc.value)):
        call(torch2rust)


def fractional(lib, device, rank, dtype, ratio):
    shape = (2, 2, *([7] * rank))
    x = lib.tensor([(j * 17 % 101) - 50 for j in range(torch.Size(shape).numel())],
                   dtype=getattr(lib, dtype), device=device).reshape(shape).requires_grad_()
    samples = lib.tensor([0.125, 0.875, 0.375, 0.625] * rank,
                         dtype=x.dtype, device=device).reshape(2, 2, rank)
    opts = {"output_ratio": 0.5} if ratio else {"output_size": (1, *([4] * (rank - 1)))}
    layer = getattr(lib.nn, f"FractionalMaxPool{rank}d")(
        2, **opts, return_indices=True, _random_samples=samples)
    y, indices = layer(x)
    assert list(layer.state_dict()) == ["_random_samples"]
    weights = lib.arange(y.numel(), device=device).reshape(y.shape).to(y.dtype) + 1
    (y * weights).sum().backward()
    return y, indices, x.grad


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("ratio", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_fractional(rank, ratio, dtype, device):
    if device == "mps" and (dtype == "float64" or not torch2rust.mps.is_available()):
        pytest.skip("Metal device or dtype unavailable")
    refs = fractional(torch, "cpu", rank, dtype, ratio)
    values = fractional(torch2rust, device, rank, dtype, ratio)
    for expected, actual in zip(refs, values, strict=True):
        compare(expected, actual, device)


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("opts", [{}, {"output_ratio": 1.0}, {"output_ratio": 0.5, "output_size": 2}])
def test_fractional_options(rank, opts):
    for lib in (torch, torch2rust):
        with pytest.raises(ValueError):
            getattr(lib.nn, f"FractionalMaxPool{rank}d")(2, **opts)


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("invalid", ["channel", "dtype", "size", "rank"])
def test_fractional_shapes(rank, invalid):
    def call(lib):
        x = lib.ones(2, *([6] * rank))
        samples = lib.zeros(1, 1 if invalid == "channel" else 2, rank,
                            dtype=lib.float64 if invalid == "dtype" else lib.float32)
        f = getattr(lib.nn.functional, f"fractional_max_pool{rank}d_with_indices")
        return f(x, 2, output_size=8 if invalid == "size" else 3,
                 _random_samples=samples[0] if invalid == "rank" else samples)
    with pytest.raises(RuntimeError) as exc:
        call(torch)
    with pytest.raises(type(exc.value)):
        call(torch2rust)


@pytest.mark.parametrize("rank", [2, 3])
def test_fractional_generated_samples(rank):
    # A single window always ends at the far boundary, for every random draw.
    def call(lib):
        x = lib.arange(6 ** rank, dtype=lib.float32).reshape(1, *([6] * rank))
        return getattr(lib.nn.functional, f"fractional_max_pool{rank}d_with_indices")(
            x, 2, output_size=1)
    for expected, actual in zip(call(torch), call(torch2rust), strict=True):
        compare(expected, actual, "cpu")


def test_fractional_2d_functional_scalar_ratio():
    # The layer expands the scalar. The functional API asks for its length first.
    with pytest.raises(TypeError) as exc:
        torch.nn.functional.fractional_max_pool2d(torch.ones(1, 6, 6), 2, output_ratio=0.5)
    with pytest.raises(type(exc.value)):
        torch2rust.nn.functional.fractional_max_pool2d(torch2rust.ones(1, 6, 6), 2, output_ratio=0.5)
