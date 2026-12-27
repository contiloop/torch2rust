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
