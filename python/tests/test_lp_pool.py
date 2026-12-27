# SPDX-License-Identifier: BSD-3-Clause
"""Power-average pooling in torch.nn and torch.nn.functional."""
import pytest
import torch
import torch2rust


def run(lib, device, rank, power, module):
    size = (1, 2, *([5] * rank))
    values = [(i % 13 + 1) / 16 for i in range(torch.Size(size).numel())]
    values[:2] = [0, 0]
    if power == 2:
        values[3::4] = [-v for v in values[3::4]]
    x = lib.tensor(values, device=device, dtype=lib.float32).reshape(size).requires_grad_()
    kernel = 2 if rank == 1 else (3, *([2] * (rank - 1)))
    opts = dict(norm_type=power, kernel_size=kernel, stride=2, ceil_mode=True)
    if module:
        layer = getattr(lib.nn, f"LPPool{rank}d")(**opts)
        y = layer(x)
        description = repr(layer)
    else:
        y = getattr(lib.nn.functional, f"lp_pool{rank}d")(x, **opts)
        description = None
    y.sum().backward()
    return description, y, x.grad


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("power", [2, 1.5])
@pytest.mark.parametrize("module", [False, True])
def test_lp_pool(device, rank, power, module):
    if device == "mps" and not torch2rust.mps.is_available():
        pytest.skip("Metal unavailable")
    expected = run(torch, "cpu", rank, power, module)
    actual = run(torch2rust, device, rank, power, module)
    assert actual[0] == expected[0]
    for ref, result in zip(expected[1:], actual[1:], strict=True):
        assert result.device.type == device and str(result.dtype) == str(ref.dtype)
        torch.testing.assert_close(torch.tensor(result.tolist(), dtype=ref.dtype), ref, equal_nan=True)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_lp_default_stride(rank):
    def call(lib):
        x = lib.ones([2] + [4] * rank)
        layer = getattr(lib.nn, f"LPPool{rank}d")(2.0, 2)
        return repr(layer), layer(x).tolist()

    assert call(torch) == call(torch2rust)


@pytest.mark.parametrize("rank,p,k", [(1, 2, (2,)), (2, 0, 2), (3, 2, 8)])
def test_lp_errors(rank, p, k):
    def call(lib):
        return getattr(lib.nn, f"LPPool{rank}d")(p, k)(lib.ones([2] + [4] * rank))
    with pytest.raises((TypeError, ZeroDivisionError, RuntimeError)) as exc:
        call(torch)
    with pytest.raises(type(exc.value)):
        call(torch2rust)


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("power", [2, 2.0])
def test_lp_functional_integer_input(rank, power):
    # Only the layer converts norm_type to float before taking the power.
    def call(lib):
        x = lib.arange(4 ** rank).reshape([1] + [4] * rank)
        return getattr(lib.nn.functional, f"lp_pool{rank}d")(x, power, 2)
    ref, actual = call(torch), call(torch2rust)
    assert str(ref.dtype) == str(actual.dtype)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=ref.dtype), ref)
