# SPDX-License-Identifier: BSD-3-Clause
"""Reduction outputs whose tuple length or permitted indices depend on the call."""

import itertools

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("name", ["unique", "unique_consecutive"])
def test_unique_returns(device, name):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    for dim, inv, counts in itertools.product([None, 0, -1], [False, True], [False, True]):
        def run(m):
            x = m.tensor([[3, 3, 2], [1, 1, 0], [3, 3, 2]], device=device)
            kw = dict(dim=dim, return_inverse=inv, return_counts=counts)
            for result in (getattr(m, name)(x, **kw), getattr(x, name)(**kw)):
                parts = result if isinstance(result, tuple) else (result,)
                yield [(str(t.dtype), t.cpu().tolist()) for t in parts]

        assert list(run(torch2rust)) == list(run(torch))


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_order_special_values(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    data = [float("nan"), -0.0, 0.0, float("-inf"), 3.0, 3.0, float("inf"), float("nan")]
    x = torch2rust.tensor(data, device=device)
    ref = torch.tensor(data)
    for descending in (False, True):
        expected = ref.argsort(stable=True, descending=descending)
        actual = x.argsort(stable=True, descending=descending)
        assert actual.dtype == torch2rust.int64
        assert actual.cpu().tolist() == expected.tolist()
    for name in ("cummax", "cummin"):
        assert getattr(x, name)(0).indices.cpu().tolist() == getattr(ref, name)(0).indices.tolist()
    for name in ("nansum", "nanmean", "nanmedian"):
        actual = getattr(x, name)().item()
        torch.testing.assert_close(torch.tensor(actual), getattr(ref, name)(), equal_nan=True)


@pytest.mark.parametrize("name", ["unique", "unique_consecutive"])
def test_unique_backward(name):
    def backward(m):
        x = m.tensor([1.0, 1.0, 2.0], requires_grad=True)
        getattr(x, name)().sum().backward()

    with pytest.raises(NotImplementedError) as expected:
        backward(torch)
    with pytest.raises(type(expected.value)) as actual:
        backward(torch2rust)
    assert str(actual.value) == str(expected.value)
