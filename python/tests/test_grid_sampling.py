# SPDX-License-Identifier: BSD-3-Clause
"""Compare coordinate generation, resampling and their derivatives with PyTorch CPU."""
import pytest
import torch
import torch2rust


def compare(ref, actual, device):
    assert actual.device.type == device and str(actual.dtype) == str(ref.dtype)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=ref.dtype), ref, equal_nan=True)


def affine(lib, device, rank, align):
    theta = lib.arange(2 * rank * (rank + 1), dtype=lib.float32, device=device)
    theta = (theta.reshape(2, rank, rank + 1) / 7).requires_grad_()
    y = lib.nn.functional.affine_grid(theta, [2, 3, *(2, 3, 5)[-rank:]], align_corners=align)
    (y * y).sum().backward()
    return y, theta.grad


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("align", [True, False])
def test_affine_grid(device, rank, align):
    if device == "mps" and not torch2rust.mps.is_available():
        pytest.skip("Metal unavailable")
    for ref, actual in zip(affine(torch, "cpu", rank, align), affine(torch2rust, device, rank, align), strict=True):
        compare(ref, actual, device)


@pytest.mark.parametrize("size", [[1, 2, 4], [1, 2, 0, 4], [1, 2, 3, 4, 5]])
def test_affine_errors(size):
    with pytest.raises((ValueError, NotImplementedError)) as exc:
        torch.nn.functional.affine_grid(torch.ones(1, 2, 3), size, align_corners=False)
    with pytest.raises(type(exc.value)):
        torch2rust.nn.functional.affine_grid(torch2rust.ones(1, 2, 3), size, align_corners=False)
