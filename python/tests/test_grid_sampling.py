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


def sample(lib, device, rank, mode, padding, align, dtype="float32"):
    typ = getattr(lib, dtype)
    x = lib.arange(2 * 4 ** rank, device=device, dtype=typ).reshape(1, 2, *([4] * rank))
    x = (x / 16).requires_grad_()
    coords = [-1.25, -0.75, 0.125, 0.625, 1.125, 2.25, -2.375, 0.25, 0.875, -0.125, 0.375, 0.75]
    grid = lib.tensor(coords[:4 * rank], device=device, dtype=typ).reshape(
        1, *([1] * (rank - 2)), 2, 2, rank).requires_grad_()
    y = lib.nn.functional.grid_sample(x, grid, mode, padding, align)
    weights = lib.arange(y.numel(), device=device, dtype=typ).reshape(y.shape) - 2
    (y * weights).sum().backward()
    return y, x.grad, grid.grad


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("rank,mode", [(2, "nearest"), (2, "bilinear"), (2, "bicubic"),
                                       (3, "nearest"), (3, "bilinear")])
@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align", [True, False])
def test_grid_sample(device, rank, mode, padding, align):
    if device == "mps" and not torch2rust.mps.is_available():
        pytest.skip("Metal unavailable")
    expected = sample(torch, "cpu", rank, mode, padding, align)
    values = sample(torch2rust, device, rank, mode, padding, align)
    for ref, actual in zip(expected, values, strict=True):
        compare(ref, actual, device)


@pytest.mark.parametrize("opts,shape", [
    ({"mode": "linear"}, (1, 2, 3, 2)), ({"padding_mode": "edge"}, (1, 2, 3, 2)),
    ({}, (1, 2, 3, 3)), ({}, (2, 2, 3, 2)), ({}, (1, 2, 2)),
])
def test_grid_errors(opts, shape):
    def run(lib):
        return lib.nn.functional.grid_sample(lib.ones(1, 2, 3, 4), lib.ones(shape),
                                             align_corners=False, **opts)
    with pytest.raises((ValueError, RuntimeError)) as exc:
        run(torch)
    with pytest.raises(type(exc.value)):
        run(torch2rust)


def second_derivatives(lib, rank, mode, padding):
    shape = (1, 2, *([3] * rank))
    x = lib.arange(torch.Size(shape).numel(), dtype=lib.float64).reshape(shape)
    x = (x.square() / 64).requires_grad_()
    coords = [-0.375, 0.25, 1.375, -1.125, 0.625, 0.125]
    grid = lib.tensor(coords[:2 * rank], dtype=lib.float64).reshape(
        1, *([1] * (rank - 1)), 2, rank).requires_grad_()
    y = lib.nn.functional.grid_sample(x, grid, mode, padding, False)
    g = lib.arange(y.numel(), dtype=lib.float64).reshape(y.shape).requires_grad_()
    dx, dg = lib.autograd.grad(y, (x, grid), g, create_graph=True)
    return lib.autograd.grad(dx.square().sum() + dg.square().sum(), (g, x, grid))


@pytest.mark.parametrize("rank,mode", [(2, "bilinear"), (2, "bicubic"), (3, "bilinear")])
@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
def test_grid_double_backward(rank, mode, padding):
    expected = second_derivatives(torch, rank, mode, padding)
    values = second_derivatives(torch2rust, rank, mode, padding)
    for ref, actual in zip(expected, values, strict=True):
        compare(ref, actual, "cpu")


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float64"])
@pytest.mark.parametrize("rank", [2, 3])
def test_grid_dtypes(device, dtype, rank):
    if device == "mps" and (dtype == "float64" or not torch2rust.mps.is_available()):
        pytest.skip("Metal device or dtype unavailable")
    args = rank, "bilinear", "zeros", False, dtype
    for ref, actual in zip(sample(torch, "cpu", *args), sample(torch2rust, device, *args), strict=True):
        compare(ref, actual, device)


def test_grid_mode_tables():
    for key in ("GRID_SAMPLE_INTERPOLATION_MODES", "GRID_SAMPLE_PADDING_MODES"):
        assert getattr(torch.nn.functional, key) == getattr(torch2rust.nn.functional, key)


@pytest.mark.parametrize("rank", [2, 3])
def test_outside_grid_does_not_read_first_pixel(rank):
    def run(lib):
        x = lib.full([1, 2] + [3] * rank, float("nan"))
        grid = lib.full([1] + [1] * rank + [rank], -4.0)
        return lib.nn.functional.grid_sample(x, grid, align_corners=False)
    compare(run(torch), run(torch2rust), "cpu")


@pytest.mark.parametrize("rank", [2, 3])
def test_strided_grid_and_input(rank):
    def run(lib):
        shape = (1, 2, *([4] * rank))
        x = lib.arange(torch.Size(shape).numel(), dtype=lib.float64).reshape(shape).transpose(-1, -2)
        grid = lib.arange(4 * rank, dtype=lib.float64).reshape(1, *([1] * (rank - 2)), rank, 2, 2)
        grid = (grid / 5 - 1).transpose(-3, -1)
        return lib.nn.functional.grid_sample(x, grid, padding_mode="reflection", align_corners=True)
    compare(run(torch), run(torch2rust), "cpu")


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("name", ["grid_sampler", "grid_sampler_3d"])
def test_overlapping_volume_gradients(dtype, name):
    """Several output positions contribute to the same input voxel."""
    def run(lib):
        typ = getattr(lib, dtype)
        x = lib.arange(128, dtype=typ).reshape(1, 2, 4, 4, 4).requires_grad_()
        grid = lib.tensor([-0.375, 0.125, 0.625, -0.875] * 6, dtype=typ).reshape(1, 2, 2, 2, 3)
        grid.requires_grad_()
        y = getattr(lib, name)(x, grid, 0, 0, False)
        weights = [((i * 37 + 11) % 19 - 9) / 4.5 for i in range(y.numel())]
        y.backward(lib.tensor(weights, dtype=typ).reshape(y.shape))
        return x.grad, grid.grad

    for ref, value in zip(run(torch), run(torch2rust), strict=True):
        compare(ref, value, "cpu")
