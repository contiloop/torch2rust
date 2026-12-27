# SPDX-License-Identifier: BSD-3-Clause
"""Options outside the interpolation OpInfo samples, including gradients and invalid combinations."""

import pytest
import torch
import torch2rust

from opinfo import arguments, check_values


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("mode,rank", [
    ("nearest", 1), ("nearest-exact", 3), ("linear", 1), ("bilinear", 2),
    ("bicubic", 2), ("trilinear", 3), ("area", 2), ("lanczos", 2),
])
def test_interpolate(mode, rank, device):
    if device == "mps" and not all(lib.mps.is_available() for lib in (torch, torch2rust)):
        pytest.skip("MPS unavailable")
    x = torch.arange(2 * 6**rank, dtype=torch.float32, device=device).reshape(1, 2, *([6] * rank))
    x = (x / x.numel()).requires_grad_()
    (y,), _ = arguments((x,), {})
    options = {"mode": mode, "scale_factor": (0.5, 1.5, 2.0)[:rank]}
    if mode in ("bilinear", "bicubic", "lanczos"):
        options["antialias"] = True
    if mode == "area":
        options["scale_factor"] = 0.5
    if mode == "lanczos" and device == "mps":
        for lib, tensor in [(torch, x), (torch2rust, y)]:
            with pytest.raises(NotImplementedError):
                lib.nn.functional.interpolate(tensor, **options)
        return
    expected = torch.nn.functional.interpolate(x, **options)
    actual = torch2rust.nn.functional.interpolate(y, **options)
    check_values(expected, actual)
    if device == "mps" and options.get("antialias"):
        # PyTorch 2.12.1 has the MPS forward kernel only. The gpu_ops suite
        # checks our native backward kernel against PyTorch's CPU gradient.
        with pytest.raises(NotImplementedError):
            expected.sum().backward()
        actual.sum().backward()
        assert y.grad.device == y.device and y.grad.shape == y.shape
        return
    expected.sum().backward()
    actual.sum().backward()
    check_values(x.grad, y.grad)


@pytest.mark.parametrize("options", [
    {}, {"mode": "unknown"}, {"mode": "unknown", "size": 4, "antialias": True}, {"size": 2, "scale_factor": 2}, {"size": (2,)}, {"scale_factor": [2, 3, 4]},
    {"size": (2, 2.5)}, {"size": 3, "recompute_scale_factor": True},
    {"size": 3, "mode": "unknown"}, {"size": 3, "mode": "linear"},
    {"size": 3, "mode": "trilinear"}, {"size": 3, "mode": "lanczos"},
    {"size": 3, "mode": "lanczos", "align_corners": True, "antialias": True},
    *({"size": 3, "mode": mode, key: True}
      for mode in ("nearest", "nearest-exact", "area") for key in ("align_corners", "antialias")),
    {"size": 0}, {"scale_factor": -0.5},
])
def test_interpolate_errors(options):
    with pytest.raises(Exception) as expected:
        torch.nn.functional.interpolate(torch.ones(1, 2, 3, 4), **options)
    with pytest.raises(type(expected.value)):
        torch2rust.nn.functional.interpolate(torch2rust.ones(1, 2, 3, 4), **options)


@pytest.mark.parametrize("name,options", [
    ("Upsample", {"mode": "bilinear", "scale_factor": (1.5, 0.75), "recompute_scale_factor": True}),
    ("UpsamplingNearest2d", {"size": (6, 7)}),
    ("UpsamplingBilinear2d", {"scale_factor": 2}),
])
def test_upsample_layers(name, options):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    (y,), _ = arguments((x,), {})
    reference = getattr(torch.nn, name)(**options)
    layer = getattr(torch2rust.nn, name)(**options)
    assert repr(reference) == repr(layer)
    check_values(reference(x), layer(y))

@pytest.mark.parametrize("shape,size", [
    ((1, 2, 4), 3), ((1, 2, 4, 4), (3, 5)), ((1, 2, 4, 4), 5), ((1, 2, 4, 4, 4), 2),
])
def test_area_mps_errors(shape, size):
    if not all(lib.mps.is_available() for lib in (torch, torch2rust)):
        pytest.skip("MPS unavailable")
    with pytest.raises(Exception) as expected:
        torch.nn.functional.interpolate(torch.ones(shape, device="mps"), size=size, mode="area")
    with pytest.raises(type(expected.value)):
        torch2rust.nn.functional.interpolate(torch2rust.ones(shape, device="mps"), size=size, mode="area")


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_interpolation_opinfo(device):
    from opinfo import compare_samples, select

    if device == "mps" and not all(lib.mps.is_available() for lib in (torch, torch2rust)):
        pytest.skip("MPS unavailable")
    for op in select(["nn.functional.interpolate"]):
        if device == "mps" and op.full_name.endswith(".area"):
            # PyTorch declares area on MPS but rejects many of its own positive samples.
            for sample in op.sample_inputs(device, torch.float32):
                args = (sample.input, *sample.args)
                copied, options = arguments(args, sample.kwargs)
                try:
                    expected = op.op(*args, **sample.kwargs)
                except (RuntimeError, NotImplementedError) as exc:
                    with pytest.raises(type(exc)):
                        torch2rust.nn.functional.interpolate(*copied, **options)
                else:
                    check_values(expected, torch2rust.nn.functional.interpolate(*copied, **options))
        else:
            values, _ = compare_samples(op, device, "all" if device == "cpu" else "float32")
            assert values > 0


@pytest.mark.parametrize("mode,shape,size,position", [
    ("bicubic", (2, 4, 9, 11), (16, 7), (4, 8)),
    ("trilinear", (1, 3, 4, 5, 6), (7, 3, 9), (0, 0, 4)),
])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_mps_gradient_against_exact_weights(mode, shape, size, position, dtype):
    """Use rational weights to diagnose two gpu_ops differences without changing its comparison."""
    from fractions import Fraction
    from itertools import product
    from math import floor, prod

    if not all(lib.mps.is_available() for lib in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def coefficient(n, m, output, target):
        x = Fraction((2 * output + 1) * n - m, 2 * m)
        left = floor(x)
        weights = Fraction()
        for index in range(left - 1, left + 3):
            if min(max(index, 0), n - 1) != target:
                continue
            d = abs(x - index)
            if mode == "trilinear":
                weights += max(0, 1 - d)
            elif d <= 1:
                weights += ((5 * d - 9) * d * d + 4) / 4
            else:
                weights -= 3 * (d - 1) * (d - 2) ** 2 / 4
        return weights

    # The repeating gradient of suites/gpu_ops.py. Round each input to its
    # storage type before converting the binary fraction to an exact rational.
    values = ((torch.arange(prod(shape[:2]) * prod(size)) * 37 + 11) % 1025 - 512) / 256
    grad = values.to(dtype).reshape(*shape[:2], *size)
    exact = sum(
        Fraction(value) * prod(coefficient(*axis) for axis in zip(shape[2:], size, point, position, strict=True))
        for value, point in zip(grad[0, 0].flatten().tolist(), product(*map(range, size)), strict=True)
    )
    reference = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
    torch.nn.functional.interpolate(reference, size, mode=mode, align_corners=False).backward(grad.double())
    location = (0, 0, *position)
    assert reference.grad[location].to(dtype).item() == torch.tensor(float(exact), dtype=dtype).item()
    (x, g), _ = arguments((torch.zeros(shape, dtype=dtype, device="mps", requires_grad=True), grad.to("mps")), {})
    torch2rust.nn.functional.interpolate(x, size, mode=mode, align_corners=False).backward(g)
    assert x.grad[location].item() == reference.grad[location].to(dtype).item()


@pytest.mark.parametrize("mode,rank,aa", [
    ("linear", 1, False), ("bilinear", 2, False), ("bilinear", 2, True),
    ("bicubic", 2, False), ("bicubic", 2, True), ("trilinear", 3, False),
])
def test_byte_mps(mode, rank, aa):
    if not all(lib.mps.is_available() for lib in (torch, torch2rust)):
        pytest.skip("MPS unavailable")
    x = torch.arange(2 * 4**rank, dtype=torch.uint8).reshape(1, 2, *([4] * rank)).to("mps")
    (y,), _ = arguments((x,), {})
    opts = {"size": 3, "mode": mode, "antialias": aa}
    try:
        expected = torch.nn.functional.interpolate(x, **opts)
    except RuntimeError as error:
        with pytest.raises(type(error)):
            torch2rust.nn.functional.interpolate(y, **opts)
    else:
        check_values(expected, torch2rust.nn.functional.interpolate(y, **opts))


@pytest.mark.parametrize("shape,size", [
    ((2, 3, 7), 4), ((2, 3, 7), (1,)), ((2, 3, 4, 5, 6), 2),
    ((2, 3, 4, 5, 6), (None, 3, 2)), ((2, 3, 4, 5, 6), [2, 3, None]),
])
def test_adaptive_average(shape, size):
    from math import prod

    name = f"adaptive_avg_pool{len(shape) - 2}d"
    x = torch.arange(prod(shape), dtype=torch.float32).reshape(shape).requires_grad_()
    (y,), _ = arguments((x,), {})
    expected = getattr(torch.nn.functional, name)(x, size)
    actual = getattr(torch2rust.nn.functional, name)(y, size)
    check_values(expected, actual)
    expected.sum().backward()
    actual.sum().backward()
    check_values(x.grad, y.grad)
