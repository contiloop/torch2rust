# SPDX-License-Identifier: BSD-3-Clause
"""Compare convolution outputs and all first derivatives with PyTorch."""
import math

import pytest
import torch


def run(m, dims, transposed, groups, batched, bias, extra, device="cpu", dtype="float64"):
    spatial = (3, 4, 5)[-dims:]
    kernel = (2, 3, 2)[-dims:]
    stride = (2, 1, 2)[-dims:]
    dilation = (1, 2, 3)[-dims:]
    options = dict(stride=stride, padding=1, dilation=dilation, groups=groups)
    if transposed:
        options["output_padding"] = (1, 1, extra)[-dims:]
    name = ("conv_transpose" if transposed else "conv") + str(dims) + "d"

    def leaf(shape):
        t = m.arange(2 * math.prod(shape), dtype=getattr(m, dtype), device=device).reshape(*shape, 2)
        return (t / 128)[..., 1].requires_grad_()

    x = leaf(((2,) if batched else ()) + (4,) + spatial)
    w = leaf(((4, 6 // groups) if transposed else (6, 4 // groups)) + kernel)
    b = leaf((6,)) if bias else None
    y = getattr(m.nn.functional, name)(x, w, b, **options)
    y.backward(m.arange(y.numel(), dtype=getattr(m, dtype), device=device).reshape(y.shape) / 64)
    return y, x.grad, w.grad, b.grad if bias else None


@pytest.mark.parametrize("dims,transposed", [(1, True), (2, True), (3, True), (3, False)])
@pytest.mark.parametrize("groups,batched,bias,extra", [(1, True, True, 1), (2, False, False, 2)])
def test_convolution(dims, transposed, groups, batched, bias, extra):
    from compare import same
    same(lambda m: run(m, dims, transposed, groups, batched, bias, extra), works=True)


def layer_run(m, name, dims, bias):
    m.manual_seed(481)
    layer = getattr(m.nn, name)(4, 6, 2, stride=2, padding=1, groups=2, bias=bias)
    x = m.ones((2, 4) + (4,) * dims, requires_grad=True)
    y = layer(x)
    result = [repr(layer), layer.transposed, layer.output_padding, list(layer.named_parameters()), y]
    if layer.transposed:
        result.extend([layer(x, [7] * dims), layer(x, output_size=[2, 6] + [7] * dims)])
    return result


@pytest.mark.parametrize("name,dims", [("Conv3d", 3), ("ConvTranspose1d", 1),
                                      ("ConvTranspose2d", 2), ("ConvTranspose3d", 3)])
@pytest.mark.parametrize("bias", [False, True])
def test_layer(name, dims, bias):
    from compare import same
    from compare import to_torch
    expected, actual = same(lambda m: layer_run(m, name, dims, bias), works=True)
    for (_, ref), (_, got) in zip(expected[3], actual[3], strict=True):
        assert torch.equal(ref, to_torch(got))


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_invalid_output_size(dims):
    from compare import same
    def run_invalid(m):
        layer = getattr(m.nn, f"ConvTranspose{dims}d")(2, 3, 2, stride=2)
        return layer(m.ones((2,) + (4,) * dims), output_size=[10] * dims)
    same(run_invalid)


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_integer_transpose(dims):
    from compare import same
    def apply(m):
        x = m.arange(2 * 3 ** dims).reshape((1, 2) + (3,) * dims)
        w = m.arange(4 * 2 ** dims).reshape((2, 2) + (2,) * dims)
        return getattr(m, f"conv_transpose{dims}d")(x, w, stride=2, output_padding=1)
    same(apply, works=True)


def test_transpose_channels_last():
    from compare import same
    def apply(m):
        x = m.ones((2, 4, 3, 5)).contiguous(memory_format=m.channels_last).requires_grad_()
        w = m.ones((4, 3, 2, 2), requires_grad=True)
        y = m.conv_transpose2d(x, w, groups=2)
        y.sum().backward()
        return y, x.grad, w.grad
    same(apply, works=True)


@pytest.mark.parametrize("dims,transposed", [(1, True), (2, True), (3, True), (3, False)])
def test_mps_convolution(dims, transposed):
    import torch2rust
    from compare import to_torch

    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")
    # PyTorch's MPS convolution backward can abort the process. Use the CPU reference.
    args = (dims, transposed, 2, True, True, 1)
    expected = run(torch, *args, dtype="float32")
    actual = run(torch2rust, *args, device="mps", dtype="float32")
    for ref, got in zip(expected, actual, strict=True):
        assert got.device.type == "mps"
        torch.testing.assert_close(to_torch(got), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_invalid_output_padding(dims):
    from compare import same

    def apply(m):
        x = m.ones((1, 2) + (3,) * dims)
        w = m.ones((2, 2) + (2,) * dims)
        return getattr(m, f"conv_transpose{dims}d")(x, w, stride=2, dilation=2, output_padding=2)

    same(apply)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("dilation", [(1, 2, 1), (1, 1, 1)])
def test_volume_bias_gradient(dtype, dilation):
    """Five images distinguish sequential bias accumulation from a single reduction."""
    from compare import same

    def apply(m):
        kind = getattr(m, dtype)
        x = m.ones((5, 4, 4, 4, 4), dtype=kind)
        w = m.ones((6, 2, 2, 2, 2), dtype=kind)
        b = m.ones(6, dtype=kind, requires_grad=True)
        y = m.conv3d(x, w, b, (2, 1, 1), (1, 0, 1), dilation, 2)
        values = ((torch.arange(y.numel()) * 37 + 11) % 19 - 9).double() / 4.5
        y.backward(m.tensor(values.tolist(), dtype=kind).reshape(y.shape))
        return b.grad

    same(apply, works=True, tolerance=(0, 0))
