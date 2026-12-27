# SPDX-License-Identifier: BSD-3-Clause
"""Public shuffle layers and time-major convolution on real devices."""

import pytest
import torch
import torch2rust

from compare import to_torch


@pytest.fixture(params=["cpu", "mps", "cuda"])
def device(request):
    name = request.param
    if name != "cpu" and not all(getattr(m, name).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{name} unavailable")
    return name


def shuffle(m, device, cls, op, shape):
    layer = getattr(m.nn, cls)(2)
    assert getattr(m.nn.modules, cls) is type(layer)
    assert getattr(m.nn.functional, op) is getattr(m, op)
    x = m.arange(192, device=device, dtype=m.float32).reshape(shape).requires_grad_()
    if op == "channel_shuffle" and device == "mps":
        with pytest.raises(NotImplementedError):
            layer(x)
        return repr(layer), ()
    y = layer(x)
    y.square().sum().backward()
    return repr(layer), (to_torch(y), to_torch(x.grad))


@pytest.mark.parametrize("cls,op,shape", [
    ("PixelShuffle", "pixel_shuffle", (2, 8, 3, 4)),
    ("PixelUnshuffle", "pixel_unshuffle", (2, 2, 6, 8)),
    ("ChannelShuffle", "channel_shuffle", (2, 6, 4, 4)),
])
def test_shuffles(device, cls, op, shape):
    expected, actual = [shuffle(m, device, cls, op, shape) for m in (torch, torch2rust)]
    assert actual[0] == expected[0]
    torch.testing.assert_close(actual[1], expected[1])


def tbc(m, device, pad):
    assert m.nn.functional.conv_tbc is m.conv_tbc

    def data(n, shape):
        return (m.arange(n, device=device, dtype=m.float32).reshape(shape) / 16).requires_grad_()

    x, w, b = data(36, (6, 2, 3)), data(36, (3, 3, 4)), data(4, (4,))
    y = m.nn.functional.conv_tbc(x, w, b, pad)
    y.square().sum().backward()
    return tuple(to_torch(t) for t in (y, x.grad, w.grad, b.grad))


@pytest.mark.parametrize("pad", [-1, 0, 1, 3])
def test_conv_tbc(device, pad):
    torch.testing.assert_close(tbc(torch2rust, device, pad), tbc(torch, device, pad))


def test_native_channel_shuffle(device):
    for m in (torch, torch2rust):
        x = m.ones(2, 6, 3, device=device, requires_grad=True)
        assert m.nn.functional.native_channel_shuffle is m.native_channel_shuffle
        y = m.native_channel_shuffle(x, 2)
        if device == "cpu":
            with pytest.raises(RuntimeError, match="native_channel_shuffle"):
                y.sum().backward()
        else:
            y.sum().backward()
            torch.testing.assert_close(to_torch(x.grad), torch.ones_like(to_torch(x)))


def errors(m):
    x = m.ones(2, 6, 3, 4)
    for fn in [lambda: m.nn.PixelShuffle(2)(x), lambda: m.nn.PixelUnshuffle(2)(x),
               lambda: m.nn.ChannelShuffle(4)(x), lambda: m.pixel_shuffle(x, 0),
               lambda: m.channel_shuffle(x, -1), lambda: m.pixel_unshuffle(x, 0),
               lambda: m.conv_tbc(x, x, x), lambda: m.pixel_shuffle(x, 2**32)]:
        with pytest.raises((RuntimeError, ValueError)) as err:
            fn()
        yield err.type, str(err.value)


def test_errors():
    assert list(errors(torch2rust)) == list(errors(torch))


@pytest.mark.parametrize("name", ["pixel_shuffle", "pixel_unshuffle", "channel_shuffle"])
def test_shuffle_storage_and_layout(name):
    def run(m):
        x = m.arange(128, dtype=m.float32).reshape(2, 4, 4, 4)
        x = x.contiguous(memory_format=m.channels_last)
        y = getattr(m, name)(x, 2)
        identity = getattr(m, name)(x, 1)
        identity.zero_()
        return (tuple(y.stride()), tuple(identity.stride())), (to_torch(y), to_torch(x))

    expected, actual = run(torch), run(torch2rust)
    assert actual[0] == expected[0]
    torch.testing.assert_close(actual[1], expected[1])


def test_conv_tbc_noncontiguous_input():
    for m in (torch, torch2rust):
        x = m.ones(2, 5, 3).transpose(0, 1)
        with pytest.raises(RuntimeError):
            m.conv_tbc(x, m.ones(3, 3, 4), m.ones(4))
