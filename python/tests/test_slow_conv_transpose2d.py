# SPDX-License-Identifier: BSD-3-Clause
"""The native 2D transpose can add a batch dimension to the input itself."""

import pytest
import torch
import torch2rust

from compare import from_torch, to_torch
from suites.aten_ops import pattern


def backward(m, layout, by_name, needs_input):
    def data(shape):
        value = pattern(torch.Size(shape).numel(), torch.float32).reshape(shape)
        return value if m is torch else from_torch(value)

    x = data((2, 4, 4))
    if layout == "transposed":
        x = x.transpose(1, 2)
    elif layout == "batched":
        x = x.unsqueeze(0)
    x = x.detach().requires_grad_(needs_input)
    w = data((2, 3, 2, 2)).requires_grad_()
    op = m._C._nn.slow_conv_transpose2d
    args = (x, w, [2, 2], None, [1, 1], [0, 0], [0, 0], [1, 1])
    names = ("input", "weight", "kernel_size", "bias", "stride", "padding", "output_padding", "dilation")
    y = op(**dict(zip(names, args, strict=True))) if by_name else op(*args)
    state = (tuple(x.shape), tuple(y.shape), x._version)
    dy = pattern(y.numel(), torch.float32, 19).reshape(y.shape)
    grad = dy if m is torch else from_torch(dy)
    if layout == "transposed":
        # contiguous() resized a temporary, so the original still has rank 3.
        with pytest.raises(RuntimeError) as error:
            y.backward(grad)
        return state, str(error.value), ()
    y.backward(grad)
    return state, None, (to_torch(w.grad), to_torch(x.grad) if needs_input else None)


@pytest.mark.parametrize("layout", ["contiguous", "transposed", "batched"])
@pytest.mark.parametrize("by_name", [False, True])
@pytest.mark.parametrize("needs_input", [False, True])
def test_slow_conv_transpose2d_saved_shape(layout, by_name, needs_input):
    expected = backward(torch, layout, by_name, needs_input)
    actual = backward(torch2rust, layout, by_name, needs_input)
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2])
