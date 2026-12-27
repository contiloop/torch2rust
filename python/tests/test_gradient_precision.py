# SPDX-License-Identifier: BSD-3-Clause
"""Check rounding in the reduced-precision gradients used by the GPU comparisons."""

from fractions import Fraction

import pytest
import torch
import torch2rust
from opinfo import arguments
from suites import aten_ops, autograd_ops


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tanh_gradient_uses_the_saved_output(device, dtype):
    if device != "cpu" and not all(getattr(m, device).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{device} unavailable")

    # The first backward pass in the unary suite has a strided input and a different
    # upstream weight for each output. The derivative uses the saved, rounded tanh.
    x = aten_ops.pattern(6, dtype).as_strided((2, 3, 1, 1), (1, 2, 1, 1))
    weight = autograd_ops.weight(x, 19)
    original = x.to(device).requires_grad_()
    upstream = weight.to(device)
    (leaf, grad), _ = arguments((original, upstream), {})
    result = original.tanh()
    result.backward(upstream)
    saved = result.detach().cpu()
    wide = weight.double() * (1 - saved.double().square())
    expected = wide.to(dtype)

    # BinaryMiscBackwardOpsKernels.cu multiplies and subtracts in scalar_t.
    # Show with exact fractions that rounding after each operation loses precision.
    staged = weight * (1 - saved.square())
    errors = []
    values = (weight, saved, wide, expected, staged, original.grad.cpu())
    for g, y, full, once, steps, actual in zip(*(t.flatten().tolist() for t in values), strict=True):
        exact = Fraction(g) * (1 - Fraction(y) ** 2)
        assert Fraction(full) == exact
        rounded_error = abs(Fraction(once) - exact)
        assert rounded_error <= abs(Fraction(actual) - exact)
        errors.append(abs(Fraction(steps) - exact) - rounded_error)
    assert min(errors) >= 0 and max(errors) > 0

    output = leaf.tanh()
    assert output.cpu().tolist() == saved.tolist()
    output.backward(grad)
    assert leaf.grad.cpu().tolist() == expected.tolist()
