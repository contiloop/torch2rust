# SPDX-License-Identifier: BSD-3-Clause
"""Complex derivatives for real losses on the Mac GPU."""
import pytest
import torch
import torch2rust


@pytest.mark.parametrize("dtype", ["complex32", "complex64"])
@pytest.mark.parametrize("op", "mul div exp log sin cos sqrt abs angle sgn mm real imag conj sum mean prod conv1d conv2d".split())
def test_gradient(dtype, op):
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")

    def run(m):
        x = m.tensor([[1+2j, 3-4j], [-5j, 6+7j]], dtype=getattr(m, dtype),
                     device="mps", requires_grad=True)
        if op == "conv1d":
            y = m.nn.functional.conv1d(x.view(1, 1, 4), x.view(1, 1, 4))
        elif op == "conv2d":
            y = m.nn.functional.conv2d(x.view(1, 1, 2, 2), x.view(1, 1, 2, 2))
        else:
            y = getattr(m, op)(x, x) if op in ("mul", "div", "mm") else getattr(m, op)(x)
        y.backward(m.ones_like(y))
        return x.grad.cpu()

    expected = run(torch)
    actual = run(torch2rust)
    rtol, atol = (1e-3, 1e-5) if dtype == "complex32" else (1e-4, 1e-4)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=expected.dtype), expected,
                               rtol=rtol, atol=atol)
