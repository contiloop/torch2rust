# SPDX-License-Identifier: BSD-3-Clause
import sys

import torch
import torch2rust

def special(module):
    x = module.tensor([float("inf"), -float("inf"), float("nan"), -0.0, 0.0], device="cuda")
    return [op(x).cpu().tolist() for op in (module.exp, module.tanh, module.log, module.sqrt)]


if "--check" in sys.argv:
    assert all(hasattr(m, op) for m in (torch, torch2rust) for op in ("square", "exp", "log", "tanh", "sqrt"))
elif "special" in sys.argv:
    expected, actual = (torch.tensor(special(m)) for m in (torch, torch2rust))
    torch.testing.assert_close(actual, expected, equal_nan=True, atol=1e-4, rtol=1e-4)
    assert torch.equal(actual[expected == 0].signbit(), expected[expected == 0].signbit())
else:
    for dtype in ("bool", "uint8", "int32", "int64", "float16", "bfloat16", "float32"):
        def copy(module):
            x = module.arange(12).reshape(3, 4).to(getattr(module, dtype))
            return x.t().to("cuda").cpu().tolist()
        assert copy(torch) == copy(torch2rust), dtype
        print(dtype, "copy")
    for function in ("square", "exp", "log", "tanh"):
        def compute(module):
            x = module.arange(1, 13, dtype=module.float32, device="cuda").requires_grad_()
            y = getattr(module, function)(x)
            y.sum().backward()
            return y.detach().cpu().tolist(), x.grad.cpu().tolist()
        torch.testing.assert_close(torch.tensor(compute(torch2rust)), torch.tensor(compute(torch)), rtol=1e-4, atol=1e-4)
        print(function, "and gradient")
