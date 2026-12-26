# SPDX-License-Identifier: BSD-3-Clause
import sys

import torch
import torch2rust

if "--check" not in sys.argv:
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
