# SPDX-License-Identifier: BSD-3-Clause
"""Complex gradients projected onto pairs of real coordinates."""

import torch
from parity import Case
from torch.autograd import forward_ad


def cases():
    a = torch.tensor([[0.4, 0.8], [1.3, -0.5]], dtype=torch.float64)
    for op in ("_conj", "_neg_view", "_conj_physical", "conj_physical_", "angle", "sgn", "sgn_", "view_as_real", "view_as_complex", "view_as_real_copy", "view_as_complex_copy", "complex", "polar", "_fft_r2c", "_fft_c2c", "_fft_c2r"):
        def apply(x, op=op):
            z = torch.view_as_complex(x)
            if op in ("complex", "polar"):
                z = getattr(torch, op)(x[:, 0], x[:, 1])
            elif op == "_fft_r2c":
                z = torch.ops.aten._fft_r2c(x, [0, 1], 1, True)
            elif op == "_fft_c2c":
                z = torch.ops.aten._fft_c2c(z, [0], 2, False)
            elif op == "_fft_c2r":
                z = torch.ops.aten._fft_c2r(z, [0], 1, 3)
            elif op == "view_as_complex_copy":
                z = torch.view_as_complex_copy(x)
            elif op != "view_as_complex":
                z = getattr(torch.ops.aten, op)(z.clone() if op.endswith("_") else z)
            return torch.view_as_real(z.resolve_conj().resolve_neg()) if z.is_complex() else z

        def run(x, direction, apply=apply, op=op):
            if op == "view_as_complex_copy":
                # PyTorch refuses reverse mode for this complex output but supports forward AD.
                try:
                    apply(x.detach().requires_grad_())
                except RuntimeError as error:
                    assert "does not support automatic differentiation" in str(error)
                else:
                    raise AssertionError("view_as_complex_copy gained reverse mode")
                with forward_ad.dual_level():
                    dual = forward_ad.make_dual(x.detach(), direction)
                    return (forward_ad.unpack_dual(apply(dual)).tangent,)
            x.requires_grad_()
            result = apply(x)
            n = result.numel()
            weights = (torch.arange(n, dtype=x.dtype) / n + 0.5).reshape(result.shape)
            first, = torch.autograd.grad(result, x, weights, create_graph=True)
            second = torch.autograd.grad(first, x, direction)[0] if first.requires_grad else torch.zeros_like(x)
            with forward_ad.dual_level():
                dual = forward_ad.make_dual(x.detach(), direction)
                tangent = forward_ad.unpack_dual(apply(dual)).tangent
            return first, second, tangent

        yield Case(op, op, run, {"x": a, "direction": a.flip(0)})
