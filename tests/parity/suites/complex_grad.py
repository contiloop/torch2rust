# SPDX-License-Identifier: BSD-3-Clause
"""Complex gradients projected onto pairs of real coordinates."""

import torch
from parity import Case


def cases():
    a = torch.tensor([[0.4, 0.8], [1.3, -0.5]], dtype=torch.float64)
    for op in ("_conj", "_neg_view", "_conj_physical", "conj_physical_", "angle", "sgn", "sgn_", "view_as_real", "view_as_complex", "complex", "polar"):
        def run(x, op=op):
            z = torch.view_as_complex(x)
            if op in ("complex", "polar"):
                z = getattr(torch, op)(x[:, 0], x[:, 1])
            elif op != "view_as_complex":
                z = getattr(torch.ops.aten, op)(z.clone() if op.endswith("_") else z)
            return torch.view_as_real(z.resolve_conj().resolve_neg()) if z.is_complex() else z

        yield Case(op, op, run, {"x": a}, grad=("x",))
