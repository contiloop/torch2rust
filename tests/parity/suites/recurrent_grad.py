# SPDX-License-Identifier: BSD-3-Clause
"""CPU references for the arithmetic shared with device-specific recurrent operators."""

import math

import torch
from parity import Case


def cases():
    for op in ("_thnn_fused_gru_cell", "_thnn_fused_lstm_cell", "_lstm_mps", "mkldnn_rnn_layer"):
        def run(op=op):
            leaves = []

            def values(*shape):
                data = [((i + 3 * len(leaves)) % 13 - 6) / 32 for i in range(math.prod(shape))]
                t = torch.tensor(data, dtype=torch.float64).reshape(shape).requires_grad_()
                leaves.append(t)
                return t

            if op == "mkldnn_rnn_layer":
                x = values(4, 2, 2)
                weights = [values(12, 2), values(12, 3), values(12), values(12)]
                hx = [values(2, 3).unsqueeze(0) for _ in range(2)]
                outputs = torch.lstm(x.flip(0), hx, weights, True, 1, 0.0, True, False, False)
                first = torch.autograd.grad(sum(t.sum() for t in outputs), leaves, create_graph=True)
            elif op == "_lstm_mps":
                x = values(4, 2, 2)
                hx = [values(2, 2, 3) for _ in range(2)]
                weights = []
                for width in (2, 3):
                    weights.extend([values(12, width), values(12, 3), values(12), values(12)])
                outputs = torch.lstm(x, hx, weights, True, 2, 0.0, True, False, False)
                first = torch.autograd.grad(sum(t.sum() for t in outputs), leaves, create_graph=True)
            else:
                lstm = op == "_thnn_fused_lstm_cell"
                width = 12 if lstm else 9
                x, h, state = values(2, width), values(2, width), values(2, 3)
                bi, bh = values(width), values(width)
                # Use the native cell to obtain the exact saved cell state. The input
                # projection is identity and the recurrent contribution is supplied in x.
                ones = torch.ones_like(state)
                if lstm:
                    _, cy = torch.lstm_cell(x + h, (state, state), torch.eye(width, dtype=x.dtype),
                                            torch.zeros(width, 3, dtype=x.dtype), bi, bh)
                    first = torch.ops.aten._thnn_differentiable_lstm_cell_backward(
                        ones, ones, x, h, bi, bh, state, cy)
                else:
                    first = torch.ops.aten._thnn_differentiable_gru_cell_backward(ones, x, h, state, bi, bh)
            second = torch.autograd.grad(sum(t.sum() for t in first), leaves)
            return [*leaves, *first, *second]

        yield Case(op, op, run)
