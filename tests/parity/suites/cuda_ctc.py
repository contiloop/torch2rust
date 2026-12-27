# SPDX-License-Identifier: BSD-3-Clause
"""CUDA CTC costs, raw gradients and a nonuniform upstream gradient."""

import torch
from parity import Case, CUDA_REFERENCE


def cases():
    x = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3).log_softmax(-1)
    labels = torch.tensor([1, 2, 2, 1], dtype=torch.int32)
    grad = torch.tensor([0.25, 1.5])
    times = torch.tensor([4, 4], dtype=torch.int32)
    sizes = torch.tensor([2, 2], dtype=torch.int32)
    for tensor in (False, True):
        def run(x, labels, grad, times, sizes, tensor=tensor):
            if not tensor:
                times, sizes = times.tolist(), sizes.tolist()
            if CUDA_REFERENCE:
                x = x.cuda().requires_grad_()
                assert torch.ops.aten._use_cudnn_ctc_loss(x, labels, times, sizes, 0)
                loss, raw = torch.ops.aten._cudnn_ctc_loss(x, labels, times, sizes, 0, True, False)
            else:
                x.requires_grad_()
                loss = torch.nn.functional.ctc_loss(x, labels, times, sizes, reduction="none")
                raw, = torch.autograd.grad(loss.sum(), x, retain_graph=True)
            dx, = torch.autograd.grad(loss, x, grad.to(x.device))
            # The saved-gradient formula is linear in the upstream gradient.
            scale = grad.to(x.device).requires_grad_()
            scaled = raw.detach() * scale[None, :, None]
            dscale, = torch.autograd.grad((scaled * x.detach()).sum(), scale)
            return loss, raw, dx, dscale

        yield Case("tensor" if tensor else "list", "_cudnn_ctc_loss", run,
                   {"x": x, "labels": labels, "grad": grad, "times": times, "sizes": sizes})
