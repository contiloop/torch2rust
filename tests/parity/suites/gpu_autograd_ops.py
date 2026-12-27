# SPDX-License-Identifier: BSD-3-Clause
"""The calls of ``autograd_ops`` for the selected GPU, and some that only a GPU needs.

CUDA uses PyTorch CUDA for both backward passes. On a Mac the reference runs on the CPU,
because PyTorch 2.12.1 writes wrong elements for some of these calls on ``mps``; see ``gpu_aten_ops``.
On the CPU attention consists of other operators, as on ``mps``, because the fused kernel lacks a second derivative.

Reduced gradients use the MPS reference where available. The case ``moves`` runs on ``mps``. Its first output is a JSON list that has for each move the name of
the node and where the gradient is, with which type. The others are the gradients. Without a GPU there is
only an empty list.
"""

import os

import torch
from parity import Case
from suites import autograd_ops, gpu_aten_ops, gpu_cuda, operators
from suites.aten_ops import T
from suites.gpu_autograd import core

# Depends on tests/parity/suites/gpu_autograd


def on_gpu(call):
    return dict(call, args={name: gpu_aten_ops.on_gpu(value) for name, value in call["args"].items()})


def only_here():
    """Operators whose calls in ``autograd_ops`` ask for ``float64`` or draw random numbers."""
    for size, layout in [([3, 4], "contiguous"), ([2, 3, 4], "permuted"), ([6], "contiguous"), ([0, 3], "contiguous")]:
        a = T(size, "float32", layout)
        for make in operators.contributions("gpu_autograd", "only_here"):
            yield from make(a)


def cases():
    torch.backends.cuda.enable_flash_sdp(False)  # The switch is the same for the CPU.
    if os.environ.get("TORCH2RUST_TEST_FAMILY") != "moves":
        if prepared := gpu_cuda.prepared("gpu_autograd_ops"):
            yield prepared
            return
        for family in autograd_ops.cases(on_gpu):
            if family.name == "native_convolutions" and gpu_cuda.HAS_DOUBLE:
                from suites.gpu_autograd.convolution import depthwise_gradients

                family.args["calls"].extend(depthwise_gradients())
            yield gpu_cuda.case(family.name, family.args["calls"], True) if gpu_cuda.ENABLED else family
        extra = autograd_ops.family("only_here", only_here())
        yield gpu_cuda.case(extra.name, extra.args["calls"], True) if gpu_cuda.ENABLED else extra
    yield Case("moves", "to", core.moves, args={"moves": core.MOVES})
